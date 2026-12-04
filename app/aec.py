"""Echo cancellation: the mic with what the PC itself plays taken out (a video in Chrome, Holly's voice).

The far end is the WASAPI loopback of the output device: everything played through it, whoever
plays it (PyAudioWPatch; sounddevice can't open a loopback). WebRTC's echo canceller (AEC3, through
LiveKit's AudioProcessingModule, on the CPU: ~0.03 ms per 10 ms frame) removes it from the mic.

Measured on 30 November, three takes with YouTube at normal volume through the MOTU 828's speakers,
replayed through this code: 25-29 dB of the video removed, 28-30 dB of Holly's voice; Silero heard
no speech in 60 s of video alone (80-87% of the raw mic did). Of 30 commands said over the video,
with the looser VAD thresholds the cleaned mic needs (echo_start_threshold, echo_end_threshold), his
name was heard in 27 and the command got right in 23 (8/6, 9/8, 10/9 a take; the first take chose
the thresholds). Whisper on the whole of each command's 8 s got 25 right: most of what's lost is
the choppier speech splitting turns, not the canceller.

Both streams are put on one clock, perf_counter: each block is stamped as it arrives. The echo then
reaches the mic ~100 ms after the loopback has it (echo_delay_ms: the speakers' and the mic's
latency, and the room). WASAPI sends no loopback blocks while nothing plays; the gaps are silence.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import numpy as np
from scipy.signal import firwin, lfilter

RATE = 16_000
FRAME = RATE // 100  # the APM takes exactly 10 ms at a time
# The reference is read this far behind the mic block's own time, so the loopback's blocks for that
# span have surely arrived (they come every ~10 ms); the delay hint is reduced by as much.
LEAD_MS = 40


class ReferenceBuffer:
    """The far end, 16 kHz mono, on the perf_counter timeline: pushed by the loopback's thread,
    read by the mic's. Where nothing was pushed (WASAPI sends nothing while the output is silent),
    it reads as silence."""

    def __init__(self, seconds: float = 4.0, slack_ms: float = 20.0, rate: int = RATE):
        self.rate = rate
        self.size = int(seconds * rate)
        self.ring = np.zeros(self.size, np.float32)
        self.slack = int(slack_ms * rate / 1000)
        self.t0: float | None = None  # the time of sample 0
        self.write_pos = 0  # the next sample's index, counted from t0
        self.lock = threading.Lock()

    def _index(self, t: float) -> int:
        assert self.t0 is not None
        return int(round((t - self.t0) * self.rate))

    def push(self, samples: np.ndarray, t_end: float) -> None:
        """`samples` ending at `t_end`, when its last one was had. Put where the stamp says when
        that's more than slack_ms from where the last block ended: after a gap (nothing played),
        the gap is silence; a block late or early, after dropped callbacks or a slow thread,
        goes where it belongs."""
        n = len(samples)
        if n == 0:
            return
        with self.lock:
            if self.t0 is None:
                self.t0 = t_end - n / self.rate
            start = self._index(t_end) - n
            if abs(start - self.write_pos) > self.slack:
                if start > self.write_pos:  # a gap: silence in it
                    self._write(self.write_pos, np.zeros(min(start - self.write_pos, self.size), np.float32))
                self.write_pos = start
            self._write(self.write_pos, samples)
            self.write_pos += n

    def _write(self, pos: int, samples: np.ndarray) -> None:
        samples = samples[-self.size:]
        pos += max(0, len(samples) - self.size)
        i = pos % self.size
        k = min(len(samples), self.size - i)
        self.ring[i:i + k] = samples[:k]
        self.ring[:len(samples) - k] = samples[k:]

    def read(self, t_end: float, n: int) -> np.ndarray:
        """The `n` samples ending at `t_end`: silence for any not pushed yet, or too old to keep."""
        out = np.zeros(n, np.float32)
        with self.lock:
            if self.t0 is None:
                return out
            end = self._index(t_end)
            start = end - n
            lo = max(start, self.write_pos - self.size, 0)
            hi = min(end, self.write_pos)
            if hi > lo:
                idx = np.arange(lo, hi) % self.size
                out[lo - start:hi - start] = self.ring[idx]
        return out


class Resampler:
    """Interleaved multichannel audio at `rate_in` to mono at 16 kHz, a block at a time, carrying
    the filter's state and the sample phase from block to block, so the joins are seamless."""

    def __init__(self, rate_in: int, rate_out: int = RATE):
        self.step = rate_in / rate_out
        # Flat to 7 kHz, -60 dB by 8 kHz: with 63 taps (-23 dB at 8 kHz) what aliased into the
        # reference isn't in the echo, and the canceller took more of your voice with it.
        self.taps = (firwin(191, 0.925 * (rate_out / 2), fs=rate_in, window=("kaiser", 8.0))
                     if rate_in > rate_out else np.array([1.0]))
        self.zi = np.zeros(len(self.taps) - 1)
        self.pos = 0.0  # the next output sample's place, in input samples from this block's start
        self.last = 0.0  # the previous block's last filtered sample, for interpolating across the join

    def __call__(self, block: np.ndarray) -> np.ndarray:
        mono = block.mean(axis=1) if block.ndim == 2 else block
        y, self.zi = lfilter(self.taps, 1.0, mono.astype(np.float64), zi=self.zi)
        if len(y) == 0:
            return np.zeros(0, np.float32)
        ext = np.concatenate([[self.last], y])  # ext[k + 1] is y[k]
        # Where each output sample falls, in y's samples: from just after the last block's (between
        # its last sample and y[0], when negative) up to y's last.
        places = np.arange(self.pos, len(y) - 1 + 1e-9, self.step)
        self.pos = (places[-1] + self.step - len(y)) if len(places) else self.pos - len(y)
        self.last = y[-1]
        return np.interp(places + 1, np.arange(len(ext)), ext).astype(np.float32)


def _livekit_apm():
    from livekit import rtc

    return rtc.AudioProcessingModule(echo_cancellation=True, high_pass_filter=True)


class EchoCanceller:
    """Mic blocks in, the same blocks with the echo taken out. Called from the mic's thread with each
    block and when its last sample was captured; the far end comes from `reference`. Output lags
    input by one 10 ms frame (blocks rarely divide into 10 ms ones)."""

    def __init__(self, reference: ReferenceBuffer, delay_ms: int, apm_factory: Callable = _livekit_apm):
        from livekit import rtc  # noqa: F401  (fails here, at startup, if it's missing)

        self.reference = reference
        self.delay_ms = max(0, delay_ms - LEAD_MS)
        self.apm = apm_factory()
        self.mic_in = np.zeros(0, np.float32)
        self.ref_in = np.zeros(0, np.float32)
        self.out = np.zeros(FRAME, np.float32)  # the one-frame lag, primed with silence
        self.read_end: float | None = None  # where the last block's reference ended, in time

    def process(self, block: np.ndarray, captured: float) -> np.ndarray:
        # The reference is read straight on from the last block, not at each block's own stamp:
        # those jitter by ±2 ms, and reading at them spliced the far end every block (2-3 dB less
        # echo taken out). Back to the stamp only when they part by more than the slack.
        n = len(block)
        stamped = captured - LEAD_MS / 1000
        if self.read_end is None or abs(self.read_end + n / RATE - stamped) > self.reference.slack / RATE:
            self.read_end = stamped
        else:
            self.read_end += n / RATE
        ref = self.reference.read(self.read_end, n)
        self.mic_in = np.concatenate([self.mic_in, block])
        self.ref_in = np.concatenate([self.ref_in, ref])
        n = len(self.mic_in) // FRAME * FRAME
        cleaned = [self._frame(self.mic_in[i:i + FRAME], self.ref_in[i:i + FRAME]) for i in range(0, n, FRAME)]
        self.mic_in, self.ref_in = self.mic_in[n:], self.ref_in[n:]
        self.out = np.concatenate([self.out, *cleaned])
        result, self.out = self.out[:len(block)], self.out[len(block):]
        return result

    def _frame(self, mic: np.ndarray, ref: np.ndarray) -> np.ndarray:
        from livekit import rtc

        rf = rtc.AudioFrame(bytearray(_to_int16(ref).tobytes()), RATE, 1, FRAME)
        self.apm.process_reverse_stream(rf)
        mf = rtc.AudioFrame(bytearray(_to_int16(mic).tobytes()), RATE, 1, FRAME)
        self.apm.set_stream_delay_ms(self.delay_ms)  # WebRTC wants it before every frame
        self.apm.process_stream(mf)
        return np.frombuffer(mf.data, dtype=np.int16).astype(np.float32) / 32768


def _to_int16(x: np.ndarray) -> np.ndarray:
    return np.round(np.clip(x, -1.0, 1.0) * 32767).astype(np.int16)


class Loopback:
    """What the output device plays, from its WASAPI loopback, pushed into a ReferenceBuffer."""

    def __init__(self, device: str, reference: ReferenceBuffer):
        """`device`: the output device's name, or part of it; empty for WASAPI's default output."""
        import pyaudiowpatch as pa

        self._pa = pa
        self.audio = pa.PyAudio()
        try:
            if not device:
                wasapi = self.audio.get_host_api_info_by_type(pa.paWASAPI)
                device = self.audio.get_device_info_by_index(wasapi["defaultOutputDevice"])["name"]
            info = next((d for d in self.audio.get_loopback_device_info_generator()
                         if device.lower() in d["name"].lower()), None)
            if info is None:
                raise ValueError(f"No WASAPI loopback for an output device matching {device!r}")
            self.device_name = info["name"]
            self.channels = int(info["maxInputChannels"])
            rate = int(info["defaultSampleRate"])
            self.reference = reference
            self.resample = Resampler(rate)
            self.tap = None  # app.raw_tap.RawTap: the far end as pushed (listen.save_raw)
            self.stream = self.audio.open(
                format=pa.paFloat32, channels=self.channels, rate=rate, input=True,
                input_device_index=info["index"], frames_per_buffer=rate // 100,
                stream_callback=self._callback, start=False)
        except Exception:
            self.audio.terminate()
            raise

    def start(self) -> None:
        self.stream.start_stream()

    def close(self) -> None:
        self.stream.stop_stream()
        self.stream.close()
        self.audio.terminate()

    def _callback(self, data, frames, time_info, status):
        now = time.perf_counter()
        block = self.resample(np.frombuffer(data, dtype=np.float32).reshape(-1, self.channels))
        self.reference.push(block, now)
        if self.tap is not None:
            self.tap.add("ref", block, now)
        return (None, self._pa.paContinue)
