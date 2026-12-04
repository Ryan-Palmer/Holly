"""The raw mic and the loopback, kept as they arrive (listen.save_raw): for working out the echo's
delay and the mic's level offline, on real audio. Over a phone on Steam Link (4 December) the echo
came back ~400 ms late and the mic ran over full scale, and the clips kept so far were cleaned,
16-bit and cut to speech: nothing to replay a fix against.

Each stream is written in chunks of about 30 s, by a thread of its own (never in an audio callback):
<folder>/<name>_<n>.npz with "samples" (float32, 16 kHz mono, as the canceller gets them), and for
each block "ends" (its last sample's index in the chunk) and "stamps" (when that sample was had, on
perf_counter, as app/aec.py stamps them)."""

from __future__ import annotations

import queue
import threading
from pathlib import Path

import numpy as np

CHUNK_S = 30.0
RATE = 16_000


class RawTap:
    def __init__(self, folder: Path):
        self.folder = folder
        folder.mkdir(parents=True, exist_ok=True)
        self.streams: dict[str, list] = {}  # name: [blocks, stamps, samples so far, chunk number]
        self.lock = threading.Lock()
        self.out: queue.Queue = queue.Queue()
        self.writer = threading.Thread(target=self._write, daemon=True)
        self.writer.start()

    def add(self, name: str, block: np.ndarray, stamp: float) -> None:
        """A block of `name` ("mic" or "ref"), its last sample had at `stamp`. Called from audio
        threads: only appends, and hands a full chunk to the writer."""
        with self.lock:
            s = self.streams.setdefault(name, [[], [], 0, 0])
            s[0].append(np.asarray(block, np.float32).copy())
            s[1].append(stamp)
            s[2] += len(block)
            if s[2] >= CHUNK_S * RATE:
                self.out.put((name, s[3], s[0], s[1]))
                self.streams[name] = [[], [], 0, s[3] + 1]

    def close(self) -> None:
        """What's left, written, and the writer stopped."""
        with self.lock:
            for name, s in self.streams.items():
                if s[0]:
                    self.out.put((name, s[3], s[0], s[1]))
            self.streams = {}
        self.out.put(None)
        self.writer.join(timeout=10)

    def _write(self) -> None:
        while (item := self.out.get()) is not None:
            name, n, blocks, stamps = item
            try:
                np.savez(self.folder / f"{name}_{n:04d}.npz", samples=np.concatenate(blocks),
                         ends=np.cumsum([len(b) for b in blocks]), stamps=np.array(stamps))
            except OSError as e:
                print(f"  (couldn't keep the raw audio: {e!r})", flush=True)


def load(folder: Path, name: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """A stream back: all its samples, each block's end index, each block's stamp."""
    samples, ends, stamps, base = [], [], [], 0
    for f in sorted(folder.glob(f"{name}_*.npz")):
        z = np.load(f)
        samples.append(z["samples"])
        ends.append(z["ends"] + base)
        stamps.append(z["stamps"])
        base += len(z["samples"])
    if not samples:
        return np.zeros(0, np.float32), np.zeros(0, int), np.zeros(0)
    return np.concatenate(samples), np.concatenate(ends), np.concatenate(stamps)
