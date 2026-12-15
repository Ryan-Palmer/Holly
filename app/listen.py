"""Milestone 3: the full voice loop. Speak to Holly; he answers out loud.

    python -m app.listen [--model MODEL] [--no-face] [--no-search] [--no-wake] [--forget]

Silero VAD hears you start and stop, faster-whisper transcribes what you
said, and the milestone 2 pipeline answers. Timings count from the moment
you stopped speaking.

Holly answers only when you say his name near the start or end of what you
say ("Holly, what's...", "...tomorrow, Holly?"), or carry on within a few
seconds of his last reply. Anything else is ignored. The name is found in
Whisper's transcript, which is made anyway, so it costs nothing.

This is half-duplex: the mic is ignored while Holly talks, so he doesn't
answer what's said over him. Interrupting him is milestone 5. With echo
cancellation (listen.echo_cancel, app/aec.py) what the PC plays, a video or
his voice, is taken out of the mic, so you can talk over a video. Without it,
or if it can't start, the mic is also ignored for ECHO_TAIL_S after he speaks.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import re
import sys
import subprocess
import json
import time
import wave

import numpy as np

from .announce import Announcement
from .config import ListenConfig
from .console import DIM, RESET, YELLOW, stamp
from .mic import Mic
from .speak import Holly, TurnTimes, arguments, options
from .stt import Transcriber
from .turn import TurnModel, verdict
from .vad import SAMPLE_RATE, TurnDetector

# After Holly finishes, mic audio is ignored this long, so the tail of his
# voice in the room isn't taken for you speaking. Not with echo cancellation:
# it takes the tail out too.
ECHO_TAIL_S = 0.3
# Below this much free VRAM after loading, a browser tab or the next
# allocation spike can spill GPU memory into system RAM.
LOW_VRAM_GB = 1.5
# Asleep, his notes are written once the room has been quiet this long. Any
# speech cancels them (they're redone after the next quiet spell): with one
# try per sleep, a cough or the TV could stop them for good.
COMPACT_QUIET_S = 5.0


def gpu_free_gb() -> float | None:
    """Free VRAM across all processes, from nvidia-smi. torch.cuda.mem_get_info
    can't be trusted here: under Windows' driver model it reported 14 GB free
    when under 1 GB was."""
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
        ).stdout
        return int(out.split()[0]) / 1024
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None


def addressed(text: str, wake_words: set[str], edge: int) -> bool:
    """Is Holly's name among the first or last `edge` words of `text`?"""
    words = [w.removesuffix("'s") for w in re.findall(r"[a-z']+", text.lower())]
    return any(w in wake_words for w in words[:edge] + words[-edge:])


def only_his_name(text: str, wake_words: set[str]) -> bool:
    """Is `text` his name and nothing else ("Holly.", "Hey, Holly?")? With echo cancellation,
    "Holly, what day is it?" can come in two turns; answered at once, the rest was lost."""
    words = [w.removesuffix("'s") for w in re.findall(r"[a-z']+", text.lower())]
    return bool(words) and any(w in wake_words for w in words) and all(w in wake_words or w == "hey" for w in words)


# "Thanks", "cheers", "that's all": the whole line, and nothing else asked. He doesn't answer and
# nods off at once, so nobody has to keep quiet for awake_s to stop him taking the room's talk for
# his (15 December, with guests). "No thanks" isn't one: it answers his question.
_DONE_LEAD = r"(?:(?:ok|okay|right|great|lovely|perfect|brilliant|cool|nice|good|fab|super|ace|oh|ah|aw|" \
             r"that's (?:great|perfect|lovely|brilliant|fine|good|grand|smashing|super)|that'll do|" \
             r"no|nope|all good|all done|done|i'm done|we're done)\W+)*"
_DONE_CORE = r"(?:thanks|thank you|thank ye|cheers|ta|many thanks|that's all|that's it|that'll be all|that is all|" \
             r"that's everything|nothing else|that's all for now|that's all i needed|that's all i wanted)"
_DONE_TAIL = r"(?:\W+(?:thanks|thank you|cheers|ta|very much|so much|a lot|a million|mate|then|for now|for that|" \
             r"for your help|for the help|that's all|that's it|that's everything|nothing else|bye|goodbye|" \
             r"darling|my darling|dear|my dear|love|my love|my friend|buddy|pal))*"
DONE = re.compile(rf"\W*{_DONE_LEAD}{_DONE_CORE}{_DONE_TAIL}\W*", re.I)


ENDS_IT = re.compile(r"\b(?:that's all|that's it|that'll be all|that is all|that's everything|nothing else)\b", re.I)


def done_with_him(text: str, wake_words: set[str], asked: bool = False) -> bool:
    """Is `text` the crew done with him ("Thanks, Holly.", "Cheers.", "Okay, that's all, thank
    you")? The whole line, his name aside: "Thanks. And what's the weather?" isn't, nor is "That's
    it?", a question. If he's just `asked` something, thanks alone answer it ("Want it full
    screen?" "Okay, thanks."): only a line that ends it ("No, that's all, thanks") is done."""
    words = [w for w in re.findall(r"[\w']+|[^\w\s']+", text.replace("’", "'"))
             if w.lower().removesuffix("'s") not in wake_words]
    said = text.strip().lower()
    return not (said.startswith(("no thanks", "no, thanks")) or said.endswith("?")) \
        and (not asked or ENDS_IT.search(text.replace("’", "'")) is not None) \
        and DONE.fullmatch(" ".join(words)) is not None


def for_holly(text: str, started: float, awake_until: float, wake_words: set[str], edge: int) -> bool:
    """Does he answer `text`, begun at `started`? Always with no wake words; awake (begun
    by `awake_until`), with no name needed; asleep, only if he's `addressed`."""
    return not wake_words or started <= awake_until or addressed(text, wake_words, edge)


# Before a tool works the video or music, a pause still under way is waited for this long at most
# (app/hush.py): Spotify's web requests can take seconds, and the crew's request comes first.
HAND_BACK_WAIT_S = 3.0

# While you talk, the face is told so this often: woken once as you started, it nodded off
# mid-sentence 10 s in (29 November).
FACE_AWAKE_EVERY_S = 2.0


class QuietGate:
    """A line far quieter than the crew's own recent speech, that Whisper is unsure of, is the room or
    his own echo, not them: over a phone on Steam Link a lone "Starbug" at -50 dB, against their
    speech at -32 to -39, was taken as a request (4 December). Measured against them, not a fixed
    level: the desk mic at home hears them at -41 to -50 dB and the room at -58 to -65; the phone,
    brought down by its gain, -32 to -39. Replayed over the 841 utterances logged that day (home and
    phone), it dropped 23, every one noise, and none of their lines.

    The reference is the median level of their last REFERENCE lines that were for him and that
    Whisper was sure of; until there are MIN_LINES, nothing is dropped."""

    UNDER_DB = 12.0
    UNSURE = -0.6  # Whisper's worst segment log-probability, below which it's unsure
    SURE = -0.4  # above which a line counts towards the reference
    REFERENCE, MIN_LINES = 10, 3

    def __init__(self):
        self.levels: list[float] = []

    def reference(self) -> float | None:
        if len(self.levels) < self.MIN_LINES:
            return None
        return float(np.median(self.levels[-self.REFERENCE:]))

    def too_quiet(self, level_db: float, logprob: float) -> bool:
        ref = self.reference()
        return ref is not None and level_db < ref - self.UNDER_DB and logprob < self.UNSURE

    def heard(self, level_db: float, logprob: float) -> None:
        """A line taken as theirs, for him: its level joins the reference if Whisper was sure of it."""
        if logprob > self.SURE:
            self.levels.append(level_db)


def level_db(audio) -> float:
    a = np.asarray(audio, dtype=np.float32)
    return round(20 * float(np.log10(max(float(np.sqrt(np.mean(a ** 2))) if a.size else 0.0, 1e-6))), 1)


def after_speaking(now: float, last_played: float | None, awake_s: float,
                   tail: float = ECHO_TAIL_S) -> tuple[float, float]:
    """(deaf_until, awake_until) once he's replied, counted from when his last sample left
    the speakers (`last_played`), or `now` if that's later: the mic is deaf for the echo
    `tail` after it, and he's awake, no name needed, for `awake_s`."""
    spoke_until = max(now, last_played or 0.0)
    return spoke_until + tail, spoke_until + awake_s


def cancelling(listen: ListenConfig) -> ListenConfig:
    """The listening settings for the echo-cancelled mic: its speech comes through choppier, and
    Silero's usual thresholds split commands or missed them (5 and 6 of 10 heard, 30 November)."""
    return dataclasses.replace(listen, start_threshold=listen.echo_start_threshold,
                               end_threshold=listen.echo_end_threshold)


class ListeningHolly(Holly):
    HINT = ""
    hush = None  # app.hush.Hush: what's playing, paused while you talk to him (listen.pause_media)
    _hushing = None  # its pause or resume, under way on a worker thread
    loopback = None  # app.aec.Loopback, with echo cancellation

    def __init__(self, *args, wake: bool | None = None, mic: str | None = None, **kwargs):
        """`mic`: the microphone, by name or part of it, in place of holly.toml's input_device
        (--mic "Steam Streaming" for a phone over Steam Link)."""
        super().__init__(*args, **kwargs)
        if wake is False:
            self.cfg = dataclasses.replace(self.cfg, listen=dataclasses.replace(self.cfg.listen, wake_words=()))
        if mic is not None:
            self.cfg = dataclasses.replace(self.cfg, listen=dataclasses.replace(self.cfg.listen, input_device=mic))
        self.wake_words = set(self.cfg.listen.wake_words)
        self.awake_until = 0.0  # the follow-up window: no name needed until then
        self.quiet_since = 0.0  # when the room last went quiet; notes wait for COMPACT_QUIET_S of it
        self.loopback = None  # app.aec.Loopback, with echo cancellation
        self.echo_tail = ECHO_TAIL_S
        self.spoke_until = 0.0  # when his last reply's last sample left the speakers
        self.heard_n = 0  # utterances this session, for their clips (listen.save_heard)
        self.quiet = QuietGate()
        # Whisper on the turn as it stands at an unsure pause, while he waits to see if you go on
        # (TurnDetector.early): (that Utterance, the task transcribing it), and whether the turn
        # just heard used it. One Whisper call at a time: it isn't safe to run two.
        self._early: tuple | None = None
        self._early_used = False
        self._whisper = asyncio.Lock()

    async def _transcribe(self, audio, early=None) -> tuple[str, dict]:
        """Whisper's text for `audio`, and its stats (stt.last) from the same call. An `early`
        one that's no longer current by its turn (more was said, or the turn's been heard) is
        skipped. Never cancelled once started: the lock would be let go with Whisper running."""
        async with self._whisper:
            if early is not None and (self._early is None or self._early[0] is not early):
                return "", {}
            text = await asyncio.to_thread(self.stt.transcribe, audio)
            return text, dict(getattr(self.stt, "last", None) or {})

    def _start_early(self) -> None:
        """An unsure pause: transcribe the turn as it would end, during the wait. Nothing else
        is done early (no log, no face, no hush): it may not be the end."""
        early = getattr(self.detector, "early", None)
        if (early is not None and self.cfg.listen.early_transcribe
                and (self._early is None or self._early[0] is not early)):
            self._early = (early, asyncio.create_task(self._transcribe(early.audio, early)))

    async def _heard(self, utterance) -> str:
        """The turn's text: from the early transcription if the turn ended as it stood then,
        else transcribed now (after any early one still running)."""
        early = self._early
        self._early_used = early is not None and early[0] is utterance
        if self._early_used:
            text, stats = await early[1]
            self._early = None
        else:
            self._early = None  # a stale one not yet started is skipped
            text, stats = await self._transcribe(utterance.audio)
        if stats:
            self.stt.last = stats
        return text

    async def start(self) -> None:
        await super().start()
        canceller = self._start_echo_cancel()
        listen = self.cfg.listen
        print(f"{DIM}Loading Whisper {listen.whisper_model} and Silero VAD...{RESET}", flush=True)
        self.stt = await asyncio.to_thread(Transcriber, listen)
        await asyncio.to_thread(self.stt.warm_up)
        turn_model = None
        if listen.turn_model:
            # Whether a pause is the end of what you're saying (app/turn.py). If it can't be
            # had, a turn ends after a pause, as it did before it.
            try:
                turn_model = await asyncio.to_thread(TurnModel, listen.turn_model)
            except Exception as e:
                print(f"{YELLOW}The turn-ending model ({listen.turn_model}) couldn't be loaded ({e!r}): a turn "
                      f"ends after {listen.end_silence_ms} ms of silence.{RESET}", flush=True)
        self.detector = TurnDetector(listen, turn_model, on_check=self._turn_checked)
        if listen.pause_media:
            self.hush = self._make_hush()
        self.mic = Mic(self.cfg.audio.host_api, listen.input_device, listen.input_channels, canceller)
        if listen.auto_gain:
            from .mic import Gain

            self.mic.gain = Gain(self._gains().get(self.mic.device_name, 1.0))
            if self.mic.gain.gain < 1.0:
                print(f"{DIM}Mic level: x{self.mic.gain.gain:.3f}, as last time on this mic.{RESET}")
        self.tap = None
        if listen.save_raw and self.events.folder:
            from .raw_tap import RawTap

            self.tap = RawTap(self.events.folder.parent / "raw_audio" / self.events.session.replace(":", ""))
            self.mic.tap = self.tap
            if self.loopback is not None:
                self.loopback.tap = self.tap
        if self.loopback:
            self.loopback.start()
        self.mic.start()
        free_gb = gpu_free_gb()
        if free_gb is not None and free_gb < LOW_VRAM_GB:
            print(
                f"{YELLOW}Only {free_gb:.1f} GB of VRAM is free. If it runs out, Windows moves GPU memory "
                f"into system RAM and Holly slows to a crawl (replies of 5-10 s). Close other GPU-heavy apps, "
                f"such as browser tabs, games or another Holly.{RESET}"
            )
        elif free_gb is not None:
            print(f"{DIM}VRAM free: {free_gb:.1f} GB.{RESET}")
        how = (f"Say \"Holly\" to talk to him; for {listen.awake_s:.0f} s after he answers, he's awake "
               "and you don't need to." if self.wake_words else "Speak to Holly.")
        echo = (f" Echo cancellation on: what {self.loopback.device_name} plays is taken out."
                if self.loopback else "")
        print(f"{DIM}Listening on {self.mic.device_name}.{echo} {how} Ctrl-C to quit.{RESET}\n")
        # Which mic and loopback: not in the log, a night over a phone in the bath (Steam streaming,
        # 3 December) couldn't be told from one at home.
        self.events.live("devices", None, mic=self.mic.device_name,
                         loopback=self.loopback.device_name if self.loopback else None,
                         echo_delay_ms=listen.echo_delay_ms if self.loopback else None)

    def _make_hush(self):
        """What can be paused while you talk to him: the video in your Chrome, through his
        extension, and Spotify, each if he has its tool."""
        from .hush import BrowserSource, Hush, SpotifySource

        sources = {}
        if self.browser_link is not None and "browser" in self.toolbox:
            sources["browser"] = BrowserSource(self.toolbox.by_name["browser"].backend, self.browser_link)
        if self.spotify is not None and "spotify" in self.toolbox:
            sources["spotify"] = SpotifySource(self.spotify)
        if not sources:
            return None
        self.toolbox.before = self._hand_back
        return Hush(sources)

    def _hush_now(self) -> None:
        """Someone's said his name: whatever's playing is paused, on a worker thread, while he
        starts on his answer."""
        if self.hush is not None and (self._hushing is None or self._hushing.done()):
            self._hushing = asyncio.create_task(asyncio.to_thread(self.hush.pause))

    def _maybe_resume(self) -> None:
        """Nodded off: what he paused carries on."""
        if (self.hush is not None and self.hush.holding() and time.perf_counter() >= self.awake_until
                and (self._hushing is None or self._hushing.done())):
            self._hushing = asyncio.create_task(asyncio.to_thread(self.hush.resume))

    async def _hand_back(self, name: str, args: dict) -> None:
        """Before a tool works what he paused, it's handed back (app/hush.py: give_back)."""
        if self.hush is None or name not in self.hush.sources:
            return
        if self._hushing is not None:  # the pause may still be under way: waited for, but not long
            try:
                await asyncio.wait_for(asyncio.shield(self._hushing), HAND_BACK_WAIT_S)
            except Exception:  # slow or failed: the tool goes ahead
                pass
        await asyncio.to_thread(self.hush.give_back, name, args)

    def _start_echo_cancel(self):
        """The echo canceller, if holly.toml asks for one and it starts; its loopback is kept in
        self.loopback, and the listening settings become the cleaned mic's. If it can't start
        (no loopback device, a package missing), he listens as he did without it."""
        listen = self.cfg.listen
        if not listen.echo_cancel:
            return None
        try:
            from .aec import EchoCanceller, Loopback, ReferenceBuffer

            reference = ReferenceBuffer()
            canceller = EchoCanceller(reference, listen.echo_delay_ms)
            self.loopback = Loopback(listen.echo_reference or self.cfg.audio.output_device, reference)
        except Exception as e:
            print(f"{YELLOW}Echo cancellation couldn't start ({e!r}): the mic is deaf while he speaks, "
                  f"and to talk over a video, pause it.{RESET}", flush=True)
            return None
        self.cfg = dataclasses.replace(self.cfg, listen=cancelling(listen))
        self.echo_tail = 0.0
        self.raw_listen = listen  # the settings to go back to, if it fails later
        return canceller

    def _echo_failed(self, error: Exception) -> None:
        """The canceller broke mid-session (the mic dropped it: app/mic.py): he listens as he does
        without it, the raw mic's thresholds and the echo tail back, the loopback closed."""
        print(f"\n{YELLOW}Echo cancellation failed ({error!r}): the mic is deaf while he speaks from now on, "
              f"and to talk over a video, pause it.{RESET}", flush=True)
        self.cfg = dataclasses.replace(self.cfg, listen=self.raw_listen)
        self.detector.cfg = self.raw_listen
        self.echo_tail = ECHO_TAIL_S
        loopback, self.loopback = self.loopback, None
        try:
            loopback.close()
        except Exception:
            pass

    async def next_utterance(self):
        """Wait for you to say something; returns the detector's Utterance, or an
        Announcement (timers come due, a report finished), checked while nobody's speaking."""
        hearing = False
        woken = 0.0
        while True:
            block, captured = await self.mic.queue.get()
            if not hearing:
                if announcement := self.pending():
                    self.background.wake()  # as for speech: he's about to talk
                    self.detector.reset()
                    return announcement
                self._maybe_resume()
                self._maybe_doze()
            if (gain := getattr(self.mic, "gain", None)) is not None and gain.changed:
                self._gain_changed(gain)
            if self.loopback is not None and getattr(self.mic, "canceller_failed", None) is not None:
                self._echo_failed(self.mic.canceller_failed)
            if captured < self.deaf_until:
                continue
            utterance = self.detector.feed(block, captured)
            self._start_early()
            if self.detector.in_speech and not hearing:
                hearing = True
                self.player.wake()  # the face may be asleep; it needs ~0.6 s to come round
                self.background.wake()
                woken = captured
                print(f"{DIM}(listening){RESET}", end="\r", flush=True)
            elif hearing and self.detector.in_speech and captured - woken >= FACE_AWAKE_EVERY_S:
                self.player.wake()  # still talking: his face sleeps only after a quiet spell
                woken = captured
            if utterance:
                return utterance
            if hearing and not self.detector.in_speech:
                hearing = False
                self.player.wake()  # the quiet spell his face sleeps after starts now
                self.quiet_since = time.perf_counter()

    def _gains_file(self):
        return self.events.folder.parent / "mic_gain.json" if self.events.folder else None

    def _gains(self) -> dict:
        """Each mic's level from last time (app/mic.py Gain), by its name."""
        f = self._gains_file()
        try:
            return json.loads(f.read_text(encoding="utf-8")) if f and f.exists() else {}
        except (OSError, ValueError):
            return {}

    def _gain_changed(self, gain) -> None:
        """The mic's level moved: said, logged, and kept for this mic."""
        gain.changed = False
        print(f"{DIM}  (mic level now x{gain.gain:.3f}: it peaked at {gain.loudest:.1f}, "
              f"full scale is 1){RESET}", flush=True)
        self.events.live("mic_gain", None, mic=self.mic.device_name, gain=round(gain.gain, 4),
                         loudest=round(gain.loudest, 2), flat_tops=gain.flat_tops)
        if f := self._gains_file():
            try:
                f.write_text(json.dumps({**self._gains(), self.mic.device_name: round(gain.gain, 4)}, indent=1),
                             encoding="utf-8")
            except OSError:
                pass

    def _log_heard(self, utterance, started: float, outcome: str) -> None:
        """Each utterance, kept or not, in the event log ("utterance"): what Whisper wrote and how sure
        it was, how loud it was, how soon after his voice it started, and what became of it. Over a
        phone's mic in the bath (3 December) a quarter of the lines were "Thank you." from noise, and
        the log held only the lines let through. With listen.save_heard, its audio is kept as well."""
        audio = np.asarray(utterance.audio, dtype=np.float32)
        rms = float(np.sqrt(np.mean(audio ** 2))) if audio.size else 0.0
        self.heard_n += 1
        clip = None
        if self.cfg.listen.save_heard and self.events.folder:
            folder = self.events.folder.parent / "heard_clips" / self.events.session.replace(":", "")
            try:
                folder.mkdir(parents=True, exist_ok=True)
                with wave.open(str(folder / f"{self.heard_n:04d}.wav"), "wb") as w:
                    w.setnchannels(1)
                    w.setsampwidth(2)
                    w.setframerate(SAMPLE_RATE)
                    w.writeframes((np.clip(audio, -1, 1) * 32767).astype(np.int16).tobytes())
                clip = f"{folder.name}/{self.heard_n:04d}.wav"
            except OSError as e:
                print(f"{DIM}  (couldn't keep that clip: {e!r}){RESET}", flush=True)
        stats = getattr(self.stt, "last", None) or {}
        self.events.live("utterance", self.turns, outcome=outcome, **stats,
                         after_him_s=round(started - self.spoke_until, 2) if self.spoke_until else None,
                         duration_s=round(utterance.duration_ms / 1000, 2),
                         level_db=round(20 * float(np.log10(max(rms, 1e-6))), 1), clip=clip,
                         yours_db=self.quiet.reference() if getattr(self, "quiet", None) else None,
                         turn_p=None if (p := getattr(getattr(self, "detector", None), "last_p", None)) is None
                         else round(p, 3),
                         by_model=getattr(getattr(self, "detector", None), "ended_by_model", None),
                         early=getattr(self, "_early_used", False))

    def _turn_checked(self, p: float, audio) -> None:
        """At a pause, the turn model's answer, and what he does with it, kept on screen: on the
        first live try, overwritten, there was no telling why a fragment got an answer."""
        print(f"\r{DIM}  (a pause: {p:.2f}, {verdict(p, self.cfg.listen)}){RESET}", flush=True)

    def _asked(self) -> bool:
        """Did his last reply ask something? Then the next line may well answer it."""
        convo = getattr(self, "convo", None)
        last = next((m.get("content") or "" for m in reversed(getattr(convo, "history", None) or [])
                     if m.get("role") == "assistant"), "")
        return isinstance(last, str) and last.rstrip(" \"'”)").endswith("?")

    def _maybe_doze(self) -> None:
        """Once he's asleep and the room is quiet: his notes, then any research
        (app/background.py)."""
        now = time.perf_counter()
        if now >= self.awake_until and now - self.quiet_since >= COMPACT_QUIET_S:
            self.background.doze()

    async def run(self) -> None:
        await self.start()
        self.player.ready()  # the face's ship gives way to him
        self.deaf_until = 0.0
        try:
            while True:
                utterance = await self.next_utterance()
                if isinstance(utterance, Announcement):  # timers due, a report finished: he speaks up
                    await self.announce(utterance)
                else:
                    text = await self._heard(utterance)
                    times = TurnTimes(start=utterance.speech_end, transcribed=time.perf_counter())
                    started = utterance.speech_end - utterance.duration_ms / 1000
                    if not text:
                        said = (getattr(self.stt, "last", None) or {}).get("text")
                        self._log_heard(utterance, started, "noise" if said else "empty")
                        continue
                    level = level_db(utterance.audio)
                    sure = (getattr(self.stt, "last", None) or {}).get("logprob", 0.0)
                    if self.quiet.too_quiet(level, sure):
                        self._log_heard(utterance, started, "too quiet")
                        print(f"{stamp()}{DIM}(too quiet to be you: {level:.0f} dB, you've been "
                              f"{self.quiet.reference():.0f}) {text}{RESET}")
                        continue
                    if self.wake_words and only_his_name(text, self.wake_words):
                        self.quiet.heard(level, sure)
                        self._log_heard(utterance, started, "name")
                        # Just his name: he's awake, and what you say next is for him, name or not.
                        self._hush_now()
                        self.awake_until = time.perf_counter() + self.cfg.listen.awake_s
                        self.player.ready()  # his face, from behind the ship if it's dozed off
                        print(f"{stamp()}{DIM}(his name: listening) {text}{RESET}")
                        continue
                    if not for_holly(text, started, self.awake_until, self.wake_words,
                                     self.cfg.listen.wake_edge_words):
                        self._log_heard(utterance, started, "not for him")
                        print(f"{stamp()}{DIM}(not for Holly) {text}{RESET}")
                        continue
                    if done_with_him(text, self.wake_words, self._asked()):
                        # "Thanks", "that's all": no answer, and asleep now, not in awake_s. What
                        # he paused carries on (_maybe_resume), and his face dozes off.
                        self.quiet.heard(level, sure)
                        self._log_heard(utterance, started, "done")
                        self.awake_until = time.perf_counter()
                        self.player.doze()
                        print(f"{stamp()}{DIM}(done: back to sleep) {text}{RESET}")
                        continue
                    self.quiet.heard(level, sure)
                    self._log_heard(utterance, started, "for him")
                    print(f"{stamp()}You: {text}")
                    self.player.ready()  # it's for him: his face, while he thinks
                    if addressed(text, self.wake_words, self.cfg.listen.wake_edge_words):
                        self._hush_now()
                    try:
                        await self.respond(text, times)
                    except Exception as e:  # the voice or the speakers failed: report it and carry on
                        print(f"{YELLOW}  (that reply failed: {e!r}){RESET}\n", flush=True)
                # Drop what the mic heard while Holly spoke, until his last sample has
                # left the speakers, plus the echo tail. Awake for the same span his face
                # stays awake for (the face server's --sleep-after): awake, no wake word
                # needed; asleep, it is.
                self.deaf_until, self.awake_until = after_speaking(
                    time.perf_counter(), self.player.last_played, self.cfg.listen.awake_s, self.echo_tail)
                self.spoke_until = self.deaf_until - self.echo_tail
                self.detector.reset()
        except KeyboardInterrupt:
            print()
        finally:
            if self.hush is not None and self.hush.holding():  # going: what he paused carries on
                self.hush.resume()
            self.background.stop()
            self.stop_monitor()
            self.mic.close()
            if self.loopback:
                self.loopback.close()
            if getattr(self, "tap", None) is not None:
                self.tap.close()
            self.player.close()


def main() -> None:
    parser = arguments("Talk to Holly out loud")
    parser.add_argument("--wake", action=argparse.BooleanOptionalAction,
                        help="answer only when you say his name (default: on, unless wake_words is empty)")
    parser.add_argument("--mic", metavar="NAME",
                        help="the microphone, by name or part of it (default: holly.toml's input_device, else "
                             "Windows' default); \"Steam Streaming\" for a phone over Steam Link")
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    try:
        asyncio.run(ListeningHolly(**options(args), wake=args.wake, mic=args.mic).run())
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
