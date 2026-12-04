"""Speech to text with faster-whisper."""

from __future__ import annotations

import difflib
import re

import numpy as np
import torch  # noqa: F401  (puts PyTorch's cuBLAS and cuDNN DLLs on the path for CTranslate2)
from faster_whisper import WhisperModel

from .config import ListenConfig

# What Whisper says when given noise or breath instead of speech, dropped
# only when it is the whole transcript. The VAD keeps most noise away from
# Whisper, so this stays short: "thank you" is a real thing to say to Holly.
_HALLUCINATIONS = {"you", "thanks for watching", "thank you for watching", "uh", "um", "hmm"}
# Subtitle credits from its training, written for music or noise: "Sous-titrage Société Radio-Canada"
# came while music played over a phone's mic (28 November, 3 December). Whole lines only.
_CREDITS = re.compile(r"^(?:sous-titrage société radio-canada|sous-titres réalisés par la communauté d'amara\.org"
                      r"|subtitles by the amara\.org community|transcription by castingwords)$", re.I)
# Told to expect English, it writes Chinese or Japanese only for noise: "Al夢, Jeter, Rimmer, Dwarf,
# Starbug", "Dwarf, Starbug, Jnome城" (3 December, over a phone in the bath).
_CJK = re.compile(r"[぀-ヿ㐀-䶿一-鿿가-힯]")


class Transcriber:
    def __init__(self, cfg: ListenConfig):
        # Whisper is told to expect Holly's name, which it otherwise sometimes
        # cuts short ("You alright, ho?"). It doesn't make it hear the name in
        # silence or noise (tested).
        self.hotwords = cfg.whisper_hotwords or None
        self.last: dict = {}  # whisper_stats of the last transcription
        self.wake = tuple(w.lower() for w in cfg.wake_words)
        self.model = WhisperModel(
            cfg.whisper_model, device=cfg.whisper_device, compute_type=cfg.whisper_compute_type
        )

    def warm_up(self) -> None:
        """The first transcription in a process is slow (~0.5 s, or ~20 s the
        very first time CUDA compiles kernels for this GPU)."""
        rng = np.random.default_rng(0)
        # Twice: after one pass, the next transcription is still ~2-8x slow.
        for _ in range(2):
            self.transcribe((rng.standard_normal(16_000) * 0.01).astype(np.float32))

    def transcribe(self, audio: np.ndarray) -> str:
        segments, _ = self.model.transcribe(
            audio,
            language="en",
            beam_size=1,
            without_timestamps=True,
            condition_on_previous_text=False,
            hotwords=self.hotwords,
        )
        segments = list(segments)
        text = " ".join(s.text.strip() for s in segments).strip()
        noise = hallucinated(text, self.hotwords or "", self.wake)
        # How sure Whisper was, kept for the event log: noise over a phone in the bath came through
        # as "Thank you." a quarter of the time (3 December), and its text alone can't tell.
        self.last = whisper_stats(text, noise, segments)
        return "" if noise else text


def whisper_stats(text: str, noise: bool, segments) -> dict:
    """What Whisper wrote and how sure it was: the worst segment's average log-probability and
    compression ratio, and the highest chance it gave of no speech at all."""
    return dict(text=text, noise=noise,
                logprob=round(min((s.avg_logprob for s in segments), default=0.0), 3),
                no_speech=round(max((s.no_speech_prob for s in segments), default=0.0), 3),
                compression=round(max((s.compression_ratio for s in segments), default=0.0), 2))


# Ordinary words near enough to a hint name to be taken for one ("listen to Lister").
_ORDINARY = {"listen", "listens", "listened", "list", "lists", "listed", "holy"}


def _like(word: str, name: str) -> bool:
    """A word Whisper may have written for a hint name: "starbuck" for Starbug, "holley" for Holly,
    "dwarfs" for dwarf, "t-rimmer" for Rimmer."""
    word = word.strip("-")
    if word == name:
        return True
    return (len(name) > 3 and word not in _ORDINARY
            and (difflib.SequenceMatcher(None, word, name).ratio() >= 0.8 or word.endswith(name)
                 or word.rstrip("s") == name))


def hallucinated(text: str, hotwords: str, wake: tuple[str, ...] = ("holly",)) -> bool:
    """Is `text` what Whisper writes for noise, not speech? Its stock lines, and, on a scrap of
    choppy audio or near silence, the names it was told to expect, reeled off. "Holly, Kryten,
    Lister", "Rimmer, Kochanski, Cat, Red Dwarf, Starbug, Starbug" (30 November) were all names;
    eight more got through in four days with a name misspelt or a scrap in front: "Rimmer,
    Kochanski, Cat, Red Dwarf, Starbuck", "Lister, Rimmer, Holley", "T-Rimmer, Kochanski, Cat, Red
    Dwarf, Starbug", "Trimor, Facebook, Internet, Rimmer, Kochanski, Netanyah, Vienskip" (28 November
    to 1 December). So, with names spelt near enough:
    - three or more names in the hint list's order, and four words in five of it names;
    - nothing but names, three or more, whatever their order ("Lister, Rimmer, Holley");
    - a list of five or more short items with two names side by side as they are in the hint list.
    Never a line said to him, his name first or last, with a word in it that's no name: the first
    of these dropped "Holly, where's Lister and the Cat?" and "Holly, add milk, eggs, bread, cat
    food." (the code review, 2 December), his own name counting as one of the three. One name,
    however often ("Holly? Holly!"), is someone calling him; two ("Kryten, Lister") can be an answer."""
    if _CJK.search(text) or _CREDITS.match(text.strip().strip(".!")):
        return True
    bare = re.sub(r"[^\w\s,-]", "", text).strip().lower()
    if not bare.replace(",", "").strip() or bare.replace(",", "").strip() in _HALLUCINATIONS:
        return True
    names = [n.strip().lower() for n in hotwords.split(",") if n.strip()]
    if not names:
        return False
    words = bare.replace(",", " ").split()
    found = []  # (where in the hint list, name) for each name said, in the order said
    named = 0  # of the words, how many are names
    i = 0
    while i < len(words):  # names of more than one word ("red dwarf") first
        hit = next(((k, n) for k, n in sorted(enumerate(names), key=lambda kn: -len(kn[1].split()))
                    if len(words[i:i + len(n.split())]) == len(n.split())
                    and all(_like(w, x) for w, x in zip(words[i:i + len(n.split())], n.split()))), None)
        if hit:
            found.append(hit)
            named += len(hit[1].split())
            i += len(hit[1].split())
        else:
            i += 1
    rest = [w for w in words if w not in ("and", "the")]
    if words and (words[0] in wake or words[-1] in wake) and named < len(rest):
        return False  # said to him, with more than names in it
    distinct = len({n for _, n in found})
    # One of the crew's names, nothing else, three times or more: "Lister, Lister, Lister, Lister"
    # (3 December). Not his own name (someone calling him), nor a name said once: "Red Dwarf",
    # correcting him (3 December), was real.
    if distinct == 1 and len(found) >= 3 and named >= len(rest) and found[0][1] not in wake:
        return True
    if distinct < 2:
        return False
    # The longest run of names in the hint list's order (a name again, or a later one).
    best = [1] * len(found)
    for a in range(len(found)):
        for b in range(a):
            if found[b][0] <= found[a][0]:
                best[a] = max(best[a], best[b] + 1)
    if max(best, default=0) >= 3 and named >= 0.8 * len(rest):
        return True
    if len(found) >= 3 and named >= len(rest):
        return True
    items = [x.strip() for x in bare.split(",") if x.strip()]
    neighbours = any(b[0] - a[0] == 1 for a, b in zip(found, found[1:]))
    return len(items) >= 5 and all(len(x.split()) <= 2 for x in items) and neighbours
