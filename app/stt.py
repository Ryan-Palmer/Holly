"""Speech to text with faster-whisper."""

from __future__ import annotations

import re

import numpy as np
import torch  # noqa: F401  (puts PyTorch's cuBLAS and cuDNN DLLs on the path for CTranslate2)
from faster_whisper import WhisperModel

from .config import ListenConfig

# What Whisper says when given noise or breath instead of speech, dropped
# only when it is the whole transcript. The VAD keeps most noise away from
# Whisper, so this stays short: "thank you" is a real thing to say to Holly.
_HALLUCINATIONS = {"you", "thanks for watching", "thank you for watching", "uh", "um", "hmm"}


class Transcriber:
    def __init__(self, cfg: ListenConfig):
        # Whisper is told to expect Holly's name, which it otherwise sometimes
        # cuts short ("You alright, ho?"). It doesn't make it hear the name in
        # silence or noise (tested).
        self.hotwords = cfg.whisper_hotwords or None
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
        text = " ".join(s.text.strip() for s in segments).strip()
        return "" if hallucinated(text, self.hotwords or "") else text


def hallucinated(text: str, hotwords: str) -> bool:
    """Is `text` what Whisper writes for noise, not speech? Its stock lines, and, on a scrap of
    choppy audio (the echo-cancelled mic), the names it was told to expect, reeled off: "Holly,
    Kryten, Lister", "Rimmer, Kochanski, Cat, Red Dwarf, Starbug, Starbug" (30 November): three or
    more names, not all the same one. One name, however often ("Holly? Holly!"), is someone calling
    him; two ("Kryten, Lister") can be an answer."""
    bare = re.sub(r"[^\w\s]", "", text).strip().lower()
    if not bare or bare in _HALLUCINATIONS:
        return True
    names = {n.strip().lower() for n in hotwords.split(",") if n.strip()}
    words = bare.split()
    said = []
    i = 0
    while i < len(words):  # match names of more than one word ("red dwarf") first
        match = next((n for n in sorted(names, key=len, reverse=True)
                      if words[i:i + len(n.split())] == n.split()), None)
        if match is None:
            return False
        said.append(match)
        i += len(match.split())
    return len(said) >= 3 and len(set(said)) > 1
