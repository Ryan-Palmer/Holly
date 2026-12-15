"""Holly's side checks, in one place: each small question the model is asked about a turn
before he answers it. Is a status report wanted? Have they taken him up on his offer, and
with which tool? Is a timer come due a job for a tool? Do they want something from the
past? Which memory, if any, fits what's just been said?

Each is a Decision: what it's asked (its prompt, beside the code it serves, and the line
made from its inputs), the answers it may give (its first word: YES or NO, a tool's name, a
number), what's made of them, what if LM Studio can't answer, and its labelled cases
(app/labelled.py), which the evals run it on (`--only side`, `--only memory`). Their
answers are short and free text, not JSON: they're asked before he answers, where every
token is waited for, and the evals read how sure each answer was from its log
probabilities, which LM Studio's structured output leaves out.

Holly asks them through Holly._decide, by name: the event log keeps each answer under it,
and a replay gives the answer it gave then (app/replay.py).

A check may act only when it's sure (`sure`, off unless set): its answers (`options`) are
put into its prompt at {options}, asked in two orders, and the odds of each answer word
read from the first token's logprobs (a word split into tokens, "PA" of PAST, counted as
the word). Only a word at least `sure` likely in both orders is its answer; otherwise it's
unsure, and gives `unsure` (its fallback unless set). With no logprobs from LM Studio, its
text is read as before. A model that leans on whichever option comes first can't pass
both orders (RPGGen's roll check, 8 December 2026: false rolls 12/48 to 3/48 this way)."""

from __future__ import annotations

import dataclasses
import re
import threading
from collections.abc import Callable
from typing import Any


_FALLBACK = object()  # `unsure` unset: the fallback
_last = threading.local()  # the last sure-asked check's odds, in this thread (take_odds)


@dataclasses.dataclass(frozen=True)
class Decision:
    name: str  # its key in the event log and the registry
    prompt: str  # what it's told
    asked: Callable[..., str]  # what it's asked, from its inputs
    answers: str  # what it may answer, for reading: "YES / NO", "a tool's name", "a number or NONE"
    read: Callable[..., Any]  # read(text, *inputs): what's made of its answer
    fallback: Any = False  # if LM Studio can't answer, and it's asked quietly
    max_tokens: int = 4
    # Sure-asking (off when `sure` is None): its answers as (WORD, what it means), in its prompt
    # at {options}, one a line, as "WORD: what it means"; `options_of(*inputs)` for answers
    # made from the inputs (the memories offered, the tools he has).
    options: tuple[tuple[str, str], ...] = ()
    options_of: Callable[..., tuple[tuple[str, str], ...]] | None = None
    sure: float | None = None
    unsure: Any = _FALLBACK

    def ask(self, lm, model: str | None, *inputs, quiet: bool = True):
        """Its answer for these inputs. If LM Studio can't answer: the fallback, quietly
        (as Holly asks: he answers as he would have), or with `quiet` off (the evals, and the
        checks whose callers handle it), the error."""
        _last.odds = None
        try:
            if self.sure is not None:
                return self._ask_sure(lm, model, inputs)
            text = lm.ask(self.prompt_with(self.options_of(*inputs) if self.options_of else self.options),
                          self.asked(*inputs), model, max_tokens=self.max_tokens, temperature=0)
        except Exception:
            if not quiet:
                raise
            return self.fallback
        return self.read(text, *inputs)

    def prompt_with(self, options) -> str:
        """Its prompt with these answers put in, in this order (none: as it's written)."""
        if "{options}" not in self.prompt:
            return self.prompt
        return self.prompt.replace("{options}", "\n".join(f"{w}: {meaning}" for w, meaning in options))

    def _ask_sure(self, lm, model, inputs):
        options = tuple(self.options_of(*inputs) if self.options_of else self.options)
        words = [w.upper() for w, _ in options]
        asked, orders = self.asked(*inputs), []
        ask_odds = getattr(lm, "ask_odds", None)
        for order in (options, options[::-1]):
            if ask_odds is None:  # a stand-in with no odds: read as before
                return self.read(lm.ask(self.prompt_with(order), asked, model, max_tokens=self.max_tokens,
                                        temperature=0), *inputs)
            text, odds = ask_odds(self.prompt_with(order), asked, model, self.max_tokens, 0.0)
            if odds is None:  # LM Studio gave no logprobs: its text, as before
                return self.read(text, *inputs)
            orders.append(word_odds(odds, words))
        word = verdict(orders, self.sure)
        _last.odds = dict(orders=orders, word=word, sure=self.sure)
        if word is None:
            return self.fallback if self.unsure is _FALLBACK else self.unsure
        return self.read(word, *inputs)


def take_odds() -> dict | None:
    """The odds the last sure-asked check in this thread weighed ({"orders": [{word: chance}],
    "word": its answer or None, "sure"}), once; None if it wasn't sure-asked."""
    odds, _last.odds = getattr(_last, "odds", None), None
    return odds


def word_odds(odds: dict[str, float], words: list[str]) -> dict[str, float]:
    """Each answer word's chance, from the first token's odds (first_word_odds, upper case): a
    token that's the word, or the start of that word alone ("PA" of PAST, not "N" of NO and
    NONE), counts to it. What's left over counts to no word."""
    out = dict.fromkeys(words, 0.0)
    for token, p in odds.items():
        starting = [w for w in words if token and w.startswith(token)]
        if token in out:
            out[token] += p
        elif len(starting) == 1:
            out[starting[0]] += p
    return {w: round(p, 4) for w, p in out.items()}


def verdict(orders: list[dict[str, float]], sure: float) -> str | None:
    """The word at least `sure` likely in every order, or None (unsure)."""
    for w in orders[0] if orders else ():
        if all(o.get(w, 0.0) >= sure for o in orders):
            return w
    return None


REGISTRY: dict[str, Decision] = {}


def register(d: Decision) -> Decision:
    assert d.name not in REGISTRY, d.name
    REGISTRY[d.name] = d
    return d


# Readers ----------------------------------------------------------------------------


def starts(word: str) -> Callable[..., bool]:
    """Does the answer start with `word` (YES, PAST, DO)?"""
    return lambda text, *inputs: text.strip().upper().startswith(word)


def tool_named(text: str, tools) -> str | None:
    """The tool its answer names, if it's one of `tools`."""
    text = text.strip().lower()
    word = text.split()[0].strip(".,:;!\"'") if text else ""
    return word if word in tools else None


def numbered(text: str) -> int:
    """The number its answer starts with; 0 for none."""
    m = re.match(r"\W*(\d+)", text)
    return int(m.group(1)) if m else 0


def all_decisions() -> dict[str, Decision]:
    """Every decision, registered: the modules that hold them, imported."""
    from . import archive, offers, status, timers  # noqa: F401

    return REGISTRY
