""""Thanks", "cheers", "that's all": the crew done with him. He doesn't answer, and nods off at
once instead of after awake_s, so a room with guests needn't keep quiet for 15 s (15 December)."""

import asyncio
import time
from types import SimpleNamespace

import numpy as np
import pytest

from app import listen
from app.listen import QuietGate, done_with_him

WAKE = {"holly", "hollie", "holley"}


@pytest.mark.parametrize("text", [
    # heard live, and answered (event logs, 28 November to 14 December)
    "Thank you.", "Thanks.", "Cool, thanks.", "Great, thanks Holly", "That's perfect, thank you.",
    "Thank you very much.", "Thank you darling", "Cheers, my love.", "Thanks, mate.",
    # and as the user put it
    "Cheers.", "That's all, thanks.", "Okay, that's all, thank you", "Thank you, Holly.", "Holly, thanks",
    "No, that's all, thanks", "Lovely, cheers!", "Ta.", "Thanks for that", "That's it, thank you.",
    "Thank you so much, Holly!",
])
def test_a_line_that_only_thanks_him_or_ends_it_is_done(text):
    assert done_with_him(text, WAKE)


@pytest.mark.parametrize("text", [
    "No thanks.", "No, thanks",  # answers his question: he carries on
    "That's it?",  # a question
    "Thanks. What's the weather tomorrow?",  # something else asked
    "Thank you Holly, that was really useful.",  # more to it: he may answer
    "Play some music, thanks", "That's it for the timer, cancel it",
    "Thanks for sharing your answer.", "Thank you, God. Thank you, God.",
    "Spring Boot, go ahead, go ahead, cheers.", "Sam said thanks for the lasagne.",
])
def test_anything_more_isnt(text):
    assert not done_with_him(text, WAKE)


class Player:
    def __init__(self):
        self.log, self.last_played = [], None

    def ready(self):
        self.log.append("ready")

    def doze(self):
        self.log.append("doze")

    def close(self):
        pass


def heard_holly(cfg, lines):
    """A listening Holly, awake, who hears `lines` in turn and then is stopped."""
    holly = listen.ListeningHolly.__new__(listen.ListeningHolly)
    holly.cfg, holly.wake_words = cfg, WAKE
    holly.awake_until, holly.deaf_until = float("inf"), 0.0
    holly.quiet, holly.player, holly.hush, holly.loopback = QuietGate(), Player(), None, None
    holly.stt = SimpleNamespace(last={"logprob": -0.1})
    holly.background = SimpleNamespace(stop=lambda: None)
    holly.stop_monitor = lambda: None
    holly.mic = SimpleNamespace(close=lambda: None)
    holly.logged, holly.answered = [], []
    holly._log_heard = lambda u, started, outcome: holly.logged.append(outcome)
    holly.echo_tail, holly.detector = 0.0, SimpleNamespace(reset=lambda: None)
    queue = list(lines)

    async def start():
        pass

    async def next_utterance():
        if not queue:
            raise KeyboardInterrupt
        return SimpleNamespace(audio=np.full(1600, 0.05, dtype=np.float32), text=queue.pop(0),
                               speech_end=time.perf_counter() + 0.1, duration_ms=100)  # said now

    async def heard(u):
        return u.text

    async def respond(text, times):
        holly.answered.append(text)

    holly.start, holly.next_utterance, holly._heard, holly.respond = start, next_utterance, heard, respond
    return holly


def test_thanks_while_hes_awake_puts_him_to_sleep_unanswered(cfg):
    holly = heard_holly(cfg, ["Cheers, Holly."])
    asyncio.run(holly.run())
    assert holly.answered == [] and holly.logged == ["done"]
    assert holly.awake_until < float("inf") and holly.player.log[-1] == "doze"


def test_after_it_he_needs_his_name_again(cfg):
    """Asleep, "thanks" said to someone else is not for him, and a line with his name is."""
    holly = heard_holly(cfg, ["That's all, thank you.", "What's for tea tonight?", "Holly, what's the time?"])
    asyncio.run(holly.run())
    assert holly.logged == ["done", "not for him", "for him"]
    assert holly.answered == ["Holly, what's the time?"]


@pytest.mark.parametrize("text, done", [
    ("Okay, thanks.", False),  # "Want it full screen?": a yes
    ("No thank you.", False),  # a no
    ("Lovely, cheers.", False),
    ("No, that's all, thanks.", True),  # "Anything else?": done
    ("That's it, thank you.", True),
])
def test_just_after_he_asks_something_only_a_line_that_ends_it_is_done(text, done):
    assert done_with_him(text, WAKE, asked=True) is done
    assert done_with_him(text, WAKE)  # after a statement, each is


def test_thanks_after_his_question_is_answered(cfg):
    holly = heard_holly(cfg, ["Okay, thanks."])
    holly.convo = SimpleNamespace(history=[{"role": "user", "content": "Play the video"},
                                           {"role": "assistant", "content": "It's playing. Want it full screen?"}])
    asyncio.run(holly.run())
    assert holly.answered == ["Okay, thanks."] and holly.logged == ["for him"]
