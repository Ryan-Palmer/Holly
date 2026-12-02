"""Text cleaned for the voice (app/speech_text.py)."""


def test_a_number_starting_the_text_is_no_list_marker():
    # "42. That's the answer." lost its 42 (the code review, 2 December); a list's numbers still go.
    from app.speech_text import clean_for_speech, speech_problems

    assert clean_for_speech("42. That's the answer.") == "42. That's the answer."
    assert "1." not in clean_for_speech("Eggs:\n1. Eggs\n2. Milk") and not speech_problems("1987. A good year.")
    # In a list, its first number too (the code review, 2 December).
    assert clean_for_speech("1. Preheat the oven.\n2. Mix the flour.") == "Preheat the oven. Mix the flour."
    # As spoken, a sentence at a time.
    from app.speech_text import SentenceChunker

    c = SentenceChunker()
    said = c.feed("1. Preheat the oven to 200.\n2. Mix the flour in. ") + c.flush()
    assert not any(s.startswith(("1", "2")) for s in said), said
