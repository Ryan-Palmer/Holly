"""Text cleaned for the voice (app/speech_text.py)."""


def test_a_number_starting_the_text_is_no_list_marker():
    # "42. That's the answer." lost its 42 (the code review, 2 December); a list's numbers still go.
    from app.speech_text import clean_for_speech, speech_problems

    assert clean_for_speech("42. That's the answer.") == "42. That's the answer."
    assert "1." not in clean_for_speech("Eggs:\n1. Eggs\n2. Milk") and not speech_problems("1987. A good year.")
