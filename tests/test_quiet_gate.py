"""A line far quieter than the crew's own speech, that Whisper is unsure of, isn't theirs
(listen.QuietGate): a lone "Starbug" at -50 dB, over a phone on Steam Link, was taken as a request
(4 December). The levels below are that session's and a morning's at the desk mic."""

import numpy as np

from app.listen import QuietGate, level_db


def phone():
    g = QuietGate()
    for level, sure in [(-36.0, -0.12), (-38.2, -0.04), (-37.4, -0.08), (-39.0, -0.15), (-39.3, -0.13)]:
        g.heard(level, sure)
    return g


def test_the_phantom_starbug_is_dropped():
    assert phone().too_quiet(-50.4, -1.49)


def test_their_own_lines_are_kept():
    g = phone()
    assert not g.too_quiet(-35.0, -0.57)  # "Could you pause the music here, please?" over the music
    assert not g.too_quiet(-31.8, -0.37)  # "Great stuff"
    assert not g.too_quiet(-52.0, -0.2)  # quiet, but Whisper is sure: said from across the room


def test_measured_against_them_not_a_fixed_level():
    desk = QuietGate()  # the desk mic at home hears them far quieter than the phone does
    for level in (-41.4, -49.6, -47.0, -46.5):
        desk.heard(level, -0.1)
    assert not desk.too_quiet(-50.0, -0.9)  # an unsure line at their own level: theirs
    assert desk.too_quiet(-64.7, -1.13)  # the room's "Starbug" at home


def test_nothing_is_dropped_until_theres_a_reference():
    g = QuietGate()
    g.heard(-36.0, -0.1)
    g.heard(-37.0, -0.1)
    assert not g.too_quiet(-70.0, -3.0)


def test_unsure_lines_dont_set_the_reference():
    g = QuietGate()
    for _ in range(5):
        g.heard(-60.0, -1.2)  # junk let through: not a measure of them
    assert g.reference() is None


def test_level():
    assert level_db(np.full(1600, 0.1, np.float32)) == -20.0
    assert level_db(np.zeros(0, np.float32)) == -120.0
