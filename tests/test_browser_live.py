"""Browser control's pick on the real model: which video on a real, saved YouTube page do
they mean? Skipped unless run with `pytest -m lmstudio`.

Bar (set before the first run, 30 November): at least 32 of the 35 right, and no click at
all on the five NONE cases (what they asked for isn't on the page): a wrong video played is
worse than "it's not there"."""

import json
from pathlib import Path

import pytest

from app import browser

pytestmark = pytest.mark.lmstudio

PAGES = Path(__file__).parent / "data" / "browser"

# (page, what they said, the videos that would be right by position, 1-based; () = NONE)
CASES = [
    ("tom_scott_rollercoaster", "play the Tom Scott video about rollercoasters", (1, 2)),
    ("tom_scott_rollercoaster", "the one where he's scared of rollercoasters", (1,)),
    ("tom_scott_rollercoaster", "the rollercoaster that doesn't stop automatically", (2,)),
    ("tom_scott_rollercoaster", "the one in Melbourne", (2,)),
    ("tom_scott_rollercoaster", "the theme park in the nuclear power plant", (6,)),
    ("tom_scott_rollercoaster", "the zip line that goes round corners", (9,)),
    ("tom_scott_rollercoaster", "the podcast one", (3,)),
    ("tom_scott_rollercoaster", "the second one", (2,)),
    ("tom_scott_rollercoaster", "the swimming pool one", (10,)),
    ("tom_scott_rollercoaster", "the Shakespeare robot arm one", (12,)),
    ("tom_scott_rollercoaster", "the one about water slides at Disneyland", ()),
    ("scott_manley_videos", "the telescope one", (2,)),
    ("scott_manley_videos", "the one about the Blackbird", (15,)),
    ("scott_manley_videos", "the DJ mixer one", (22,)),
    ("scott_manley_videos", "the nuclear chain reaction video", (16,)),
    ("scott_manley_videos", "the newest deep space update", (4,)),
    ("scott_manley_videos", "the one about the history of the moon", (12,)),
    ("scott_manley_videos", "the first one", (1,)),
    ("scott_manley_videos", "the Jared Isaacman interview", (8,)),
    ("scott_manley_videos", "the one where they catch a Starship", (7,)),
    ("scott_manley_videos", "the one about the Challenger disaster", ()),
    ("scott_manley_videos", "the supercomputer one", (21,)),
    ("rocket_launch", "the Artemis two launch", (2,)),
    ("rocket_launch", "the countdown compilation in different languages", (5,)),
    ("rocket_launch", "the shuttle launch with the loud audio", (9,)),
    ("rocket_launch", "the ESA Ariane one", (15,)),
    ("rocket_launch", "the one from Guardian News", (2,)),
    ("rocket_launch", "the Falcon Heavy test flight with the Tesla in space", ()),
    ("rocket_launch", "the last one", (15,)),
    ("pasta_recipe", "the Andy Cooks one", (2,)),
    ("pasta_recipe", "the Gigi Hadid pasta", (6,)),
    ("pasta_recipe", "the baked ziti", (8,)),
    ("pasta_recipe", "the Joshua Weissman one pot pasta", (7,)),
    ("pasta_recipe", "a carbonara recipe", ()),
    ("pasta_recipe", "the lemon garlic one", (5,)),
]


@pytest.fixture(scope="module")
def lm(lmstudio):
    from app.config import load_config
    from app.evals import alone

    alone(load_config().llm.model)
    return lmstudio


@pytest.mark.parametrize("name, said, right", CASES, ids=[f"{n}: {s}" for n, s, _ in CASES])
def test_pick(lm, name, said, right):
    items = json.loads((PAGES / f"{name}.json").read_text(encoding="utf-8"))["items"]
    got = browser.pick(lm, lm.cfg.model, said, items)
    got = None if got is None else got + 1
    if right:
        assert got in right, f"wanted {right}, got {got}: {items[got - 1]['label'][:80] if got else 'NONE'}"
    else:
        assert got is None, f"wanted NONE, got {got}: {items[got - 1]['label'][:80]}"
