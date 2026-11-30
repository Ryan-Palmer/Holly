"""Browser steps with the screen shown (look="always"), on real pages saved with their marked
screenshots. Skipped unless run with `pytest -m lmstudio`. Cases and bars in
tests/browser_looks.py: 30 November, 20/26 look-based and 26/29 ordinary steps right."""

import pytest

from app import browser_steps as bs
from tests.browser_cases import right
from tests.browser_looks import CASES, TEXT, page

pytestmark = pytest.mark.lmstudio

ALL = CASES + TEXT


@pytest.fixture(scope="module")
def lm(lmstudio):
    from app.config import load_config
    from app.evals import alone

    alone(load_config().llm.model)
    return lmstudio


@pytest.mark.parametrize("name, page_name, said, done, wanted, trap", ALL, ids=[c[0] for c in ALL])
def test_step_with_the_screen(lm, name, page_name, said, done, wanted, trap):
    p, jpg = page(page_name)
    items = bs.offered(p["elements"])
    c = bs.choose(lm, lm.cfg.model, said, done, p["title"], p["url"], items, look="always", shot=lambda: jpg)
    got = f"{c.action}" + (f" ({items[c.action.n]['name'][:70]})" if c.action.n is not None else "")
    assert right(c.action, items, wanted), f"got {got} [{c.how}]"
