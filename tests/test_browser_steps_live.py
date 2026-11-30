"""Browser control's step choice on the real model, escalating, on real saved pages. Skipped
unless run with `pytest -m lmstudio`. The cases and the bar are in tests/browser_cases.py."""

import pytest

from app import browser_steps as bs
from tests.browser_cases import CASES, page, right

pytestmark = pytest.mark.lmstudio


@pytest.fixture(scope="module")
def lm(lmstudio):
    from app.config import load_config
    from app.evals import alone

    alone(load_config().llm.model)
    return lmstudio


@pytest.mark.parametrize("name, page_name, said, done, wanted, trap", CASES, ids=[c[0] for c in CASES])
def test_step(lm, name, page_name, said, done, wanted, trap):
    p = page(page_name)
    items = bs.offered(p["elements"])
    c = bs.choose(lm, lm.cfg.model, said, done, p["title"], p["url"], items)
    got = f"{c.action}" + (f" ({items[c.action.n]['name'][:70]})" if c.action.n is not None else "")
    assert right(c.action, items, wanted), f"got {got} [{c.how}, sure {c.sure}]"
