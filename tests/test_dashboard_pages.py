"""Smoke test: every dashboard page renders without an exception (read-only, uses real project files)."""

from pathlib import Path

import pytest

pytest.importorskip("streamlit")
pytest.importorskip("plotly")

from streamlit.testing.v1 import AppTest  # noqa: E402

VIEWS = Path(__file__).resolve().parent.parent / "dashboard" / "views"
PAGES = sorted(VIEWS.glob("*.py"))


def test_all_pages_are_registered_in_app():
    app = (VIEWS.parent / "app.py").read_text(encoding="utf-8")
    assert PAGES, "no dashboard views found"
    for p in PAGES:
        assert p.name in app, f"{p.name} is not in the navigation"


@pytest.mark.parametrize("page", PAGES, ids=[p.stem for p in PAGES])
def test_page_renders_without_exception(page):
    at = AppTest.from_file(str(page), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]


def test_app_entry_point_renders():
    at = AppTest.from_file(str(VIEWS.parent / "app.py"), default_timeout=180)
    at.run()
    assert not at.exception, [e.value for e in at.exception]
