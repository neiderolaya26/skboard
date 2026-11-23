"""Shared fixtures: the demo projects are generated once per test session in a temporary store."""

import os
import pathlib
import runpy

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def demo_store(tmp_path_factory) -> pathlib.Path:
    """Runs examples/demo.py into a throwaway store (binary + regression projects with OOT backtests)."""
    store = tmp_path_factory.mktemp("store")
    old = os.environ.get("SKBOARD_STORE")
    os.environ["SKBOARD_STORE"] = str(store)
    runpy.run_path(str(ROOT / "examples" / "demo.py"), run_name="__main__")
    yield store
    if old is None:
        os.environ.pop("SKBOARD_STORE", None)
    else:
        os.environ["SKBOARD_STORE"] = old
