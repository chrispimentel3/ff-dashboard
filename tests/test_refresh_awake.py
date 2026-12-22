"""tools/refresh_watch.py: the daily run waits for a real wake."""
from types import SimpleNamespace

import pytest

from tools import refresh_watch as w


@pytest.mark.parametrize("out, want", [
    ("Current System Capabilities are: CPU Graphics Audio Network \n", True),
    ("Current System Capabilities are: CPU Network \n", False),
    ("", True),
])
def test_awake(monkeypatch, out, want):
    monkeypatch.setattr(w.subprocess, "run", lambda *a, **k: SimpleNamespace(stdout=out))
    assert w.awake() is want
