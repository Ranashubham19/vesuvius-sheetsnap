"""Ensure small platform variation cannot hide changes to the data or conclusions."""
from pathlib import Path
import sys

import pytest


def test_replay_limits(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from compare_replay import compare
    path = "/experiments/3/texture/Dist+Straight/p10_ct"
    compare(35.70094680786133, 35.70142364501953, path)
    with pytest.raises(ValueError, match="Metric drift"):
        compare(35.70094680786133, 35.70152364501953, path)
    with pytest.raises(ValueError, match="Metric drift"):
        compare(35.70094680786133, 35.70142364501953, path.replace("texture", "methods"))
    with pytest.raises(ValueError, match="Value drift"):
        compare({"converged": True}, {"converged": False})
    with pytest.raises(ValueError, match="Value drift"):
        compare({"n": 715536}, {"n": 715535})
    with pytest.raises(ValueError, match="Nonfinite"):
        compare({"optimality": 1e-8}, {"optimality": float("inf")})
