"""v2 rules: ETF flows scored in ETH, part E weighted only in deep drawdowns, v1 untouched."""
import pathlib, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from ethmeter import core  # noqa: E402


def test_etf_streak_in_eth_units():
    d = pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-07"])
    flows = pd.Series([-50.0, -50.0, -100.0], d)                     # the $50m, $50m, $100m example
    at_2500 = core.etf_daily_scores(flows, pd.Series(2500.0, d)).G1.tolist()
    at_5000 = core.etf_daily_scores(flows, pd.Series(5000.0, d)).G1.tolist()
    assert at_2500 == [0.0, -0.5, -1.0], at_2500                      # 80k ETH over 3 days at $2,500
    assert at_5000 == [0.0, 0.0, -0.5], at_5000                       # only 40k ETH at $5,000


def test_dynamic_e_only_in_v2():
    idx = pd.date_range("2026-01-01", periods=2, freq="h")
    sc = pd.DataFrame({k: 1.0 for k in ["A1", "A2", "A3", "A4", "B1", "B2", "B3", "B4", "B5", "C1", "C2", "C3", "D1", "D2"]}, idx)
    sc["E"] = 0.0; sc["E_active"] = [0.0, 1.0]
    m1, _ = core.meter(sc, "v1"); m2, _ = core.meter(sc, "v2")
    assert abs(m1.iloc[0] - 92.5) < 1e-9 and abs(m2.iloc[0] - 100.0) < 1e-9   # E inactive: v2 reaches 100
    assert abs(m2.iloc[1] - m1.iloc[1]) < 1e-9                                # E active: same as v1 (F, G missing)


if __name__ == "__main__":
    test_etf_streak_in_eth_units(); test_dynamic_e_only_in_v2(); print("v2 OK")
