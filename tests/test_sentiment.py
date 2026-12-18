"""Part F rules and no-lookahead alignment."""
import pathlib, sys
import numpy as np, pandas as pd
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from ethmeter import core  # noqa: E402


def test_f1_fresh_spike_then_sustained():
    d = pd.date_range("2026-01-01", periods=30, freq="D")
    v = [50] * 12 + [72] + [80] * 17          # first >= 70 after 12 days below, then sustained >= 75
    s = core.fg_daily_scores(pd.Series(v, d))
    assert s.F1.iloc[12] == -1 and s.F1.iloc[18] == -1   # within 7 days of the spike
    assert s.F1.iloc[19] == -0.5                          # spike older than 7 days, still >= 75
    assert core.fg_daily_scores(pd.Series([15] * 5, d[:5])).F1.iloc[-1] == 0.5


def test_f2_thresholds_without_history():
    idx = pd.date_range("2026-01-01", periods=5, freq="h")
    f24 = pd.Series([0.0006, 0.00035, -0.0003, -0.00005, 0.0001], idx)
    r7 = pd.Series([0.1, 0.1, 0.1, -0.05, 0.1], idx)
    got = core.f2_score(f24, pd.Series(np.nan, idx), r7).tolist()
    assert got == [-1.0, -0.5, 1.0, 0.5, 0.0], got


def test_daily_value_used_only_from_next_day():
    idx = pd.date_range("2026-03-01 20:00", periods=8, freq="h")   # rows read at 21:00 .. 04:00 next day
    fg = pd.Series([10.0, 90.0], pd.to_datetime(["2026-02-28", "2026-03-01"]))
    a = core.asof(fg, idx, pd.Timedelta(days=1))
    assert a[idx[0]] == 10 and a[idx[3]] == 90      # row 23:00 is read at 00:00 on 2 Mar -> uses 1 Mar value
    assert a[idx[2]] == 10                          # row 22:00 read at 23:00 on 1 Mar -> still 28 Feb


if __name__ == "__main__":
    for f in [test_f1_fresh_spike_then_sustained, test_f2_thresholds_without_history, test_daily_value_used_only_from_next_day]:
        f()
    print("sentiment OK")


def test_fg_used_from_when_read():
    obs = pd.Series([19.0, 24.0], pd.to_datetime(["2026-12-17 05:00", "2026-12-18 05:16"]))
    idx = pd.date_range("2026-12-18 03:00", periods=4, freq="h")       # rows read at 04:00 .. 07:00
    sc = core.sentiment_scores(idx, obs, None, pd.Series(0.0, idx))
    assert sc.fg.tolist() == [19.0, 19.0, 24.0, 24.0], sc.fg.tolist()  # 24 counts from the 06:00 reading on
    assert sc.F1.tolist() == [0.5, 0.5, 0.0, 0.0], sc.F1.tolist()
