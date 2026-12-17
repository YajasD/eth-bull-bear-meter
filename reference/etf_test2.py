import sys, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/eth-meter"); sys.path.insert(0, "/home/claude/backtest")
from ethmeter import core, __main__ as cli
from bt_meter_exits import run as run_rule
H = pd.read_pickle("etf_hourly.pkl")
h = core.regularize(cli.read_csv("/home/claude/data/eth.csv")); c = h.close
out = core.compute(h); sc = out["scores"].copy()
idx = H.index
f30 = (c.shift(-720) / c - 1).reindex(idx); f7 = (c.shift(-168) / c - 1).reindex(idx)
m1 = out["m1"].reindex(idx)
# incremental: within meter bands, does G1 sign still separate returns?
df = pd.DataFrame({"m1": m1, "G1": H.G1, "G2": H.G2, "f30": f30, "f7": f7}).dropna()
df["band"] = pd.cut(df.m1, [0, 40, 60, 100], labels=["<40", "40-60", ">60"])
print("Next-30d avg % by meter band x ETF state (G1<0 outflow streak / 0 / >0 inflow streak):")
print(df.assign(g=np.sign(df.G1)).groupby(["band", "g"], observed=True).f30.agg(lambda x: f"{x.mean()*100:+.1f}% (n={len(x)//24}d)").unstack().to_string())
import numpy.linalg as la
X = np.c_[np.ones(len(df)), df.m1, df.G2]; b = la.lstsq(X, df.f30, rcond=None)[0]
print("\nOLS next-30d on meter & G2 (std units):", {k: round(v, 3) for k, v in zip(["meter", "G2"], b[1:] * [df.m1.std(), df.G2.std()] / df.f30.std())})
print("corr(meter, G2) = %.2f" % df.m1.corr(df.G2))

# meters with a part G (avg of G1, G2) at different weights, ETF period only
sc = sc.reindex(idx); sc["G1"] = H.G1; sc["G2"] = H.G2
def meter(sc, w):
    parts = {p: sc[[k for k in sc if k[0] == p and k in core.INPUTS or (p == "G" and k in ("G1", "G2"))]].mean(axis=1) for p in w}
    P = pd.DataFrame(parts); W = pd.Series(w)
    return 50 + 50 * (P * W).sum(axis=1) / W.sum()
V1 = {"A": 25, "B": 25, "C": 25, "D": 10, "E": 15}
o, hi, lo = (h[k].reindex(idx).to_numpy() for k in ("open", "high", "low"))
rows = []
for gw in (0, 10, 15, 20, 30):
    w = dict(V1, **({"G": gw} if gw else {}))
    m = meter(sc, w)
    d = pd.DataFrame({"m": m, "f30": f30, "f7": f7}).dropna()
    d["z"] = pd.cut(d.m, [0, 20, 40, 60, 80, 100], labels=["0-20", "20-40", "40-60", "60-80", "80-100"], include_lowest=True)
    bands = d.groupby("z", observed=False).f30.mean() * 100
    # long-only >= 60 at 00:00 UTC, 1x
    daily = m[m.index.hour == 0]; pos = pd.Series(np.where(daily >= 60, 1, 0), daily.index).shift(1, freq="h").reindex(idx, method="ffill").fillna(0)
    r = pos * (c.reindex(idx).pct_change()) - pos.diff().abs().fillna(0) * 0.0007; eq = (1 + r.fillna(0)).cumprod()
    yrs = (idx[-1] - idx[0]).days / 365.25
    # rule B from the earlier test
    t = run_rule(o, hi, lo, m.to_numpy(), idx, entry=50, min_bear=72, stop=35, trail=(60, 50), lev=1.0)
    rows.append({"G weight": gw, "corr 30d": round(d.m.corr(d.f30), 3), "corr 7d": round(d.m.corr(d.f7), 3),
                 **{f"30d {k}": round(v, 1) for k, v in bands.items()},
                 "long>=60 %/yr": round((eq.iloc[-1] ** (1 / yrs) - 1) * 100, 1), "long>=60 maxDD": round((eq / eq.cummax() - 1).min() * 100, 1),
                 "ruleB total %": round(((1 + t.ret).prod() - 1) * 100, 1) if len(t) else None, "ruleB trades": len(t)})
pd.set_option("display.width", 250)
print("\nJul 2024 - Dec 2026, meter v1 with a part G added (G = avg of streak score G1 and 5-day flow G2):")
print(pd.DataFrame(rows).to_string(index=False))
bh = c.reindex(idx); print("ETH buy & hold over same period: %.1f%%/yr" % (((bh.iloc[-1] / bh.iloc[0]) ** (365.25 / (idx[-1] - idx[0]).days) - 1) * 100))
# halves
for a, b2 in [("2024-07-25", "2025-09-30"), ("2025-10-01", "2026-12-15")]:
    dd = pd.DataFrame({"G1": H.G1, "G2": H.G2, "f30": f30}).loc[a:b2].dropna()
    print(f"{a[:7]}..{b2[:7]}: corr G1 {dd.G1.corr(dd.f30):+.3f}, G2 {dd.G2.corr(dd.f30):+.3f}")
