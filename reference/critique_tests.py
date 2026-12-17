import sys, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/eth-meter"); sys.path.insert(0, ".")
from ethmeter import core, __main__ as cli
from bt_meter_exits import run as run_rule
h = core.regularize(cli.read_csv("/home/claude/data/eth.csv")); c = h.close
out = core.compute(h); sc = out["scores"]; f = out["features"]; idx = sc.index
f30 = (c.shift(-720) / c - 1).reindex(idx)
o, hi, lo = (h[k].reindex(idx).to_numpy() for k in ("open", "high", "low"))
V1 = {"A": 25, "B": 25, "C": 25, "D": 10, "E": 15}
P = {"A": ["A1", "A2", "A3", "A4"], "B": ["B1", "B2", "B3", "B4", "B5"], "C": ["C1", "C2", "C3"], "D": ["D1", "D2"], "E": ["E"]}

def meter(S, parts=P, w=V1, e_dynamic=False):
    pt = pd.DataFrame({p: S[k].mean(axis=1) for p, k in parts.items()})
    W = pd.DataFrame({p: w[p] for p in w}, index=S.index).astype(float)
    if e_dynamic:
        W.loc[f.dd90.reindex(S.index) >= -0.25, "E"] = 0.0   # E counts only in deep drawdowns
    return 50 + 50 * (pt * W).sum(axis=1) / W.sum(axis=1)

def evaluate(m, name):
    d = pd.DataFrame({"m": m, "f30": f30}).dropna()
    z = pd.cut(d.m, [0, 20, 40, 60, 80, 100], include_lowest=True)
    b = d.groupby(z, observed=False).f30.mean() * 100
    daily = m[m.index.hour == 0]; pos = pd.Series(np.where(daily >= 60, 1, 0), daily.index).shift(1, freq="h").reindex(idx, method="ffill").fillna(0)
    r = pos * c.reindex(idx).pct_change() - pos.diff().abs().fillna(0) * 0.0007; eq = (1 + r.fillna(0)).cumprod(); yrs = (idx[-1] - idx[0]).days / 365.25
    t = run_rule(o, hi, lo, m.to_numpy(), idx, entry=50, min_bear=72, stop=35, trail=(60, 50), lev=1.0)
    teq = np.r_[1, (1 + t.ret).cumprod().to_numpy()]
    return {"variant": name, "corr30": round(d.m.corr(d.f30), 3), "max": round(m.max(), 1), "min": round(m.min(), 1),
            "80-100 %time": round((m >= 80).mean() * 100, 1), "30d@0-20": round(b.iloc[0], 1), "30d@80-100": round(b.iloc[-1], 1),
            "long>=60 %/yr": round((eq.iloc[-1] ** (1 / yrs) - 1) * 100, 1), "long>=60 DD": round((eq / eq.cummax() - 1).min() * 100, 1),
            "ruleB %/yr": round((teq[-1] ** (1 / yrs) - 1) * 100, 1)}

S = sc.copy()
# RSI(14d) regime on the same rolling-daily RSI the E1 sign uses
delta = c.diff(24); g = delta.clip(lower=0).rolling(336).mean(); l = (-delta.clip(upper=0)).rolling(336).mean()
rsi = (100 - 100 / (1 + g / l)).reindex(idx)
S["RSI"] = np.where(rsi > 55, 1, np.where(rsi < 45, -1, 0))
ema200 = c.ewm(span=4800, adjust=False).mean().reindex(idx); S["E200"] = np.sign(c.reindex(idx) - ema200)
rows = [evaluate(meter(S), "v1 as is"),
        evaluate(meter(S, dict(P, B=["B1", "B2", "B3", "B4"])), "B5 dropped"),
        evaluate(meter(S, dict(P, B=["B1", "B2", "B3", "B4", "RSI"])), "B5 -> RSI regime"),
        evaluate(meter(S, dict(P, B=["B1", "B2", "B3", "B4", "E200"])), "B5 -> close vs 200d EMA"),
        evaluate(meter(S, e_dynamic=True), "E weight only in deep drawdowns")]
pd.set_option("display.width", 250)
print("Full history Jun 2020 - Dec 2026, v1 variants:"); print(pd.DataFrame(rows).to_string(index=False))
print("\ncorr B5 with B3: %.2f | B5 with B4: %.2f | A1 with E200: %.2f" % (S.B5.corr(S.B3), S.B5.corr(S.B4), S.A1.corr(S.E200)))
# halves for the two B5 replacements and E
for a, b2 in [("2020", "2023"), ("2024", "2026")]:
    sub = lambda m: pd.DataFrame({"m": m, "f30": f30}).loc[a:b2].dropna()
    print(a, b2, {n: round(sub(m).m.corr(sub(m).f30), 3) for n, m in [("v1", meter(S)), ("RSI", meter(S, dict(P, B=["B1", "B2", "B3", "B4", "RSI"]))), ("E dyn", meter(S, e_dynamic=True))]})

# ETF: dollars vs ETH units
fl = pd.read_csv("/home/claude/data/eth_etf_flows.csv", parse_dates=["date"]).set_index("date").flow
px = c.resample("1D").last().reindex(fl.index, method="ffill")
eth_units = fl * 1e6 / px / 1e3   # thousand ETH
print("\nETF flows: median |daily| $%.0fm; in ETH %.0fk. ETH price in sample $%.0f-$%.0f" % (fl.abs().median(), eth_units.abs().median(), px.min(), px.max()))
fwd = (c.shift(-720) / c - 1)
def g_eval(series, small, full, half, scale, label):
    tmp = series.copy()
    sign, n, cm, rows2 = 0, 0, 0.0, []
    for x in tmp.to_numpy():
        sx = 0 if abs(x) < small else (1 if x > 0 else -1)
        if sx:
            if sx == sign: n += 1; cm += x
            else: sign, n, cm = sx, 1, x
        rows2.append((sign * n, cm if sign else 0.0))
    st = pd.DataFrame(rows2, columns=["s", "c"], index=tmp.index)
    g1 = pd.Series(np.select([(st.s <= -3) & (st.c <= -full), (st.s >= 3) & (st.c >= full), (st.s <= -2) & (st.c <= -half), (st.s >= 2) & (st.c >= half)], [-1., 1., -.5, .5], 0.), tmp.index)
    g2 = np.tanh(tmp.rolling(5, min_periods=1).sum() / scale)
    hh = h.index[h.index >= "2024-07-25"]
    al = lambda s: pd.Series(s.set_axis(s.index + pd.Timedelta(days=1, hours=12)).reindex(hh + pd.Timedelta(hours=1), method="ffill").to_numpy(), hh)
    G1, G2 = al(g1), al(g2); fw = fwd.reindex(hh)
    ev = (g1 == -1) & (g1.shift(1) != -1)
    return {"units": label, "G1 corr30": round(G1.corr(fw), 3), "G2 corr30": round(G2.corr(fw), 3), "outflow streak events": int(ev.sum()),
            "% time G1=-1": round((G1 == -1).mean() * 100, 1)}
print(pd.DataFrame([g_eval(fl, 10, 150, 100, 300, "US$m ($150m / $300m)"),
                    g_eval(eth_units, 4, 60, 40, 120, "thousand ETH (60k / 120k)"),
                    g_eval(eth_units, 5, 100, 70, 200, "thousand ETH (100k / 200k, critique's)")]).to_string(index=False))
