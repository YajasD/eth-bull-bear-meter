import sys, numpy as np, pandas as pd
sys.path.insert(0, "/home/claude/eth-meter")
from ethmeter import core, __main__ as cli

f = pd.read_csv("/home/claude/data/eth_etf_flows.csv", parse_dates=["date"]).set_index("date").flow

def streak_frame(f, small=10.0):
    """Run of consecutive same-sign days; days with |flow| < small neither extend nor break a run."""
    sign, n, cum, rows = 0, 0, 0.0, []
    for d, x in f.items():
        s = 0 if abs(x) < small else int(np.sign(x))
        if s != 0:
            if s == sign: n += 1; cum += x
            else: sign, n, cum = s, 1, x
        rows.append((d, sign * n, cum if sign else 0.0))
    return pd.DataFrame(rows, columns=["date", "streak", "cum"]).set_index("date")

def g1(st, n_full=3, cum_full=150, n_half=2, cum_half=100):
    s, c = st.streak, st.cum
    return pd.Series(np.select([(s <= -n_full) & (c <= -cum_full), (s >= n_full) & (c >= cum_full),
                                (s <= -n_half) & (c <= -cum_half), (s >= n_half) & (c >= cum_half)],
                               [-1.0, 1.0, -0.5, 0.5], 0.0), st.index)

st = streak_frame(f)
daily = pd.DataFrame({"flow": f, "streak": st.streak, "cum": st.cum, "G1": g1(st),
                      "G2": np.tanh(f.rolling(5).sum() / 300), "sum5": f.rolling(5).sum(), "sum20": f.rolling(20).sum()})
daily["G3"] = np.tanh(daily.sum20 / 1000)

h = core.regularize(cli.read_csv("/home/claude/data/eth.csv"))
c = h.close
# available from the next day 12:00 UTC (Farside completes overnight); reading time of hourly row t is t+1h
avail = daily.copy(); avail.index = avail.index + pd.Timedelta(days=1, hours=12)
H = avail.reindex(h.index + pd.Timedelta(hours=1), method="ffill"); H.index = h.index
H = H.loc["2024-07-25":]
fwd = {k: (c.shift(-n * 24) / c - 1).reindex(H.index) for k, n in [("f7", 7), ("f30", 30)]}
print("Correlation with next 7d / 30d ETH return (hourly, Jul 2024 - Dec 2026):")
for g in ["G1", "G2", "G3"]:
    print(f"  {g}: 7d {H[g].corr(fwd['f7']):+.3f}  30d {H[g].corr(fwd['f30']):+.3f}")
print("\nNext-return by G1 state (avg %, % up, share of time):")
for v in [-1, -0.5, 0, 0.5, 1]:
    m = H.G1 == v
    print(f"  G1={v:+.1f}: time {m.mean()*100:5.1f}%  7d {fwd['f7'][m].mean()*100:+6.2f}% (up {(fwd['f7'][m]>0).mean()*100:4.0f}%)  30d {fwd['f30'][m].mean()*100:+6.2f}%")
print("  all:     7d %+.2f%%  30d %+.2f%%" % (fwd['f7'].mean()*100, fwd['f30'].mean()*100))
# Event study: first day a signal turns on (daily), return from next day 12:00 UTC
print("\nEvent study (signal first turns on; price from the hour it becomes usable):")
ev = daily.G1.copy()
for v in [-1, 1]:
    on = (ev == v) & (ev.shift(1) != v)
    rets = []
    for d in on.index[on]:
        t0 = d + pd.Timedelta(days=1, hours=11)  # row whose reading time is d+1 12:00
        if t0 not in c.index: continue
        p0 = c[t0]; r = {k: c.get(t0 + pd.Timedelta(days=n)) for k, n in [("7d", 7), ("14d", 14), ("30d", 30)]}
        rets.append({"date": d.date(), "flowcum": daily.cum[d], **{k: (x / p0 - 1) * 100 if x else np.nan for k, x in r.items()}})
    R = pd.DataFrame(rets)
    print(f"  G1 {v:+d}: {len(R)} events | 7d avg {R['7d'].mean():+.1f}% (up {(R['7d']>0).mean()*100:.0f}%) | 14d {R['14d'].mean():+.1f}% | 30d {R['30d'].mean():+.1f}% (up {(R['30d']>0).mean()*100:.0f}%)")
    R.to_csv(f"/home/claude/backtest/etf_events_{'out' if v<0 else 'in'}.csv", index=False)
# Same-day / contemporaneous check: is the flow just following price? corr of 5d flow with PAST 7d return
past7 = (c / c.shift(7 * 24) - 1).reindex(H.index)
print("\nCorrelation G2 with PAST 7d return (does flow follow price?): %+.3f" % H.G2.corr(past7))
H.to_pickle("/home/claude/backtest/etf_hourly.pkl"); daily.to_pickle("/home/claude/backtest/etf_daily.pkl")
