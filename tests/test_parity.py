"""Parts A-E must match reference/eth_meter.py exactly (the spec's source of truth)."""
import importlib.util, pathlib, sys
import numpy as np, pandas as pd

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from ethmeter import core, sample  # noqa: E402

spec = importlib.util.spec_from_file_location("ref", ROOT / "reference" / "eth_meter.py")
ref = importlib.util.module_from_spec(spec); spec.loader.exec_module(ref)


def test_parity_full_and_250d():
    h = sample.candles(end="2023-06-01")
    for data in (h, h.iloc[-250 * 24:]):
        rc = ref.components(data); rm, rp = ref.meter(rc)
        out = core.compute(data)
        sc = out["scores"][list(rc.columns)]
        pd.testing.assert_frame_equal(sc.astype(float), rc.astype(float), check_dtype=False, rtol=0, atol=1e-12)
        pd.testing.assert_series_equal(out["m1"], rm.rename("meter_v1"), rtol=0, atol=1e-12)
    # full history vs last 250 days give the same latest reading
    a = core.compute(h)["m1"].iloc[-1]; b = core.compute(h.iloc[-250 * 24:])["m1"].iloc[-1]
    assert abs(a - b) < 0.05, (a, b)


if __name__ == "__main__":
    test_parity_full_and_250d(); print("parity OK")
