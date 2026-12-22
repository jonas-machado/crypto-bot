import math

import numpy as np
import pandas as pd

from app.services.indicators import compute_indicators, extract_latest_snapshot


def _make_ohlcv(n: int = 250) -> pd.DataFrame:
    rng = np.random.default_rng(42)
    timestamps = pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC")
    base = 1000.0 + np.cumsum(rng.normal(0.5, 8.0, size=n))
    base = np.maximum(base, 50.0)
    high = base + rng.uniform(1.0, 10.0, size=n)
    low = base - rng.uniform(1.0, 10.0, size=n)
    open_ = np.roll(base, 1)
    open_[0] = base[0]
    volume = rng.uniform(100.0, 1000.0, size=n)
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": open_,
            "high": high,
            "low": low,
            "close": base,
            "volume": volume,
        }
    )


def test_compute_indicators_and_snapshot_has_no_nan() -> None:
    df = _make_ohlcv(250)
    enriched = compute_indicators(df)

    expected_cols = [
        "ema_9",
        "ema_21",
        "ema_50",
        "ema_200",
        "macd",
        "macd_signal",
        "macd_diff",
        "adx_14",
        "rsi_14",
        "stoch_k",
        "stoch_d",
        "bb_upper",
        "bb_middle",
        "bb_lower",
        "atr_14",
        "volume_ratio",
        "obv",
    ]
    for col in expected_cols:
        assert col in enriched.columns

    snap = extract_latest_snapshot(enriched)
    assert snap["price"] is not None
    assert 0.0 <= snap["rsi_14"] <= 100.0
    assert snap["summary"]["trend"] in {"Alta", "Baixa", "Neutro"}

    for _key, value in snap.items():
        if isinstance(value, float):
            assert not math.isnan(value)
            assert not math.isinf(value)
