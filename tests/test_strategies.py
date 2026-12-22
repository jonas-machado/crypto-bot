import numpy as np
import pandas as pd
import pytest

from app.services.indicators import compute_indicators
from app.strategies.base import SignalAction
from app.strategies.registry import get_strategy, list_strategies


def test_strategy_registry() -> None:
    names = {s["name"] for s in list_strategies()}
    assert {"ema_rsi", "bollinger_rsi"}.issubset(names)

    with pytest.raises(ValueError):
        get_strategy("estrategia_inexistente")


def test_bollinger_rsi_oversold_buy_signal() -> None:
    n = 60
    timestamps = pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC")
    # Lateralização seguida de queda brusca para romper a banda inferior e derrubar o RSI (<35)
    drop = np.array([992.0, 984.0, 972.0, 958.0, 940.0, 920.0, 895.0, 860.0])
    prices = np.concatenate([np.full(52, 1000.0), drop])
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": prices,
            "high": prices + 3.0,
            "low": prices - 3.0,
            "close": prices,
            "volume": np.full(n, 500.0),
        }
    )
    enriched = compute_indicators(df)
    strategy = get_strategy("bollinger_rsi")
    result = strategy.evaluate(enriched, has_open_position=False)
    assert result.action == SignalAction.BUY


def test_ema_rsi_handles_insufficient_history() -> None:
    df = pd.DataFrame(
        {
            "timestamp": pd.date_range("2026-01-01", periods=10, freq="5min", tz="UTC"),
            "open": np.full(10, 100.0),
            "high": np.full(10, 101.0),
            "low": np.full(10, 99.0),
            "close": np.full(10, 100.0),
            "volume": np.full(10, 50.0),
        }
    )
    strategy = get_strategy("ema_rsi")
    result = strategy.evaluate(compute_indicators(df), has_open_position=False)
    assert result.action == SignalAction.HOLD
