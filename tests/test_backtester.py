import numpy as np
import pandas as pd

from app.services.backtester import run_backtest


def test_backtest_runs_with_fees_and_metrics() -> None:
    n = 300
    timestamps = pd.date_range("2026-01-01", periods=n, freq="15min", tz="UTC")
    x = np.linspace(0, 12 * np.pi, n)
    close = 1000.0 + 80.0 * np.sin(x) + np.linspace(0, 40.0, n)
    df = pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": np.roll(close, 1),
            "high": close + 6.0,
            "low": close - 6.0,
            "close": close,
            "volume": np.full(n, 300.0),
        }
    )
    df.loc[0, "open"] = df.loc[0, "close"]

    result = run_backtest(
        df=df,
        strategy_name="bollinger_rsi",
        initial_balance_brl=10000.0,
        trade_amount_brl=2000.0,
        stop_loss_pct=3.0,
        take_profit_pct=6.0,
        trailing_stop_pct=2.0,
        fee_rate=0.001,
        slippage_rate=0.0005,
    )

    assert result["candles_analyzed"] == n
    assert result["initial_balance_brl"] == 10000.0
    assert result["total_trades"] >= 1
    assert result["total_fees_brl"] > 0.0
    assert result["max_drawdown_pct"] >= 0.0
    assert len(result["equity_curve"]) > 10
