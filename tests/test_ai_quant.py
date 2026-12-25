from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd

from app.services import ml_trainer
from app.services.optimizer import run_walk_forward_optimization
from app.services.paper_trader import resolve_effective_risk_pcts
from app.services.regime import detect_market_regime
from app.strategies.adaptive_regime import AdaptiveRegimeStrategy
from app.strategies.base import SignalAction
from app.strategies.ml_lgbm import MlLgbmStrategy


def _make_synthetic_ohlcv(n: int = 420, seed: int = 42) -> pd.DataFrame:
    """Gera série sintética com ciclos de alta e baixa para testes determinísticos."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 12 * np.pi, n)
    trend = 100.0 + 15.0 * np.sin(t) + 0.04 * np.arange(n)
    noise = rng.normal(0.0, 0.8, size=n)
    closes = np.maximum(10.0, trend + noise)
    opens = np.roll(closes, 1)
    opens[0] = closes[0]
    highs = np.maximum(opens, closes) * (1.0 + rng.uniform(0.003, 0.015, size=n))
    lows = np.minimum(opens, closes) * (1.0 - rng.uniform(0.003, 0.015, size=n))
    volumes = rng.uniform(500.0, 3500.0, size=n)

    start = datetime(2026, 1, 1, tzinfo=UTC)
    timestamps = [start + timedelta(minutes=15 * i) for i in range(n)]
    return pd.DataFrame(
        {
            "timestamp": timestamps,
            "open": opens,
            "high": highs,
            "low": lows,
            "close": closes,
            "volume": volumes,
        }
    )


def test_walk_forward_optimizer_runs_and_returns_verdict() -> None:
    df = _make_synthetic_ohlcv(340)
    result = run_walk_forward_optimization(
        df=df,
        strategy_name="ema_rsi",
        n_trials=10,
        initial_balance_brl=10000.0,
        trade_amount_brl=1000.0,
    )

    assert result["strategy"] == "ema_rsi"
    assert result["trials_executed"] == 10
    assert result["verdict"] in {"ROBUSTO", "MODERADO", "OVERFITTING", "SEM_OPERACOES"}
    assert result["best_params"]["stop_loss_pct"] >= 1.0
    assert "use_atr_stops" in result["best_params"]
    assert "total_return_pct" in result["in_sample"]
    assert "total_return_pct" in result["out_of_sample"]


def test_ml_feature_matrix_and_triple_barrier_labels() -> None:
    df = _make_synthetic_ohlcv(320)
    feats = ml_trainer.build_feature_matrix(df)
    assert list(feats.columns) == ml_trainer.FEATURE_COLUMNS
    assert len(feats.columns) == 20
    # Após aquecimento de ~55 candles, não deve haver NaNs
    assert feats.iloc[80:].isna().sum().sum() == 0

    labels = ml_trainer.build_triple_barrier_labels(
        df, horizon=10, take_profit_pct=2.0, stop_loss_pct=1.5
    )
    valid = labels.dropna()
    assert len(valid) == len(df) - 10
    assert set(valid.unique()).issubset({0.0, 1.0})


def test_ml_trainer_and_live_strategy_roundtrip(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ml_trainer, "MODELS_DIR", tmp_path)
    df = _make_synthetic_ohlcv(420)

    meta = ml_trainer.train_ml_model(
        df=df,
        symbol="SOL/USDT",
        timeframe="15m",
        horizon=10,
        take_profit_pct=2.0,
        stop_loss_pct=1.5,
        buy_threshold=0.55,
        save_model=True,
    )

    assert meta["symbol"] == "SOL/USDT"
    assert meta["timeframe"] == "15m"
    assert meta["train_samples"] >= 100
    assert meta["val_samples"] >= 40
    assert 0.0 <= meta["metrics"]["roc_auc"] <= 1.0
    assert len(meta["top_features"]) == 8

    models = ml_trainer.list_trained_models()
    assert len(models) == 1
    assert models[0]["symbol"] == "SOL/USDT"

    df.attrs["symbol"] = "SOL/USDT"
    df.attrs["timeframe"] = "15m"
    strat = MlLgbmStrategy()
    signal = strat.evaluate(df, has_open_position=False)
    assert signal.action in {SignalAction.BUY, SignalAction.HOLD}
    assert 0.0 <= signal.confidence <= 1.0

    assert ml_trainer.delete_trained_model(models[0]["model_path"]) is True
    assert ml_trainer.list_trained_models() == []


def test_degrau3_regime_atr_and_ml_optuna(tmp_path, monkeypatch) -> None:
    monkeypatch.setattr(ml_trainer, "MODELS_DIR", tmp_path)
    df = _make_synthetic_ohlcv(420)

    # 1. Detector de regime + Estratégia adaptativa
    reg = detect_market_regime(df)
    assert reg["regime"] in {"BULL_TREND", "SIDEWAYS", "BEAR_TREND"}
    assert reg["atr_pct"] is not None

    adaptive = AdaptiveRegimeStrategy()
    sig = adaptive.evaluate(df, has_open_position=False)
    assert sig.action in {SignalAction.BUY, SignalAction.HOLD, SignalAction.SELL}

    # 2. ATR stops dinâmicos com clamping de segurança
    eff_sl, eff_tr = resolve_effective_risk_pcts(
        stop_loss_pct=3.0,
        trailing_stop_pct=2.5,
        atr_pct=1.8,
        use_atr_stops=True,
        atr_sl_mult=2.0,
        atr_trailing_mult=1.5,
    )
    assert eff_sl == 3.6
    assert eff_tr == 2.7

    # 3. Optuna otimizando a própria estratégia de IA LightGBM
    ml_trainer.train_ml_model(
        df=df,
        symbol="SOL/USDT",
        timeframe="15m",
        horizon=10,
        take_profit_pct=2.0,
        stop_loss_pct=1.5,
        buy_threshold=0.55,
        save_model=True,
    )
    opt_ml = run_walk_forward_optimization(
        df=df,
        strategy_name="ml_lgbm",
        n_trials=10,
        symbol="SOL/USDT",
        timeframe="15m",
    )
    assert opt_ml["strategy"] == "ml_lgbm"
    assert "buy_threshold" in opt_ml["best_params"]
    assert "sell_threshold" in opt_ml["best_params"]
    assert opt_ml["verdict"] in {"ROBUSTO", "MODERADO", "OVERFITTING", "SEM_OPERACOES"}

    assert ml_trainer.update_model_thresholds("SOL/USDT", "15m", 0.62, 0.36) is True
    reloaded = ml_trainer.load_trained_model("SOL/USDT", "15m")
    assert reloaded is not None
    assert reloaded["metadata"]["buy_threshold"] == 0.62
