from typing import Any

import optuna
import pandas as pd

from app.services.backtester import run_backtest
from app.services.indicators import compute_indicators
from app.services.ml_trainer import (
    FEATURE_COLUMNS,
    build_feature_matrix,
    load_trained_model,
    simulate_ml_backtest,
)

optuna.logging.set_verbosity(optuna.logging.WARNING)


def _quant_score(bt: dict[str, Any]) -> float:
    """
    Score quantitativo balanceado (anti-overfitting):
    premia retorno e Sharpe, penaliza drawdown e penaliza estratégias que quase não operam.
    """
    trades = int(bt.get("total_trades", 0))
    ret = float(bt.get("total_return_pct", 0.0))
    sharpe = float(bt.get("sharpe_ratio", 0.0))
    dd = float(bt.get("max_drawdown_pct", 0.0))
    win_rate = float(bt.get("win_rate_pct", 0.0))

    if trades == 0:
        return -50.0
    low_trades_penalty = 0.0 if trades >= 3 else (3 - trades) * 4.0
    return ret + (1.5 * sharpe) + (0.04 * (win_rate - 50.0)) - (0.75 * dd) - low_trades_penalty


def _summarize_bt(bt: dict[str, Any]) -> dict[str, Any]:
    return {
        "period_start": bt["period_start"],
        "period_end": bt["period_end"],
        "candles_analyzed": bt["candles_analyzed"],
        "total_return_pct": bt["total_return_pct"],
        "buy_and_hold_return_pct": bt["buy_and_hold_return_pct"],
        "net_profit_brl": bt["net_profit_brl"],
        "total_trades": bt["total_trades"],
        "win_rate_pct": bt["win_rate_pct"],
        "profit_factor": bt["profit_factor"],
        "max_drawdown_pct": bt["max_drawdown_pct"],
        "sharpe_ratio": bt["sharpe_ratio"],
        "total_fees_brl": bt["total_fees_brl"],
    }


def _compute_verdict(
    in_sample_bt: dict[str, Any],
    out_of_sample_bt: dict[str, Any],
) -> tuple[str, str]:
    oos_ret = float(out_of_sample_bt["total_return_pct"])
    oos_bh = float(out_of_sample_bt["buy_and_hold_return_pct"])
    oos_trades = int(out_of_sample_bt["total_trades"])
    is_ret = float(in_sample_bt["total_return_pct"])

    if oos_trades == 0:
        return (
            "SEM_OPERACOES",
            "Os parâmetros vencedores não geraram trades no período inédito (30% finais). "
            "Tente uma janela maior ou outro timeframe.",
        )
    if oos_ret > 0 and (oos_ret >= oos_bh or oos_ret >= is_ret * 0.35):
        return (
            "ROBUSTO",
            "Aprovado na validação fora da amostra: manteve retorno positivo em dados inéditos.",
        )
    if oos_ret > 0:
        return (
            "MODERADO",
            "Retorno positivo fora da amostra, mas inferior ao treino. "
            "Use no modo Paper Trading antes de qualquer risco real.",
        )
    return (
        "OVERFITTING",
        "Os parâmetros foram bem no passado (treino), mas ficaram negativos nos 30% inéditos. "
        "Sinal clássico de overfitting — evite aplicar cegamente.",
    )


def _optimize_ml_strategy(
    df: pd.DataFrame,
    symbol: str | None,
    timeframe: str | None,
    n_trials: int,
    train_ratio: float,
    initial_balance_brl: float,
    trade_amount_brl: float,
    fee_rate: float,
    slippage_rate: float,
) -> dict[str, Any]:
    """Degrau 3: Optuna otimiza limiares de confiança + stops (fixo ou ATR) da própria IA."""
    bundle = load_trained_model(symbol=symbol, timeframe=timeframe)
    if bundle is None:
        raise ValueError(
            "Treine primeiro um modelo de IA no Degrau 2 para este par antes de otimizá-lo."
        )

    model = bundle["model"]
    enriched = compute_indicators(df)
    feats = build_feature_matrix(enriched)
    valid_mask = feats.notna().all(axis=1)
    clean_idx = feats.index[valid_mask]
    if len(clean_idx) < 160:
        raise ValueError("Candles válidos insuficientes após aquecimento. Aumente o histórico.")

    x_all = feats.loc[clean_idx][FEATURE_COLUMNS]
    df_all = enriched.loc[clean_idx].reset_index(drop=True)
    probs_all = model.predict_proba(x_all)[:, 1]

    split = int(len(df_all) * train_ratio)
    train_df = df_all.iloc[:split].reset_index(drop=True)
    train_probs = probs_all[:split]
    val_df = df_all.iloc[split:].reset_index(drop=True)
    val_probs = probs_all[split:]

    if len(train_df) < 80 or len(val_df) < 40:
        raise ValueError("Divisão treino/validação insuficiente. Aumente o número de candles.")

    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        buy_th = trial.suggest_float("buy_threshold", 0.50, 0.72, step=0.02)
        sell_th = trial.suggest_float("sell_threshold", 0.24, 0.46, step=0.02)
        if sell_th >= buy_th - 0.08:
            return -100.0

        use_atr = trial.suggest_categorical("use_atr_stops", [True, False])
        use_tp = trial.suggest_categorical("use_take_profit", [False, True])
        tp = trial.suggest_float("take_profit_pct", 2.0, 16.0, step=0.5) if use_tp else None
        trailing_act = trial.suggest_float("trailing_activation_pct", 1.0, 4.5, step=0.5)

        if use_atr:
            atr_sl = trial.suggest_float("atr_sl_mult", 1.2, 4.0, step=0.2)
            atr_tr = trial.suggest_float("atr_trailing_mult", 1.0, 3.4, step=0.2)
            sl = 3.0
            tr: float | None = 2.5
        else:
            sl = trial.suggest_float("stop_loss_pct", 1.0, 7.5, step=0.5)
            tr = trial.suggest_float("trailing_stop_pct", 1.0, 5.5, step=0.5)
            atr_sl = 2.0
            atr_tr = 1.5
            if tp is not None and tp < sl:
                return -100.0

        bt = simulate_ml_backtest(
            val_df=train_df,
            probs=train_probs,
            buy_threshold=buy_th,
            sell_threshold=sell_th,
            initial_balance_brl=initial_balance_brl,
            trade_amount_brl=trade_amount_brl,
            stop_loss_pct=sl,
            take_profit_pct=tp,
            trailing_stop_pct=tr,
            trailing_activation_pct=trailing_act,
            use_atr_stops=use_atr,
            atr_sl_mult=atr_sl,
            atr_trailing_mult=atr_tr,
            fee_rate=fee_rate,
            slippage_rate=slippage_rate,
        )
        return _quant_score(bt)

    study.optimize(objective, n_trials=max(10, min(n_trials, 80)), show_progress_bar=False)
    best = study.best_params

    best_use_atr = bool(best.get("use_atr_stops", False))
    best_buy_th = round(float(best["buy_threshold"]), 2)
    best_sell_th = round(float(best["sell_threshold"]), 2)
    best_sl = float(best.get("stop_loss_pct", 3.0))
    best_tp = float(best["take_profit_pct"]) if best.get("use_take_profit") else None
    best_tr = float(best.get("trailing_stop_pct", 2.5))
    best_tr_act = float(best.get("trailing_activation_pct", 2.0))
    best_atr_sl = round(float(best.get("atr_sl_mult", 2.0)), 2)
    best_atr_tr = round(float(best.get("atr_trailing_mult", 1.5)), 2)

    in_sample_bt = simulate_ml_backtest(
        val_df=train_df,
        probs=train_probs,
        buy_threshold=best_buy_th,
        sell_threshold=best_sell_th,
        initial_balance_brl=initial_balance_brl,
        trade_amount_brl=trade_amount_brl,
        stop_loss_pct=best_sl,
        take_profit_pct=best_tp,
        trailing_stop_pct=best_tr,
        trailing_activation_pct=best_tr_act,
        use_atr_stops=best_use_atr,
        atr_sl_mult=best_atr_sl,
        atr_trailing_mult=best_atr_tr,
        fee_rate=fee_rate,
        slippage_rate=slippage_rate,
    )
    out_of_sample_bt = simulate_ml_backtest(
        val_df=val_df,
        probs=val_probs,
        buy_threshold=best_buy_th,
        sell_threshold=best_sell_th,
        initial_balance_brl=initial_balance_brl,
        trade_amount_brl=trade_amount_brl,
        stop_loss_pct=best_sl,
        take_profit_pct=best_tp,
        trailing_stop_pct=best_tr,
        trailing_activation_pct=best_tr_act,
        use_atr_stops=best_use_atr,
        atr_sl_mult=best_atr_sl,
        atr_trailing_mult=best_atr_tr,
        fee_rate=fee_rate,
        slippage_rate=slippage_rate,
    )

    verdict, verdict_reason = _compute_verdict(in_sample_bt, out_of_sample_bt)

    return {
        "strategy": "ml_lgbm",
        "trials_executed": len(study.trials),
        "total_candles": len(df),
        "train_candles": len(train_df),
        "validation_candles": len(val_df),
        "best_score": round(float(study.best_value), 3),
        "best_params": {
            "stop_loss_pct": best_sl,
            "take_profit_pct": best_tp if best_tp is not None else 0.0,
            "trailing_stop_pct": best_tr,
            "trailing_activation_pct": best_tr_act,
            "use_atr_stops": best_use_atr,
            "atr_sl_mult": best_atr_sl,
            "atr_trailing_mult": best_atr_tr,
            "buy_threshold": best_buy_th,
            "sell_threshold": best_sell_th,
        },
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "in_sample": _summarize_bt(in_sample_bt),
        "out_of_sample": _summarize_bt(out_of_sample_bt),
    }


def run_walk_forward_optimization(
    df: pd.DataFrame,
    strategy_name: str,
    n_trials: int = 30,
    train_ratio: float = 0.70,
    initial_balance_brl: float = 10000.0,
    trade_amount_brl: float = 1000.0,
    fee_rate: float = 0.001,
    slippage_rate: float = 0.0005,
    symbol: str | None = None,
    timeframe: str | None = None,
) -> dict[str, Any]:
    """
    Degrau 1 & 3 — Otimização Quantitativa com Optuna (TPE) e validação Walk-Forward estrita:
    - Otimiza parâmetros de risco (SL fixo ou ATR dinâmico, TP opcional / Trailing livre)
      e, para `ml_lgbm`, também os limiares de confiança da IA nos primeiros 70% dos candles.
    - Valida o vencedor nos últimos 30% inéditos (Out-of-Sample) para detectar overfitting.
    """
    total_len = len(df)
    if total_len < 240:
        raise ValueError(
            "Histórico insuficiente para Walk-Forward (mínimo 240 candles; recomendado 720+)."
        )

    if strategy_name == "ml_lgbm":
        return _optimize_ml_strategy(
            df=df,
            symbol=symbol or df.attrs.get("symbol"),
            timeframe=timeframe or df.attrs.get("timeframe"),
            n_trials=n_trials,
            train_ratio=train_ratio,
            initial_balance_brl=initial_balance_brl,
            trade_amount_brl=trade_amount_brl,
            fee_rate=fee_rate,
            slippage_rate=slippage_rate,
        )

    split_idx = int(total_len * train_ratio)
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    # Inclui janela de aquecimento de 60 candles antes da validação sem vazar para o treino
    warmup = 60
    val_start = max(0, split_idx - warmup)
    val_df = df.iloc[val_start:].reset_index(drop=True)

    if symbol:
        train_df.attrs["symbol"] = symbol
        val_df.attrs["symbol"] = symbol
    if timeframe:
        train_df.attrs["timeframe"] = timeframe
        val_df.attrs["timeframe"] = timeframe

    if len(train_df) < 120 or len(val_df) < 80:
        raise ValueError("Divisão treino/validação insuficiente. Aumente o número de candles.")

    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        use_atr = trial.suggest_categorical("use_atr_stops", [True, False])
        use_tp = trial.suggest_categorical("use_take_profit", [False, True])
        tp = trial.suggest_float("take_profit_pct", 2.0, 16.0, step=0.5) if use_tp else None
        trailing_act = trial.suggest_float("trailing_activation_pct", 1.0, 4.5, step=0.5)

        if use_atr:
            atr_sl = trial.suggest_float("atr_sl_mult", 1.2, 4.0, step=0.2)
            atr_tr = trial.suggest_float("atr_trailing_mult", 1.0, 3.4, step=0.2)
            sl = 3.0
            trailing: float | None = 2.5
        else:
            sl = trial.suggest_float("stop_loss_pct", 1.0, 8.0, step=0.5)
            use_trailing = (
                True
                if not use_tp
                else trial.suggest_categorical("use_trailing", [True, False])
            )
            trailing = (
                trial.suggest_float("trailing_stop_pct", 1.0, 6.0, step=0.5)
                if use_trailing
                else None
            )
            atr_sl = 2.0
            atr_tr = 1.5
            if tp is not None and tp < sl:
                return -100.0

        bt = run_backtest(
            df=train_df,
            strategy_name=strategy_name,
            initial_balance_brl=initial_balance_brl,
            trade_amount_brl=trade_amount_brl,
            stop_loss_pct=sl,
            take_profit_pct=tp,
            trailing_stop_pct=trailing,
            trailing_activation_pct=trailing_act,
            use_atr_stops=use_atr,
            atr_sl_mult=atr_sl,
            atr_trailing_mult=atr_tr,
            fee_rate=fee_rate,
            slippage_rate=slippage_rate,
        )
        return _quant_score(bt)

    study.optimize(objective, n_trials=max(10, min(n_trials, 80)), show_progress_bar=False)
    best = study.best_params

    best_use_atr = bool(best.get("use_atr_stops", False))
    best_use_tp = bool(best.get("use_take_profit", False))
    best_sl = float(best.get("stop_loss_pct", 3.0))
    best_tp = float(best["take_profit_pct"]) if best_use_tp else None
    best_trailing = (
        2.5
        if best_use_atr
        else (
            float(best["trailing_stop_pct"])
            if (not best_use_tp or best.get("use_trailing"))
            else None
        )
    )
    best_trailing_act = float(best.get("trailing_activation_pct", 2.0))
    best_atr_sl = round(float(best.get("atr_sl_mult", 2.0)), 2)
    best_atr_tr = round(float(best.get("atr_trailing_mult", 1.5)), 2)

    in_sample_bt = run_backtest(
        df=train_df,
        strategy_name=strategy_name,
        initial_balance_brl=initial_balance_brl,
        trade_amount_brl=trade_amount_brl,
        stop_loss_pct=best_sl,
        take_profit_pct=best_tp,
        trailing_stop_pct=best_trailing,
        trailing_activation_pct=best_trailing_act,
        use_atr_stops=best_use_atr,
        atr_sl_mult=best_atr_sl,
        atr_trailing_mult=best_atr_tr,
        fee_rate=fee_rate,
        slippage_rate=slippage_rate,
    )

    out_of_sample_bt = run_backtest(
        df=val_df,
        strategy_name=strategy_name,
        initial_balance_brl=initial_balance_brl,
        trade_amount_brl=trade_amount_brl,
        stop_loss_pct=best_sl,
        take_profit_pct=best_tp,
        trailing_stop_pct=best_trailing,
        trailing_activation_pct=best_trailing_act,
        use_atr_stops=best_use_atr,
        atr_sl_mult=best_atr_sl,
        atr_trailing_mult=best_atr_tr,
        fee_rate=fee_rate,
        slippage_rate=slippage_rate,
    )

    verdict, verdict_reason = _compute_verdict(in_sample_bt, out_of_sample_bt)

    return {
        "strategy": strategy_name,
        "trials_executed": len(study.trials),
        "total_candles": total_len,
        "train_candles": len(train_df),
        "validation_candles": len(val_df),
        "best_score": round(float(study.best_value), 3),
        "best_params": {
            "stop_loss_pct": best_sl,
            "take_profit_pct": best_tp if best_tp is not None else 0.0,
            "trailing_stop_pct": best_trailing if best_trailing is not None else 0.0,
            "trailing_activation_pct": best_trailing_act,
            "use_atr_stops": best_use_atr,
            "atr_sl_mult": best_atr_sl,
            "atr_trailing_mult": best_atr_tr,
        },
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "in_sample": _summarize_bt(in_sample_bt),
        "out_of_sample": _summarize_bt(out_of_sample_bt),
    }
