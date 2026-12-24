from typing import Any

import optuna
import pandas as pd

from app.services.backtester import run_backtest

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


def run_walk_forward_optimization(
    df: pd.DataFrame,
    strategy_name: str,
    n_trials: int = 30,
    train_ratio: float = 0.70,
    initial_balance_brl: float = 10000.0,
    trade_amount_brl: float = 1000.0,
    fee_rate: float = 0.001,
    slippage_rate: float = 0.0005,
) -> dict[str, Any]:
    """
    Degrau 1 — Otimização Quantitativa com Optuna (TPE) e validação Walk-Forward estrita:
    - Otimiza parâmetros de gestão de risco (SL, TP, Trailing) APENAS nos primeiros 70% dos candles.
    - Valida o vencedor nos últimos 30% inéditos (Out-of-Sample) para detectar overfitting.
    """
    if strategy_name == "ml_lgbm":
        raise ValueError(
            "Para otimizar a estratégia de IA, use o módulo de Treinamento LightGBM (Degrau 2)."
        )

    total_len = len(df)
    if total_len < 240:
        raise ValueError(
            "Histórico insuficiente para Walk-Forward (mínimo 240 candles; recomendado 720+)."
        )

    split_idx = int(total_len * train_ratio)
    train_df = df.iloc[:split_idx].reset_index(drop=True)
    # Inclui janela de aquecimento de 60 candles antes da validação sem vazar para o treino
    warmup = 60
    val_start = max(0, split_idx - warmup)
    val_df = df.iloc[val_start:].reset_index(drop=True)

    if len(train_df) < 120 or len(val_df) < 80:
        raise ValueError("Divisão treino/validação insuficiente. Aumente o número de candles.")

    sampler = optuna.samplers.TPESampler(seed=42)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        sl = trial.suggest_float("stop_loss_pct", 1.0, 8.0, step=0.5)
        tp = trial.suggest_float("take_profit_pct", 2.0, 16.0, step=0.5)
        use_trailing = trial.suggest_categorical("use_trailing", [True, False])
        trailing = (
            trial.suggest_float("trailing_stop_pct", 1.0, 6.0, step=0.5) if use_trailing else None
        )
        trailing_act = (
            trial.suggest_float("trailing_activation_pct", 1.0, 5.0, step=0.5)
            if use_trailing
            else 2.0
        )

        # Garante razão risco/retorno razoável (TP >= SL)
        if tp < sl:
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
            fee_rate=fee_rate,
            slippage_rate=slippage_rate,
        )
        return _quant_score(bt)

    study.optimize(objective, n_trials=max(10, min(n_trials, 80)), show_progress_bar=False)
    best = study.best_params

    best_sl = float(best["stop_loss_pct"])
    best_tp = float(best["take_profit_pct"])
    best_trailing = float(best["trailing_stop_pct"]) if best.get("use_trailing") else None
    best_trailing_act = float(best.get("trailing_activation_pct", 2.0))

    in_sample_bt = run_backtest(
        df=train_df,
        strategy_name=strategy_name,
        initial_balance_brl=initial_balance_brl,
        trade_amount_brl=trade_amount_brl,
        stop_loss_pct=best_sl,
        take_profit_pct=best_tp,
        trailing_stop_pct=best_trailing,
        trailing_activation_pct=best_trailing_act,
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
        fee_rate=fee_rate,
        slippage_rate=slippage_rate,
    )

    # Veredito honesto de robustez fora da amostra
    oos_ret = float(out_of_sample_bt["total_return_pct"])
    oos_bh = float(out_of_sample_bt["buy_and_hold_return_pct"])
    oos_trades = int(out_of_sample_bt["total_trades"])
    is_ret = float(in_sample_bt["total_return_pct"])

    if oos_trades == 0:
        verdict = "SEM_OPERACOES"
        verdict_reason = (
            "Os parâmetros vencedores não geraram trades no período inédito (30% finais). "
            "Tente uma janela maior ou outro timeframe."
        )
    elif oos_ret > 0 and (oos_ret >= oos_bh or oos_ret >= is_ret * 0.35):
        verdict = "ROBUSTO"
        verdict_reason = (
            "Aprovado na validação fora da amostra: manteve retorno positivo em dados inéditos."
        )
    elif oos_ret > 0:
        verdict = "MODERADO"
        verdict_reason = (
            "Retorno positivo fora da amostra, mas inferior ao treino. "
            "Use no modo Paper Trading antes de qualquer risco real."
        )
    else:
        verdict = "OVERFITTING"
        verdict_reason = (
            "Os parâmetros foram bem no passado (treino), mas ficaram negativos nos 30% inéditos. "
            "Sinal clássico de overfitting — evite aplicar cegamente."
        )

    return {
        "strategy": strategy_name,
        "trials_executed": len(study.trials),
        "total_candles": total_len,
        "train_candles": len(train_df),
        "validation_candles": len(val_df),
        "best_score": round(float(study.best_value), 3),
        "best_params": {
            "stop_loss_pct": best_sl,
            "take_profit_pct": best_tp,
            "trailing_stop_pct": best_trailing if best_trailing is not None else 0.0,
            "trailing_activation_pct": best_trailing_act,
        },
        "verdict": verdict,
        "verdict_reason": verdict_reason,
        "in_sample": _summarize_bt(in_sample_bt),
        "out_of_sample": _summarize_bt(out_of_sample_bt),
    }
