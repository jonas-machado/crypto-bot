import math
from typing import Any

import numpy as np
import pandas as pd

from app.services.indicators import compute_indicators
from app.services.paper_trader import (
    PositionState,
    RiskConfig,
    evaluate_exit_rules,
    resolve_effective_risk_pcts,
)
from app.strategies.base import SignalAction
from app.strategies.registry import get_strategy


def run_backtest(
    df: pd.DataFrame,
    strategy_name: str,
    initial_balance_brl: float = 10000.0,
    trade_amount_brl: float = 1000.0,
    stop_loss_pct: float = 3.0,
    take_profit_pct: float | None = 6.0,
    trailing_stop_pct: float | None = 2.5,
    trailing_activation_pct: float = 2.0,
    use_atr_stops: bool = False,
    atr_sl_mult: float = 2.0,
    atr_trailing_mult: float = 1.5,
    fee_rate: float = 0.001,
    slippage_rate: float = 0.0005,
) -> dict[str, Any]:
    """
    Executa backtest realista vela a vela (sem look-ahead bias) compartilhando
    exatamente os mesmos indicadores, estratégias e regras de risco do paper trader.
    """
    if df.empty or len(df) < 60:
        raise ValueError("Histórico insuficiente para backtest (mínimo 60 candles).")

    strategy = get_strategy(strategy_name)
    enriched = compute_indicators(df)
    if df.attrs:
        enriched.attrs.update(df.attrs)
    risk = RiskConfig(
        stop_loss_pct=stop_loss_pct,
        take_profit_pct=take_profit_pct,
        trailing_stop_pct=trailing_stop_pct,
        trailing_activation_pct=trailing_activation_pct,
        fee_rate=fee_rate,
        slippage_rate=slippage_rate,
    )

    cash = float(initial_balance_brl)
    total_fees = 0.0
    position: PositionState | None = None
    pos_qty = 0.0
    pos_cost = 0.0
    pos_entry_fee = 0.0
    pos_opened_at: str | None = None

    trades: list[dict[str, Any]] = []
    equity_curve: list[dict[str, Any]] = []
    equity_values: list[float] = []

    start_idx = max(strategy.min_candles, 55)
    first_price = float(enriched.iloc[start_idx]["close"])
    last_price = float(enriched.iloc[-1]["close"])

    for i in range(start_idx, len(enriched)):
        window = enriched.iloc[: i + 1]
        row = enriched.iloc[i]
        ts_raw = row["timestamp"]
        ts = ts_raw.isoformat() if hasattr(ts_raw, "isoformat") else str(ts_raw)
        close_price = float(row["close"])
        high_price = float(row["high"])
        low_price = float(row["low"])
        atr_raw = row.get("atr_14")
        atr_pct = (
            (float(atr_raw) / close_price) * 100.0
            if atr_raw is not None and not math.isnan(float(atr_raw)) and close_price > 0
            else None
        )
        eff_sl, eff_trailing = resolve_effective_risk_pcts(
            stop_loss_pct=stop_loss_pct,
            trailing_stop_pct=trailing_stop_pct,
            atr_pct=atr_pct,
            use_atr_stops=use_atr_stops,
            atr_sl_mult=atr_sl_mult,
            atr_trailing_mult=atr_trailing_mult,
        )
        step_risk = (
            RiskConfig(
                stop_loss_pct=eff_sl,
                take_profit_pct=take_profit_pct,
                trailing_stop_pct=eff_trailing,
                trailing_activation_pct=trailing_activation_pct,
                fee_rate=fee_rate,
                slippage_rate=slippage_rate,
            )
            if use_atr_stops
            else risk
        )

        # 1. Se há posição aberta, verifica SL / Trailing / TP primeiro
        if position is not None:
            decision = evaluate_exit_rules(
                pos=position,
                current_price=close_price,
                risk=step_risk,
                candle_high=high_price,
                candle_low=low_price,
            )
            position.highest_price = decision.updated_highest_price
            position.trailing_active = decision.updated_trailing_active
            position.trailing_stop_price = decision.updated_trailing_stop_price

            exit_reason: str | None = None
            raw_exit_price = close_price

            if decision.should_exit and decision.exit_price is not None:
                exit_reason = decision.reason or "RISK_EXIT"
                raw_exit_price = decision.exit_price
            else:
                signal = strategy.evaluate(window, has_open_position=True)
                if signal.action == SignalAction.SELL:
                    exit_reason = f"SIGNAL_SELL: {signal.reason}"
                    raw_exit_price = close_price

            if exit_reason is not None:
                exec_price = raw_exit_price * (1.0 - slippage_rate)
                gross = pos_qty * exec_price
                exit_fee = gross * fee_rate
                net = gross - exit_fee
                pnl = net - (pos_cost + pos_entry_fee)
                pnl_pct = (pnl / (pos_cost + pos_entry_fee)) * 100.0

                cash += net
                total_fees += exit_fee

                trades.append(
                    {
                        "opened_at": pos_opened_at,
                        "closed_at": ts,
                        "entry_price": round(position.entry_price, 4),
                        "exit_price": round(exec_price, 4),
                        "quantity": round(pos_qty, 6),
                        "pnl_brl": round(pnl, 2),
                        "pnl_pct": round(pnl_pct, 2),
                        "fees_brl": round(pos_entry_fee + exit_fee, 2),
                        "reason": exit_reason,
                    }
                )
                position = None
                pos_qty = 0.0
                pos_cost = 0.0
                pos_entry_fee = 0.0
                pos_opened_at = None

        # 2. Se não há posição aberta, avalia sinal de entrada
        if position is None:
            signal = strategy.evaluate(window, has_open_position=False)
            if signal.action == SignalAction.BUY and cash >= 10.0:
                spend = min(trade_amount_brl, cash)
                exec_price = close_price * (1.0 + slippage_rate)
                cost = spend / (1.0 + fee_rate)
                entry_fee = spend - cost
                qty = cost / exec_price

                cash -= spend
                total_fees += entry_fee
                pos_qty = qty
                pos_cost = cost
                pos_entry_fee = entry_fee
                pos_opened_at = ts

                tp_price = (
                    exec_price * (1.0 + take_profit_pct / 100.0)
                    if take_profit_pct is not None and take_profit_pct > 0
                    else None
                )
                position = PositionState(
                    entry_price=exec_price,
                    highest_price=exec_price,
                    stop_loss_price=exec_price * (1.0 - eff_sl / 100.0),
                    take_profit_price=tp_price,
                )

        # 3. Marca patrimônio na curva de capital
        equity = cash + (pos_qty * close_price if position is not None else 0.0)
        equity_values.append(equity)
        equity_curve.append({"timestamp": ts, "equity_brl": round(equity, 2)})

    # Liquida posição aberta no último candle apenas para cálculo de patrimônio final
    final_equity = cash + (pos_qty * last_price * (1.0 - fee_rate) if position is not None else 0.0)
    total_return_pct = ((final_equity - initial_balance_brl) / initial_balance_brl) * 100.0
    buy_and_hold_pct = (
        ((last_price - first_price) / first_price) * 100.0 if first_price > 0 else 0.0
    )

    # Métricas profissionais
    winning = [t for t in trades if t["pnl_brl"] > 0]
    losing = [t for t in trades if t["pnl_brl"] <= 0]
    win_rate = (len(winning) / len(trades)) * 100.0 if trades else 0.0

    gross_profit = sum(t["pnl_brl"] for t in winning)
    gross_loss = abs(sum(t["pnl_brl"] for t in losing))
    if gross_loss > 0:
        profit_factor = round(gross_profit / gross_loss, 2)
    elif gross_profit > 0:
        profit_factor = 99.99
    else:
        profit_factor = 0.0

    # Maximum Drawdown
    eq_arr = np.array(equity_values, dtype=float)
    if len(eq_arr) > 0:
        running_max = np.maximum.accumulate(eq_arr)
        drawdowns = (eq_arr - running_max) / np.where(running_max == 0, 1, running_max)
        max_drawdown_pct = abs(float(drawdowns.min()) * 100.0)
    else:
        max_drawdown_pct = 0.0

    # Sharpe Ratio por período (simplificado sem taxa livre de risco)
    if len(eq_arr) > 2:
        returns = np.diff(eq_arr) / eq_arr[:-1]
        std = float(np.std(returns))
        sharpe = (float(np.mean(returns)) / std) * math.sqrt(len(returns)) if std > 1e-12 else 0.0
    else:
        sharpe = 0.0

    # Amostra a curva de capital para não sobrecarregar o payload JSON
    step = max(1, len(equity_curve) // 250)
    sampled_curve = equity_curve[::step]
    if equity_curve and sampled_curve[-1] != equity_curve[-1]:
        sampled_curve.append(equity_curve[-1])

    return {
        "strategy": strategy.name,
        "strategy_title": strategy.title,
        "candles_analyzed": len(enriched),
        "period_start": enriched.iloc[start_idx]["timestamp"].isoformat(),
        "period_end": enriched.iloc[-1]["timestamp"].isoformat(),
        "initial_balance_brl": round(initial_balance_brl, 2),
        "final_equity_brl": round(final_equity, 2),
        "net_profit_brl": round(final_equity - initial_balance_brl, 2),
        "total_return_pct": round(total_return_pct, 2),
        "buy_and_hold_return_pct": round(buy_and_hold_pct, 2),
        "total_trades": len(trades),
        "winning_trades": len(winning),
        "losing_trades": len(losing),
        "win_rate_pct": round(win_rate, 2),
        "profit_factor": profit_factor,
        "max_drawdown_pct": round(max_drawdown_pct, 2),
        "sharpe_ratio": round(sharpe, 2),
        "total_fees_brl": round(total_fees, 2),
        "has_open_position_at_end": position is not None,
        "equity_curve": sampled_curve,
        "trades": trades,
    }
