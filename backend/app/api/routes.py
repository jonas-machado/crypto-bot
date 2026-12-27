import asyncio
import math
from datetime import UTC, datetime, timedelta, timezone
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request
from sqlalchemy import asc, desc, select, text
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.db.models import BotConfig, BotEvent, EquitySnapshot, Position, Trade
from app.db.session import get_db
from app.schemas.trading import (
    BacktestRequest,
    BotConfigUpdate,
    OptimizeRequest,
    TrainMlRequest,
    WalletResetRequest,
)
from app.services.backtester import run_backtest
from app.services.bot_runner import BotRunner
from app.services.exchange import VALID_TIMEFRAMES, BinanceMarketService
from app.services.indicators import compute_indicators, extract_latest_snapshot
from app.services.ml_trainer import (
    HAS_LIGHTGBM,
    delete_trained_model,
    list_trained_models,
    train_ml_model,
    update_model_thresholds,
)
from app.services.notifier import notify_cripta
from app.services.optimizer import run_walk_forward_optimization
from app.services.paper_trader import PaperTraderService
from app.services.regime import detect_market_regime
from app.services.valuation import analyze_batch, analyze_company, compute_quantitative_ranking
from app.strategies.registry import get_strategy, list_strategies

router = APIRouter(prefix="/api/v1", tags=["trading"])


def _get_market(request: Request) -> BinanceMarketService:
    return request.app.state.market


def _get_runner(request: Request) -> BotRunner:
    return request.app.state.bot_runner


def _serialize_config(cfg: BotConfig) -> dict[str, Any]:
    return {
        "is_running": cfg.is_running,
        "symbol": cfg.symbol,
        "timeframe": cfg.timeframe,
        "strategy": cfg.strategy,
        "initial_balance_brl": round(float(cfg.initial_balance_brl), 2),
        "cash_balance_brl": round(float(cfg.cash_balance_brl), 2),
        "trade_amount_brl": round(float(cfg.trade_amount_brl), 2),
        "stop_loss_pct": cfg.stop_loss_pct,
        "take_profit_pct": cfg.take_profit_pct,
        "trailing_stop_pct": cfg.trailing_stop_pct,
        "trailing_activation_pct": cfg.trailing_activation_pct,
        "use_atr_stops": bool(getattr(cfg, "use_atr_stops", False)),
        "atr_sl_mult": float(getattr(cfg, "atr_sl_mult", 2.0)),
        "atr_trailing_mult": float(getattr(cfg, "atr_trailing_mult", 1.5)),
        "fee_rate": cfg.fee_rate,
        "slippage_rate": cfg.slippage_rate,
        "poll_interval_seconds": cfg.poll_interval_seconds,
        "updated_at": cfg.updated_at.isoformat() if cfg.updated_at else None,
    }


def _serialize_position(pos: Position, current_price: float | None = None) -> dict[str, Any]:
    entry = float(pos.entry_price)
    qty = float(pos.quantity)
    cost = float(pos.cost_brl)
    mark_price = current_price if current_price is not None else entry
    market_value = qty * mark_price
    total_cost = cost + float(pos.entry_fee_brl)
    unrealized_pnl = market_value - total_cost
    unrealized_pct = (unrealized_pnl / total_cost) * 100.0 if total_cost > 0 else 0.0

    return {
        "id": pos.id,
        "symbol": pos.symbol,
        "timeframe": pos.timeframe,
        "strategy": pos.strategy,
        "status": pos.status,
        "entry_price": round(entry, 4),
        "current_price": round(mark_price, 4),
        "quantity": round(qty, 6),
        "cost_brl": round(cost, 2),
        "market_value_brl": round(market_value, 2),
        "unrealized_pnl_brl": round(unrealized_pnl, 2),
        "unrealized_pnl_pct": round(unrealized_pct, 2),
        "highest_price": round(float(pos.highest_price), 4),
        "stop_loss_price": round(float(pos.stop_loss_price), 4),
        "take_profit_price": (
            round(float(pos.take_profit_price), 4) if pos.take_profit_price is not None else None
        ),
        "trailing_active": bool(pos.trailing_active),
        "trailing_stop_price": (
            round(float(pos.trailing_stop_price), 4)
            if pos.trailing_stop_price is not None
            else None
        ),
        "opened_at": pos.opened_at.isoformat() if pos.opened_at else None,
    }


@router.get("/health")
async def health_check(db: AsyncSession = Depends(get_db)) -> dict[str, Any]:
    await db.execute(text("SELECT 1"))
    return {"status": "ok", "database": "connected", "mode": "paper_trading"}


@router.get("/meta")
async def get_metadata() -> dict[str, Any]:
    settings = get_settings()
    return {
        "symbols": settings.symbol_list,
        "timeframes": ["1m", "5m", "15m", "30m", "1h", "4h", "1d"],
        "strategies": list_strategies(),
    }


@router.get("/status")
async def get_status(
    request: Request,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    runner = _get_runner(request)
    cfg = await PaperTraderService.get_or_create_config(db)
    open_positions = await PaperTraderService.list_open_positions(db)

    current_price = runner.last_price
    positions_payload = []
    positions_value = 0.0

    for pos in open_positions:
        is_current = pos.symbol == cfg.symbol and current_price is not None
        mark = current_price if is_current else float(pos.entry_price)
        positions_value += float(pos.quantity) * mark
        positions_payload.append(_serialize_position(pos, mark))

    cash = float(cfg.cash_balance_brl)
    initial = float(cfg.initial_balance_brl)
    total_equity = cash + positions_value
    total_pnl = total_equity - initial
    total_pnl_pct = (total_pnl / initial) * 100.0 if initial > 0 else 0.0

    # Retorno diário e mensal (horário de Brasília UTC-3)
    brt = timezone(timedelta(hours=-3))
    now_brt = datetime.now(brt)
    day_start_utc = now_brt.replace(hour=0, minute=0, second=0, microsecond=0).astimezone(UTC)
    month_start_utc = now_brt.replace(
        day=1, hour=0, minute=0, second=0, microsecond=0
    ).astimezone(UTC)

    async def _period_base_equity(start_utc: datetime) -> float:
        before = await db.execute(
            select(EquitySnapshot.total_equity_brl)
            .where(EquitySnapshot.recorded_at < start_utc)
            .order_by(desc(EquitySnapshot.recorded_at))
            .limit(1)
        )
        val = before.scalar_one_or_none()
        if val is not None and float(val) > 0:
            return float(val)

        first_in = await db.execute(
            select(EquitySnapshot.total_equity_brl)
            .where(EquitySnapshot.recorded_at >= start_utc)
            .order_by(asc(EquitySnapshot.recorded_at))
            .limit(1)
        )
        val2 = first_in.scalar_one_or_none()
        if val2 is not None and float(val2) > 0:
            return float(val2)
        return initial

    day_base = await _period_base_equity(day_start_utc)
    month_base = await _period_base_equity(month_start_utc)

    daily_pnl = total_equity - day_base
    daily_pnl_pct = (daily_pnl / day_base) * 100.0 if day_base > 0 else 0.0
    monthly_pnl = total_equity - month_base
    monthly_pnl_pct = (monthly_pnl / month_base) * 100.0 if month_base > 0 else 0.0

    return {
        "bot_running": runner.is_loop_active,
        "last_run_at": runner.last_run_at.isoformat() if runner.last_run_at else None,
        "last_error": runner.last_error,
        "last_price": round(current_price, 4) if current_price is not None else None,
        "last_signal": runner.last_signal,
        "indicators": runner.last_indicators,
        "regime": runner.last_regime,
        "config": _serialize_config(cfg),
        "portfolio": {
            "initial_balance_brl": round(initial, 2),
            "cash_balance_brl": round(cash, 2),
            "positions_value_brl": round(positions_value, 2),
            "total_equity_brl": round(total_equity, 2),
            "total_pnl_brl": round(total_pnl, 2),
            "total_pnl_pct": round(total_pnl_pct, 2),
            "daily_pnl_brl": round(daily_pnl, 2),
            "daily_pnl_pct": round(daily_pnl_pct, 2),
            "monthly_pnl_brl": round(monthly_pnl, 2),
            "monthly_pnl_pct": round(monthly_pnl_pct, 2),
            "open_positions": positions_payload,
        },
    }


@router.patch("/config")
async def update_config(
    payload: BotConfigUpdate,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    cfg = await PaperTraderService.get_or_create_config(db)
    updates = payload.model_dump(exclude_unset=True)

    if "timeframe" in updates and updates["timeframe"] not in VALID_TIMEFRAMES:
        raise HTTPException(status_code=400, detail=f"Timeframe inválido: {updates['timeframe']}")
    if "strategy" in updates and updates["strategy"] is not None:
        try:
            get_strategy(updates["strategy"])
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    ml_buy_th = updates.pop("ml_buy_threshold", None)
    ml_sell_th = updates.pop("ml_sell_threshold", None)

    for field_name, value in updates.items():
        if field_name in {"take_profit_pct", "trailing_stop_pct"} and value == 0:
            setattr(cfg, field_name, None)
        else:
            setattr(cfg, field_name, value)

    if ml_buy_th is not None and ml_sell_th is not None:
        await asyncio.to_thread(
            update_model_thresholds,
            cfg.symbol,
            cfg.timeframe,
            float(ml_buy_th),
            float(ml_sell_th),
        )

    await PaperTraderService.record_event(
        db,
        event_type="CONFIG_UPDATED",
        symbol=cfg.symbol,
        message=(
            f"Configuração atualizada: {cfg.symbol} ({cfg.timeframe}), "
            f"estratégia {cfg.strategy}."
        ),
        payload=updates,
        commit=False,
    )
    await db.commit()
    await db.refresh(cfg)
    return {"config": _serialize_config(cfg)}


@router.post("/bot/start")
async def start_bot(request: Request) -> dict[str, Any]:
    runner = _get_runner(request)
    await runner.start()
    return {"status": "running"}


@router.post("/bot/stop")
async def stop_bot(request: Request) -> dict[str, Any]:
    runner = _get_runner(request)
    await runner.stop()
    return {"status": "stopped"}


@router.post("/bot/cycle")
async def force_cycle(request: Request) -> dict[str, Any]:
    runner = _get_runner(request)
    try:
        return await runner.run_single_cycle()
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Erro ao consultar Binance: {exc}") from exc


@router.post("/paper/manual-buy")
async def manual_buy(request: Request, db: AsyncSession = Depends(get_db)) -> dict[str, Any]:
    """Permite simular uma compra manual no preço atual para testar SL/TP/Trailing."""
    market = _get_market(request)
    cfg = await PaperTraderService.get_or_create_config(db)
    existing = await PaperTraderService.get_open_position(db, cfg.symbol)
    if existing is not None:
        raise HTTPException(
            status_code=400, detail=f"Já existe uma posição aberta em {cfg.symbol}."
        )

    df = await market.fetch_ohlcv_df(cfg.symbol, cfg.timeframe, limit=120)
    enriched = compute_indicators(df)
    snapshot = extract_latest_snapshot(enriched)
    price = float(enriched.iloc[-1]["close"])

    pos = await PaperTraderService.open_position(
        session=db,
        config=cfg,
        market_price=price,
        indicators=snapshot,
        reason="MANUAL_BUY",
    )
    if pos is None:
        raise HTTPException(status_code=400, detail="Saldo insuficiente para abrir posição.")
    quote = cfg.symbol.split("/")[-1] if "/" in cfg.symbol else "USDT"
    await notify_cripta(
        title=f"CryptoBot • COMPRA MANUAL {cfg.symbol}",
        message=(
            f"Entrada simulada a {price:.4f} {quote} • "
            f"Stop Loss {float(pos.stop_loss_price):.4f} {quote}."
        ),
    )
    return {"position": _serialize_position(pos, price)}


@router.post("/paper/manual-sell")
async def manual_sell(request: Request, db: AsyncSession = Depends(get_db)) -> dict[str, Any]:
    """Fecha manualmente a posição aberta no par atual."""
    market = _get_market(request)
    cfg = await PaperTraderService.get_or_create_config(db)
    pos = await PaperTraderService.get_open_position(db, cfg.symbol)
    if pos is None:
        raise HTTPException(status_code=400, detail=f"Nenhuma posição aberta em {cfg.symbol}.")

    df = await market.fetch_ohlcv_df(cfg.symbol, cfg.timeframe, limit=120)
    enriched = compute_indicators(df)
    snapshot = extract_latest_snapshot(enriched)
    price = float(enriched.iloc[-1]["close"])

    trade = await PaperTraderService.close_position(
        session=db,
        config=cfg,
        position=pos,
        market_price=price,
        indicators=snapshot,
        reason="MANUAL_SELL",
    )
    pnl_val = float(trade.realized_pnl_brl or 0.0)
    quote = cfg.symbol.split("/")[-1] if "/" in cfg.symbol else "USDT"
    sign = "+" if pnl_val >= 0 else ""
    await notify_cripta(
        title=f"CryptoBot • VENDA MANUAL {cfg.symbol}",
        message=(
            f"Saída simulada a {float(trade.price):.4f} {quote} • "
            f"P&L {sign}{pnl_val:.2f} {quote}."
        ),
    )
    return {
        "trade_id": trade.id,
        "exit_price": round(float(trade.price), 4),
        "realized_pnl_brl": round(pnl_val, 2),
    }


@router.post("/paper/reset")
async def reset_wallet(
    payload: WalletResetRequest,
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    cfg = await PaperTraderService.reset_wallet(db, payload.initial_balance_brl)
    return {"config": _serialize_config(cfg)}


@router.get("/candles")
async def get_candles(
    request: Request,
    symbol: str | None = Query(default=None),
    timeframe: str | None = Query(default=None),
    limit: int = Query(default=200, ge=60, le=500),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    market = _get_market(request)
    runner = _get_runner(request)
    cfg = await PaperTraderService.get_or_create_config(db)

    sym = (symbol or cfg.symbol).upper()
    tf = timeframe or cfg.timeframe

    try:
        df = await market.fetch_ohlcv_df(sym, tf, limit=limit)
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Falha ao buscar candles da Binance: {exc}"
        ) from exc

    enriched = compute_indicators(df)
    snapshot = extract_latest_snapshot(enriched)

    if sym == cfg.symbol and not enriched.empty:
        runner.last_price = float(enriched.iloc[-1]["close"])
        runner.last_indicators = snapshot
        runner.last_regime = detect_market_regime(enriched)

    candles_out = []
    ema9_out = []
    ema21_out = []
    ema50_out = []

    for _, row in enriched.iterrows():
        ts_sec = int(row["timestamp"].timestamp())
        candles_out.append(
            {
                "time": ts_sec,
                "open": round(float(row["open"]), 4),
                "high": round(float(row["high"]), 4),
                "low": round(float(row["low"]), 4),
                "close": round(float(row["close"]), 4),
                "volume": round(float(row["volume"]), 4),
            }
        )
        if not math.isnan(row["ema_9"]):
            ema9_out.append({"time": ts_sec, "value": round(float(row["ema_9"]), 4)})
        if not math.isnan(row["ema_21"]):
            ema21_out.append({"time": ts_sec, "value": round(float(row["ema_21"]), 4)})
        if not math.isnan(row["ema_50"]):
            ema50_out.append({"time": ts_sec, "value": round(float(row["ema_50"]), 4)})

    trades_res = await db.execute(
        select(Trade).where(Trade.symbol == sym).order_by(desc(Trade.executed_at)).limit(50)
    )
    markers = [
        {
            "time": int(t.executed_at.timestamp()),
            "side": t.side,
            "price": round(float(t.price), 4),
            "reason": t.reason,
        }
        for t in reversed(list(trades_res.scalars().all()))
    ]

    return {
        "symbol": sym,
        "timeframe": tf,
        "candles": candles_out,
        "overlays": {
            "ema_9": ema9_out,
            "ema_21": ema21_out,
            "ema_50": ema50_out,
        },
        "markers": markers,
        "indicators": snapshot,
    }


@router.get("/trades")
async def list_trades(
    limit: int = Query(default=50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    res = await db.execute(select(Trade).order_by(desc(Trade.executed_at)).limit(limit))
    rows = res.scalars().all()
    return {
        "trades": [
            {
                "id": t.id,
                "position_id": t.position_id,
                "symbol": t.symbol,
                "strategy": t.strategy,
                "side": t.side,
                "price": round(float(t.price), 4),
                "quantity": round(float(t.quantity), 6),
                "total_brl": round(float(t.total_brl), 2),
                "fee_brl": round(float(t.fee_brl), 2),
                "realized_pnl_brl": (
                    round(float(t.realized_pnl_brl), 2) if t.realized_pnl_brl is not None else None
                ),
                "reason": t.reason,
                "executed_at": t.executed_at.isoformat(),
            }
            for t in rows
        ]
    }


@router.get("/events")
async def list_events(
    limit: int = Query(default=50, ge=1, le=200),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    res = await db.execute(select(BotEvent).order_by(desc(BotEvent.created_at)).limit(limit))
    rows = res.scalars().all()
    return {
        "events": [
            {
                "id": e.id,
                "level": e.level,
                "event_type": e.event_type,
                "symbol": e.symbol,
                "message": e.message,
                "payload": e.payload,
                "created_at": e.created_at.isoformat(),
            }
            for e in rows
        ]
    }


@router.get("/equity")
async def list_equity(
    limit: int = Query(default=200, ge=1, le=1000),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    res = await db.execute(
        select(EquitySnapshot).order_by(desc(EquitySnapshot.recorded_at)).limit(limit)
    )
    rows = list(reversed(list(res.scalars().all())))
    return {
        "equity_curve": [
            {
                "recorded_at": r.recorded_at.isoformat(),
                "cash_brl": round(float(r.cash_brl), 2),
                "positions_value_brl": round(float(r.positions_value_brl), 2),
                "total_equity_brl": round(float(r.total_equity_brl), 2),
            }
            for r in rows
        ]
    }


@router.post("/backtest")
async def execute_backtest(
    payload: BacktestRequest,
    request: Request,
) -> dict[str, Any]:
    market = _get_market(request)
    try:
        df = await market.fetch_historical_ohlcv_df(
            symbol=payload.symbol.upper(),
            timeframe=payload.timeframe,
            total_candles=payload.candles,
        )
        df.attrs["symbol"] = payload.symbol.upper()
        df.attrs["timeframe"] = payload.timeframe
        result = await asyncio.to_thread(
            run_backtest,
            df=df,
            strategy_name=payload.strategy,
            initial_balance_brl=payload.initial_balance_brl,
            trade_amount_brl=payload.trade_amount_brl,
            stop_loss_pct=payload.stop_loss_pct,
            take_profit_pct=payload.take_profit_pct if payload.take_profit_pct else None,
            trailing_stop_pct=payload.trailing_stop_pct if payload.trailing_stop_pct else None,
            trailing_activation_pct=payload.trailing_activation_pct,
            use_atr_stops=payload.use_atr_stops,
            atr_sl_mult=payload.atr_sl_mult,
            atr_trailing_mult=payload.atr_trailing_mult,
            fee_rate=payload.fee_rate,
            slippage_rate=payload.slippage_rate,
        )
        result["symbol"] = payload.symbol.upper()
        result["timeframe"] = payload.timeframe
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Erro ao executar backtest: {exc}") from exc


@router.get("/ai/models")
async def get_ai_models() -> dict[str, Any]:
    """Lista todos os modelos de Machine Learning salvos em disco."""
    models = await asyncio.to_thread(list_trained_models)
    return {
        "has_lightgbm": HAS_LIGHTGBM,
        "engine": "LightGBM" if HAS_LIGHTGBM else "HistGradientBoosting",
        "models": models,
    }


@router.delete("/ai/models/{model_file}")
async def remove_ai_model(model_file: str) -> dict[str, Any]:
    """Remove um modelo de IA salvo em disco."""
    try:
        deleted = await asyncio.to_thread(delete_trained_model, model_file)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    if not deleted:
        raise HTTPException(status_code=404, detail="Modelo não encontrado.")
    return {"deleted": True, "model_file": model_file}


@router.post("/ai/optimize")
async def execute_walk_forward_optimization(
    payload: OptimizeRequest,
    request: Request,
) -> dict[str, Any]:
    """Degrau 1: Otimização Quantitativa com Optuna + validação Walk-Forward (70/30)."""
    market = _get_market(request)
    symbol = payload.symbol.upper()
    if payload.timeframe not in VALID_TIMEFRAMES:
        raise HTTPException(status_code=400, detail=f"Timeframe inválido: {payload.timeframe}")

    try:
        df = await market.fetch_historical_ohlcv_df(
            symbol=symbol,
            timeframe=payload.timeframe,
            total_candles=payload.candles,
        )
        result = await asyncio.to_thread(
            run_walk_forward_optimization,
            df=df,
            strategy_name=payload.strategy,
            n_trials=payload.n_trials,
            initial_balance_brl=payload.initial_balance_brl,
            trade_amount_brl=payload.trade_amount_brl,
            fee_rate=payload.fee_rate,
            slippage_rate=payload.slippage_rate,
            symbol=symbol,
            timeframe=payload.timeframe,
        )
        result["symbol"] = symbol
        result["timeframe"] = payload.timeframe
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Erro ao executar otimização Optuna: {exc}"
        ) from exc


@router.post("/ai/train")
async def execute_ml_training(
    payload: TrainMlRequest,
    request: Request,
) -> dict[str, Any]:
    """Degrau 2: Treina classificador LightGBM com Triple-Barrier e embargo temporal."""
    market = _get_market(request)
    symbol = payload.symbol.upper()
    if payload.timeframe not in VALID_TIMEFRAMES:
        raise HTTPException(status_code=400, detail=f"Timeframe inválido: {payload.timeframe}")

    try:
        df = await market.fetch_historical_ohlcv_df(
            symbol=symbol,
            timeframe=payload.timeframe,
            total_candles=payload.candles,
        )
        result = await asyncio.to_thread(
            train_ml_model,
            df=df,
            symbol=symbol,
            timeframe=payload.timeframe,
            horizon=payload.horizon,
            take_profit_pct=payload.take_profit_pct,
            stop_loss_pct=payload.stop_loss_pct,
            buy_threshold=payload.buy_threshold,
            initial_balance_brl=payload.initial_balance_brl,
            trade_amount_brl=payload.trade_amount_brl,
            save_model=True,
        )
        return result
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Erro ao treinar modelo de IA: {exc}"
        ) from exc


@router.get("/valuation/ranking")
async def get_valuation_ranking(
    strategy: str = Query(
        default="mgd", pattern="^(mgd|magic_formula|graham_bazin|fii_ranking)$"
    ),
    include_financials: bool = Query(default=True),
    min_criteria: int = Query(default=4, ge=0, le=6),
) -> dict[str, Any]:
    """Ranking quantitativo gratuito da B3: Método MGD, Fórmula Mágica, Bazin/Graham e FIIs (P/VP + DY)."""
    try:
        return await compute_quantitative_ranking(
            strategy=strategy,
            include_financials=include_financials,
            min_criteria=min_criteria,
        )
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Falha ao calcular ranking de ações: {exc}"
        ) from exc


@router.post("/valuation/batch")
async def batch_company_valuation(payload: dict[str, Any]) -> dict[str, Any]:
    """Retorna fundamentos e modelos (Bazin, Graham, DCF, MGD) para uma lista de tickers."""
    raw_tickers = payload.get("tickers", [])
    if not isinstance(raw_tickers, list) or not raw_tickers:
        return {"items": []}
    tickers = [str(t) for t in raw_tickers[:50]]
    items = await analyze_batch(tickers)
    return {"items": items}


@router.get("/valuation/{ticker}")
async def get_company_valuation(
    ticker: str,
    desired_dy_pct: float = Query(default=6.0, gt=0.5, le=30.0),
    dcf_growth_pct: float = Query(default=6.0, ge=-10.0, le=30.0),
    dcf_discount_pct: float = Query(default=12.0, gt=2.0, le=35.0),
) -> dict[str, Any]:
    """Busca fundamentos gratuitos (B3 e EUA) via yfinance e calcula Bazin, Graham, DCF e Score."""
    try:
        return await analyze_company(
            ticker=ticker,
            desired_dy_pct=desired_dy_pct,
            dcf_growth_pct=dcf_growth_pct,
            dcf_discount_pct=dcf_discount_pct,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=502, detail=f"Falha ao consultar dados de valuation: {exc}"
        ) from exc


@router.get("/performance/annual")
async def get_annual_bot_performance(
    year: int = Query(default=2026, ge=2020, le=2040),
    db: AsyncSession = Depends(get_db),
) -> dict[str, Any]:
    """Retorna o rendimento mensal (valor e %) do CryptoBot ao longo do ano (Jan–Dez)."""
    cfg = await PaperTraderService.get_or_create_config(db)
    quote = cfg.symbol.split("/")[-1] if "/" in cfg.symbol else "USDT"
    initial = float(cfg.initial_balance_brl)

    brt = timezone(timedelta(hours=-3))
    year_start_utc = datetime(year, 1, 1, 0, 0, 0, tzinfo=brt).astimezone(UTC)
    year_end_utc = datetime(year + 1, 1, 1, 0, 0, 0, tzinfo=brt).astimezone(UTC)

    trades_res = await db.execute(
        select(Trade)
        .where(
            Trade.side == "SELL",
            Trade.executed_at >= year_start_utc,
            Trade.executed_at < year_end_utc,
        )
        .order_by(asc(Trade.executed_at))
    )
    sell_trades = list(trades_res.scalars().all())

    snaps_res = await db.execute(
        select(EquitySnapshot)
        .where(
            EquitySnapshot.recorded_at >= year_start_utc,
            EquitySnapshot.recorded_at < year_end_utc,
        )
        .order_by(asc(EquitySnapshot.recorded_at))
    )
    snaps = list(snaps_res.scalars().all())

    months_profit = [0.0] * 12
    months_pct = [0.0] * 12
    trades_count = [0] * 12

    for t in sell_trades:
        local_dt = t.executed_at.astimezone(brt)
        m_idx = local_dt.month - 1
        months_profit[m_idx] += float(t.realized_pnl_brl or 0.0)
        trades_count[m_idx] += 1

    # Calcula base inicial de cada mês via EquitySnapshot (ou saldo inicial)
    month_first_eq: dict[int, float] = {}
    month_last_eq: dict[int, float] = {}
    for s in snaps:
        local_dt = s.recorded_at.astimezone(brt)
        m_idx = local_dt.month - 1
        eq = float(s.total_equity_brl)
        if m_idx not in month_first_eq:
            month_first_eq[m_idx] = eq
        month_last_eq[m_idx] = eq

    running_base = initial
    active_months = 0
    for m_idx in range(12):
        base = month_first_eq.get(m_idx, running_base)
        if base <= 0:
            base = initial

        # Se houve snapshots mas zero sells fechados, ainda reflete variação líquida no mês
        if trades_count[m_idx] == 0 and m_idx in month_last_eq and m_idx in month_first_eq:
            delta = month_last_eq[m_idx] - month_first_eq[m_idx]
            if abs(delta) > 0.01:
                months_profit[m_idx] = delta

        if trades_count[m_idx] > 0 or abs(months_profit[m_idx]) > 0.001 or m_idx in month_last_eq:
            active_months += 1

        months_pct[m_idx] = round((months_profit[m_idx] / base) * 100.0, 2) if base > 0 else 0.0
        months_profit[m_idx] = round(months_profit[m_idx], 2)
        if m_idx in month_last_eq:
            running_base = month_last_eq[m_idx]
        else:
            running_base += months_profit[m_idx]

    total_profit = round(sum(months_profit), 2)
    total_return_pct = round((total_profit / initial) * 100.0, 2) if initial > 0 else 0.0
    denom = max(1, active_months)

    return {
        "year": year,
        "symbol": cfg.symbol,
        "quote_currency": quote,
        "active_months": active_months,
        "months_profit": months_profit,
        "months_pct": months_pct,
        "trades_per_month": trades_count,
        "total_profit": total_profit,
        "total_return_pct": total_return_pct,
        "avg_monthly_profit": round(total_profit / denom, 2),
        "avg_monthly_pct": round(sum(months_pct) / denom, 2),
    }
