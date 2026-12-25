import asyncio
import contextlib
from datetime import UTC, datetime
from typing import Any

from app.core.logging import get_logger
from app.db.session import AsyncSessionLocal
from app.services.exchange import BinanceMarketService
from app.services.indicators import compute_indicators, extract_latest_snapshot
from app.services.notifier import notify_cripta
from app.services.paper_trader import (
    PaperTraderService,
    PositionState,
    RiskConfig,
    evaluate_exit_rules,
    resolve_effective_risk_pcts,
)
from app.services.regime import detect_market_regime
from app.strategies.base import SignalAction
from app.strategies.registry import get_strategy

logger = get_logger(__name__)


class BotRunner:
    """Worker assíncrono em background que analisa o mercado e executa paper trading."""

    def __init__(self, market: BinanceMarketService) -> None:
        self.market = market
        self._task: asyncio.Task[None] | None = None
        self._cycle_lock = asyncio.Lock()
        self.last_run_at: datetime | None = None
        self.last_signal: dict[str, Any] | None = None
        self.last_indicators: dict[str, Any] = {}
        self.last_regime: dict[str, Any] | None = None
        self.last_price: float | None = None
        self.last_error: str | None = None

    @property
    def is_loop_active(self) -> bool:
        return self._task is not None and not self._task.done()

    async def start(self) -> None:
        async with AsyncSessionLocal() as session:
            cfg = await PaperTraderService.get_or_create_config(session)
            cfg.is_running = True
            await PaperTraderService.record_event(
                session,
                event_type="BOT_STARTED",
                symbol=cfg.symbol,
                message=(
                    f"Bot iniciado em {cfg.symbol} ({cfg.timeframe}) "
                    f"usando estratégia {cfg.strategy}."
                ),
                commit=False,
            )
            await session.commit()

        if not self.is_loop_active:
            self._task = asyncio.create_task(self._loop(), name="cryptobot_runner")
            logger.info("bot_runner_started")

    async def stop(self) -> None:
        async with AsyncSessionLocal() as session:
            cfg = await PaperTraderService.get_or_create_config(session)
            cfg.is_running = False
            await PaperTraderService.record_event(
                session,
                event_type="BOT_STOPPED",
                symbol=cfg.symbol,
                message="Bot pausado pelo usuário.",
                commit=False,
            )
            await session.commit()

        if self.is_loop_active and self._task is not None:
            self._task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._task
            self._task = None
            logger.info("bot_runner_stopped")

    async def resume_if_configured(self) -> None:
        """Retoma o loop automaticamente se o bot estava ativo antes de reiniciar."""
        async with AsyncSessionLocal() as session:
            cfg = await PaperTraderService.get_or_create_config(session)
            should_run = cfg.is_running

        if should_run and not self.is_loop_active:
            self._task = asyncio.create_task(self._loop(), name="cryptobot_runner")
            logger.info("bot_runner_resumed_from_db")

    async def _loop(self) -> None:
        while True:
            poll_seconds = 15
            try:
                result = await self.run_single_cycle()
                poll_seconds = int(result.get("poll_interval_seconds", 15))
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                self.last_error = str(exc)
                logger.exception("bot_cycle_failed", error=str(exc))
                try:
                    async with AsyncSessionLocal() as session:
                        await PaperTraderService.record_event(
                            session,
                            event_type="BOT_ERROR",
                            level="ERROR",
                            message=f"Erro no ciclo do bot: {exc}",
                        )
                except Exception:
                    pass

            await asyncio.sleep(max(5, poll_seconds))

    async def run_single_cycle(self) -> dict[str, Any]:
        """Executa uma análise completa: busca candles, salva no banco e avalia risco/sinal."""
        async with self._cycle_lock, AsyncSessionLocal() as session:
            cfg = await PaperTraderService.get_or_create_config(session)
            symbol = cfg.symbol
            timeframe = cfg.timeframe

            df = await self.market.fetch_ohlcv_df(symbol, timeframe, limit=250)
            if df.empty:
                raise RuntimeError(
                    f"Nenhum candle retornado pela Binance para {symbol} ({timeframe})."
                )

            await self.market.persist_candles(session, symbol, timeframe, df)
            enriched = compute_indicators(df)
            snapshot = extract_latest_snapshot(enriched)
            live_price = float(enriched.iloc[-1]["close"])

            self.last_price = live_price
            self.last_indicators = snapshot
            self.last_run_at = datetime.now(UTC)
            self.last_error = None

            # Evita look-ahead bias usando candles fechados para o sinal da estratégia
            closed_df = enriched.iloc[:-1] if len(enriched) > 60 else enriched
            closed_df.attrs["symbol"] = symbol
            closed_df.attrs["timeframe"] = timeframe
            self.last_regime = detect_market_regime(closed_df)
            strategy = get_strategy(cfg.strategy)
            open_pos = await PaperTraderService.get_open_position(session, symbol)

            action_taken = "NONE"

            if open_pos is not None:
                atr_val = snapshot.get("atr_pct")
                eff_sl, eff_trailing = resolve_effective_risk_pcts(
                    stop_loss_pct=cfg.stop_loss_pct,
                    trailing_stop_pct=cfg.trailing_stop_pct,
                    atr_pct=float(atr_val) if atr_val is not None else None,
                    use_atr_stops=bool(getattr(cfg, "use_atr_stops", False)),
                    atr_sl_mult=float(getattr(cfg, "atr_sl_mult", 2.0)),
                    atr_trailing_mult=float(getattr(cfg, "atr_trailing_mult", 1.5)),
                )
                risk = RiskConfig(
                    stop_loss_pct=eff_sl,
                    take_profit_pct=cfg.take_profit_pct,
                    trailing_stop_pct=eff_trailing,
                    trailing_activation_pct=cfg.trailing_activation_pct,
                    fee_rate=cfg.fee_rate,
                    slippage_rate=cfg.slippage_rate,
                )
                pos_state = PositionState(
                    entry_price=float(open_pos.entry_price),
                    highest_price=float(open_pos.highest_price),
                    stop_loss_price=float(open_pos.stop_loss_price),
                    take_profit_price=(
                        float(open_pos.take_profit_price)
                        if open_pos.take_profit_price is not None
                        else None
                    ),
                    trailing_active=bool(open_pos.trailing_active),
                    trailing_stop_price=(
                        float(open_pos.trailing_stop_price)
                        if open_pos.trailing_stop_price is not None
                        else None
                    ),
                )

                decision = evaluate_exit_rules(pos=pos_state, current_price=live_price, risk=risk)
                open_pos.highest_price = decision.updated_highest_price
                open_pos.trailing_active = decision.updated_trailing_active
                open_pos.trailing_stop_price = decision.updated_trailing_stop_price
                await session.commit()

                if decision.should_exit:
                    trade = await PaperTraderService.close_position(
                        session=session,
                        config=cfg,
                        position=open_pos,
                        market_price=live_price,
                        indicators=snapshot,
                        reason=decision.reason or "RISK_EXIT",
                    )
                    action_taken = f"SELL ({decision.reason})"
                    self.last_signal = {
                        "action": "SELL",
                        "reason": f"Regra de risco acionada: {decision.reason}",
                        "confidence": 1.0,
                    }
                    pnl = float(trade.realized_pnl_brl or 0.0)
                    quote = symbol.split("/")[-1] if "/" in symbol else "USDT"
                    sign = "+" if pnl >= 0 else ""
                    await notify_cripta(
                        title=f"CryptoBot • VENDA {symbol} ({decision.reason})",
                        message=(
                            f"Posição encerrada a {live_price:.4f} {quote} • "
                            f"P&L {sign}{pnl:.2f} {quote}."
                        ),
                    )
                else:
                    signal = strategy.evaluate(closed_df, has_open_position=True)
                    self.last_signal = {
                        "action": signal.action.value,
                        "reason": signal.reason,
                        "confidence": signal.confidence,
                    }
                    if signal.action == SignalAction.SELL:
                        trade = await PaperTraderService.close_position(
                            session=session,
                            config=cfg,
                            position=open_pos,
                            market_price=live_price,
                            indicators=snapshot,
                            reason=f"SIGNAL_SELL: {signal.reason[:48]}",
                        )
                        action_taken = "SELL (SIGNAL)"
                        pnl = float(trade.realized_pnl_brl or 0.0)
                        quote = symbol.split("/")[-1] if "/" in symbol else "USDT"
                        sign = "+" if pnl >= 0 else ""
                        await notify_cripta(
                            title=f"CryptoBot • VENDA {symbol} (Sinal)",
                            message=(
                                f"Saída a {live_price:.4f} {quote} • "
                                f"P&L {sign}{pnl:.2f} {quote} ({cfg.strategy})."
                            ),
                        )
            else:
                signal = strategy.evaluate(closed_df, has_open_position=False)
                self.last_signal = {
                    "action": signal.action.value,
                    "reason": signal.reason,
                    "confidence": signal.confidence,
                }
                if signal.action == SignalAction.BUY:
                    created = await PaperTraderService.open_position(
                        session=session,
                        config=cfg,
                        market_price=live_price,
                        indicators=snapshot,
                        reason=signal.reason[:60],
                    )
                    if created is not None:
                        action_taken = "BUY (SIGNAL)"
                        quote = symbol.split("/")[-1] if "/" in symbol else "USDT"
                        await notify_cripta(
                            title=f"CryptoBot • COMPRA {symbol}",
                            message=(
                                f"Entrada a {live_price:.4f} {quote} ({cfg.strategy}) • "
                                f"Stop Loss em {float(created.stop_loss_price):.4f} {quote}."
                            ),
                        )

            await PaperTraderService.record_equity_snapshot(
                session=session,
                config=cfg,
                price_map={symbol: live_price},
            )

            logger.info(
                "bot_cycle_completed",
                symbol=symbol,
                timeframe=timeframe,
                strategy=cfg.strategy,
                price=round(live_price, 4),
                rsi=snapshot.get("rsi_14"),
                signal=self.last_signal["action"] if self.last_signal else "HOLD",
                action_taken=action_taken,
            )

            return {
                "symbol": symbol,
                "timeframe": timeframe,
                "price": live_price,
                "signal": self.last_signal,
                "action_taken": action_taken,
                "indicators": snapshot,
                "poll_interval_seconds": cfg.poll_interval_seconds,
            }
