from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any

from sqlalchemy import delete, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.config import get_settings
from app.core.logging import get_logger
from app.db.models import BotConfig, BotEvent, EquitySnapshot, Position, Trade

logger = get_logger(__name__)


@dataclass(slots=True)
class RiskConfig:
    stop_loss_pct: float
    take_profit_pct: float | None = None
    trailing_stop_pct: float | None = None
    trailing_activation_pct: float = 2.0
    fee_rate: float = 0.001
    slippage_rate: float = 0.0005


@dataclass(slots=True)
class PositionState:
    entry_price: float
    highest_price: float
    stop_loss_price: float
    take_profit_price: float | None
    trailing_active: bool = False
    trailing_stop_price: float | None = None


@dataclass(slots=True)
class ExitDecision:
    should_exit: bool
    reason: str | None = None
    exit_price: float | None = None
    updated_highest_price: float = 0.0
    updated_trailing_active: bool = False
    updated_trailing_stop_price: float | None = None


def resolve_effective_risk_pcts(
    stop_loss_pct: float,
    trailing_stop_pct: float | None,
    atr_pct: float | None,
    use_atr_stops: bool = False,
    atr_sl_mult: float = 2.0,
    atr_trailing_mult: float = 1.5,
) -> tuple[float, float | None]:
    """
    Calcula Stop Loss e Trailing Stop efetivos (%):
    - Se `use_atr_stops=True` e `atr_pct` válido, adapta à volatilidade atual da moeda
      com limites de segurança (SL: 0.8%–12%, Trailing: 0.6%–10%).
    - Caso contrário, mantém os percentuais fixos configurados.
    """
    if use_atr_stops and atr_pct is not None and atr_pct > 0:
        eff_sl = round(min(12.0, max(0.8, atr_pct * atr_sl_mult)), 2)
        eff_trailing = (
            round(min(10.0, max(0.6, atr_pct * atr_trailing_mult)), 2)
            if atr_trailing_mult > 0
            else None
        )
        return eff_sl, eff_trailing
    return stop_loss_pct, trailing_stop_pct


def evaluate_exit_rules(
    pos: PositionState,
    current_price: float,
    risk: RiskConfig,
    candle_high: float | None = None,
    candle_low: float | None = None,
) -> ExitDecision:
    """
    Avalia Stop Loss, Trailing Stop e Take Profit de forma determinística.
    Função pura compartilhada entre o Paper Trader ao vivo e o Backtester.
    """
    high = candle_high if candle_high is not None else current_price
    low = candle_low if candle_low is not None else current_price

    highest = pos.highest_price
    trailing_active = pos.trailing_active
    trailing_stop = pos.trailing_stop_price

    # 1. Proteção prioritária: Stop Loss fixo
    if low <= pos.stop_loss_price:
        sl_exit = (
            min(pos.stop_loss_price, current_price)
            if candle_low is None
            else pos.stop_loss_price
        )
        return ExitDecision(
            should_exit=True,
            reason="STOP_LOSS",
            exit_price=sl_exit,
            updated_highest_price=highest,
            updated_trailing_active=trailing_active,
            updated_trailing_stop_price=trailing_stop,
        )

    # 2. Se Trailing Stop já estava ativo, verifica se o preço recuou até ele
    if trailing_active and trailing_stop is not None and low <= trailing_stop:
        return ExitDecision(
            should_exit=True,
            reason="TRAILING_STOP",
            exit_price=min(trailing_stop, current_price) if candle_low is None else trailing_stop,
            updated_highest_price=highest,
            updated_trailing_active=trailing_active,
            updated_trailing_stop_price=trailing_stop,
        )

    # 3. Atualiza topo alcançado e ativa/sobe o Trailing Stop
    if high > highest:
        highest = high

    if risk.trailing_stop_pct is not None and risk.trailing_stop_pct > 0:
        gain_pct = ((highest - pos.entry_price) / pos.entry_price) * 100.0
        if gain_pct >= risk.trailing_activation_pct:
            trailing_active = True
            candidate_stop = highest * (1.0 - risk.trailing_stop_pct / 100.0)
            if trailing_stop is None or candidate_stop > trailing_stop:
                trailing_stop = candidate_stop

        # Verifica se o preço atual já recuou abaixo do trailing recém-atualizado
        if trailing_active and trailing_stop is not None and current_price <= trailing_stop:
            return ExitDecision(
                should_exit=True,
                reason="TRAILING_STOP",
                exit_price=current_price,
                updated_highest_price=highest,
                updated_trailing_active=trailing_active,
                updated_trailing_stop_price=trailing_stop,
            )

    # 4. Take Profit fixo
    if pos.take_profit_price is not None and high >= pos.take_profit_price:
        return ExitDecision(
            should_exit=True,
            reason="TAKE_PROFIT",
            exit_price=pos.take_profit_price if candle_high is not None else current_price,
            updated_highest_price=highest,
            updated_trailing_active=trailing_active,
            updated_trailing_stop_price=trailing_stop,
        )

    return ExitDecision(
        should_exit=False,
        updated_highest_price=highest,
        updated_trailing_active=trailing_active,
        updated_trailing_stop_price=trailing_stop,
    )


class PaperTraderService:
    """Serviço de paper trading persistido em PostgreSQL com taxas e auditoria."""

    @staticmethod
    async def get_or_create_config(session: AsyncSession) -> BotConfig:
        result = await session.execute(select(BotConfig).where(BotConfig.id == 1))
        cfg = result.scalar_one_or_none()
        if cfg is not None:
            return cfg

        settings = get_settings()
        cfg = BotConfig(
            id=1,
            is_running=False,
            symbol=settings.default_symbol,
            timeframe=settings.default_timeframe,
            strategy=settings.default_strategy,
            initial_balance_brl=settings.initial_balance_brl,
            cash_balance_brl=settings.initial_balance_brl,
            trade_amount_brl=settings.trade_amount_brl,
            stop_loss_pct=settings.stop_loss_pct,
            take_profit_pct=settings.take_profit_pct,
            trailing_stop_pct=settings.trailing_stop_pct,
            trailing_activation_pct=settings.trailing_activation_pct,
            fee_rate=settings.fee_rate,
            slippage_rate=settings.slippage_rate,
            poll_interval_seconds=settings.poll_interval_seconds,
        )
        session.add(cfg)
        await session.commit()
        await session.refresh(cfg)
        return cfg

    @staticmethod
    async def get_open_position(
        session: AsyncSession, symbol: str | None = None
    ) -> Position | None:
        stmt = select(Position).where(Position.status == "OPEN")
        if symbol:
            stmt = stmt.where(Position.symbol == symbol)
        stmt = stmt.order_by(Position.opened_at.desc()).limit(1)
        result = await session.execute(stmt)
        return result.scalar_one_or_none()

    @staticmethod
    async def list_open_positions(session: AsyncSession) -> list[Position]:
        result = await session.execute(
            select(Position).where(Position.status == "OPEN").order_by(Position.opened_at.desc())
        )
        return list(result.scalars().all())

    @staticmethod
    async def record_event(
        session: AsyncSession,
        event_type: str,
        message: str,
        level: str = "INFO",
        symbol: str | None = None,
        payload: dict[str, Any] | None = None,
        commit: bool = True,
    ) -> BotEvent:
        event = BotEvent(
            level=level,
            event_type=event_type,
            symbol=symbol,
            message=message,
            payload=payload,
        )
        session.add(event)
        if commit:
            await session.commit()
        return event

    @staticmethod
    async def open_position(
        session: AsyncSession,
        config: BotConfig,
        market_price: float,
        indicators: dict[str, Any],
        reason: str,
    ) -> Position | None:
        """Abre uma posição simulada descontando slippage e taxa da Binance."""
        exec_price = market_price * (1.0 + config.slippage_rate)
        available_cash = float(config.cash_balance_brl)
        target_spend = min(float(config.trade_amount_brl), available_cash)

        if target_spend < 10.0:
            await PaperTraderService.record_event(
                session,
                event_type="INSUFFICIENT_BALANCE",
                level="WARNING",
                symbol=config.symbol,
                message=(
                    f"Saldo insuficiente (R$ {available_cash:.2f}) "
                    f"para abrir posição em {config.symbol}."
                ),
            )
            return None

        # Separa valor do ativo + taxa para nunca gastar mais que o saldo em caixa
        cost_brl = target_spend / (1.0 + config.fee_rate)
        fee_brl = target_spend - cost_brl
        quantity = cost_brl / exec_price

        atr_pct_val = indicators.get("atr_pct") if isinstance(indicators, dict) else None
        eff_sl_pct, _ = resolve_effective_risk_pcts(
            stop_loss_pct=config.stop_loss_pct,
            trailing_stop_pct=config.trailing_stop_pct,
            atr_pct=float(atr_pct_val) if atr_pct_val is not None else None,
            use_atr_stops=bool(getattr(config, "use_atr_stops", False)),
            atr_sl_mult=float(getattr(config, "atr_sl_mult", 2.0)),
            atr_trailing_mult=float(getattr(config, "atr_trailing_mult", 1.5)),
        )

        stop_loss_price = exec_price * (1.0 - eff_sl_pct / 100.0)
        take_profit_price = (
            exec_price * (1.0 + config.take_profit_pct / 100.0)
            if config.take_profit_pct is not None and config.take_profit_pct > 0
            else None
        )

        position = Position(
            symbol=config.symbol,
            timeframe=config.timeframe,
            strategy=config.strategy,
            status="OPEN",
            entry_price=exec_price,
            quantity=quantity,
            cost_brl=cost_brl,
            entry_fee_brl=fee_brl,
            highest_price=exec_price,
            stop_loss_price=stop_loss_price,
            take_profit_price=take_profit_price,
            trailing_active=False,
            trailing_stop_price=None,
            entry_indicators=indicators,
        )
        session.add(position)
        await session.flush()

        config.cash_balance_brl = available_cash - target_spend

        safe_reason = reason[:250]
        trade = Trade(
            position_id=position.id,
            symbol=config.symbol,
            strategy=config.strategy,
            side="BUY",
            price=exec_price,
            quantity=quantity,
            total_brl=cost_brl,
            fee_brl=fee_brl,
            realized_pnl_brl=None,
            reason=safe_reason,
            indicators_snapshot=indicators,
        )
        session.add(trade)

        unit = "US$" if config.symbol.upper().endswith("/USDT") else "R$"
        await PaperTraderService.record_event(
            session,
            event_type="ORDER_BUY",
            symbol=config.symbol,
            message=(
                f"COMPRA {config.symbol}: {quantity:.6f} @ {unit} {exec_price:.2f} "
                f"(Total: {unit} {cost_brl:.2f}, Taxa: {unit} {fee_brl:.2f}) | {reason}"
            ),
            payload={
                "position_id": position.id,
                "price": round(exec_price, 4),
                "quantity": round(quantity, 6),
                "stop_loss": round(stop_loss_price, 4),
                "take_profit": round(take_profit_price, 4) if take_profit_price else None,
            },
            commit=False,
        )

        await session.commit()
        await session.refresh(position)
        logger.info(
            "paper_buy_executed",
            symbol=config.symbol,
            price=round(exec_price, 4),
            quantity=round(quantity, 6),
            cost_brl=round(cost_brl, 2),
            fee_brl=round(fee_brl, 2),
            stop_loss=round(stop_loss_price, 4),
            take_profit=round(take_profit_price, 4) if take_profit_price else None,
        )
        return position

    @staticmethod
    async def close_position(
        session: AsyncSession,
        config: BotConfig,
        position: Position,
        market_price: float,
        indicators: dict[str, Any],
        reason: str,
    ) -> Trade:
        """Fecha uma posição aberta calculando taxa de venda e lucro/prejuízo líquido."""
        exec_price = market_price * (1.0 - config.slippage_rate)
        gross_brl = float(position.quantity) * exec_price
        fee_brl = gross_brl * config.fee_rate
        net_brl = gross_brl - fee_brl
        total_entry_outflow = float(position.cost_brl) + float(position.entry_fee_brl)
        realized_pnl = net_brl - total_entry_outflow

        config.cash_balance_brl = float(config.cash_balance_brl) + net_brl

        safe_reason = reason[:250]
        position.status = "CLOSED"
        position.exit_price = exec_price
        position.exit_reason = safe_reason
        position.realized_pnl_brl = realized_pnl
        position.closed_at = datetime.now(UTC)

        trade = Trade(
            position_id=position.id,
            symbol=position.symbol,
            strategy=position.strategy,
            side="SELL",
            price=exec_price,
            quantity=float(position.quantity),
            total_brl=gross_brl,
            fee_brl=fee_brl,
            realized_pnl_brl=realized_pnl,
            reason=safe_reason,
            indicators_snapshot=indicators,
        )
        session.add(trade)

        pnl_sign = "+" if realized_pnl >= 0 else ""
        unit = "US$" if position.symbol.upper().endswith("/USDT") else "R$"
        await PaperTraderService.record_event(
            session,
            event_type="ORDER_SELL",
            symbol=position.symbol,
            level="INFO" if realized_pnl >= 0 else "WARNING",
            message=(
                f"VENDA {position.symbol} ({reason}): "
                f"{float(position.quantity):.6f} @ {unit} {exec_price:.2f} "
                f"| P&L líquido: {pnl_sign}{unit} {realized_pnl:.2f}"
            ),
            payload={
                "position_id": position.id,
                "exit_price": round(exec_price, 4),
                "realized_pnl_brl": round(realized_pnl, 2),
                "fee_brl": round(fee_brl, 2),
                "reason": reason,
            },
            commit=False,
        )

        await session.commit()
        await session.refresh(trade)
        logger.info(
            "paper_sell_executed",
            symbol=position.symbol,
            reason=reason,
            price=round(exec_price, 4),
            realized_pnl_brl=round(realized_pnl, 2),
            fee_brl=round(fee_brl, 2),
        )
        return trade

    @staticmethod
    async def record_equity_snapshot(
        session: AsyncSession, config: BotConfig, price_map: dict[str, float]
    ) -> EquitySnapshot:
        open_positions = await PaperTraderService.list_open_positions(session)
        positions_value = 0.0
        for pos in open_positions:
            price = price_map.get(pos.symbol, float(pos.entry_price))
            positions_value += float(pos.quantity) * price

        cash = float(config.cash_balance_brl)
        snapshot = EquitySnapshot(
            cash_brl=cash,
            positions_value_brl=positions_value,
            total_equity_brl=cash + positions_value,
        )
        session.add(snapshot)
        await session.commit()
        return snapshot

    @staticmethod
    async def reset_wallet(
        session: AsyncSession, initial_balance_brl: float | None = None
    ) -> BotConfig:
        config = await PaperTraderService.get_or_create_config(session)
        new_balance = (
            initial_balance_brl
            if initial_balance_brl is not None and initial_balance_brl > 0
            else float(config.initial_balance_brl)
        )

        await session.execute(delete(Trade))
        await session.execute(delete(Position))
        await session.execute(delete(EquitySnapshot))

        config.initial_balance_brl = new_balance
        config.cash_balance_brl = new_balance
        unit = "US$" if config.symbol.upper().endswith("/USDT") else "R$"
        await PaperTraderService.record_event(
            session,
            event_type="WALLET_RESET",
            message=f"Carteira simulada reiniciada com banca de {unit} {new_balance:,.2f}.",
            commit=False,
        )
        await session.commit()
        await session.refresh(config)
        return config
