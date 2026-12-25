from datetime import UTC, datetime
from typing import Any

from sqlalchemy import (
    Boolean,
    DateTime,
    Float,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.base import Base


def utc_now() -> datetime:
    return datetime.now(UTC)


class Candle(Base):
    """Série temporal OHLCV (hypertable no TimescaleDB)."""

    __tablename__ = "candles"

    symbol: Mapped[str] = mapped_column(String(24), primary_key=True)
    timeframe: Mapped[str] = mapped_column(String(10), primary_key=True)
    timestamp: Mapped[datetime] = mapped_column(DateTime(timezone=True), primary_key=True)
    open: Mapped[float] = mapped_column(Float, nullable=False)
    high: Mapped[float] = mapped_column(Float, nullable=False)
    low: Mapped[float] = mapped_column(Float, nullable=False)
    close: Mapped[float] = mapped_column(Float, nullable=False)
    volume: Mapped[float] = mapped_column(Float, nullable=False)

    __table_args__ = (
        Index("ix_candles_symbol_tf_ts_desc", "symbol", "timeframe", "timestamp"),
    )


class BotConfig(Base):
    """Estado e configuração persistida do bot de paper trading."""

    __tablename__ = "bot_config"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    is_running: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    symbol: Mapped[str] = mapped_column(String(24), default="SOL/BRL", nullable=False)
    timeframe: Mapped[str] = mapped_column(String(10), default="5m", nullable=False)
    strategy: Mapped[str] = mapped_column(String(40), default="ema_rsi", nullable=False)

    initial_balance_brl: Mapped[float] = mapped_column(
        Numeric(18, 8, asdecimal=False), default=10000.0, nullable=False
    )
    cash_balance_brl: Mapped[float] = mapped_column(
        Numeric(18, 8, asdecimal=False), default=10000.0, nullable=False
    )
    trade_amount_brl: Mapped[float] = mapped_column(
        Numeric(18, 8, asdecimal=False), default=1000.0, nullable=False
    )

    stop_loss_pct: Mapped[float] = mapped_column(Float, default=3.0, nullable=False)
    take_profit_pct: Mapped[float | None] = mapped_column(Float, default=6.0, nullable=True)
    trailing_stop_pct: Mapped[float | None] = mapped_column(Float, default=2.5, nullable=True)
    trailing_activation_pct: Mapped[float] = mapped_column(Float, default=2.0, nullable=False)
    use_atr_stops: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    atr_sl_mult: Mapped[float] = mapped_column(Float, default=2.0, nullable=False)
    atr_trailing_mult: Mapped[float] = mapped_column(Float, default=1.5, nullable=False)
    fee_rate: Mapped[float] = mapped_column(Float, default=0.001, nullable=False)
    slippage_rate: Mapped[float] = mapped_column(Float, default=0.0005, nullable=False)
    poll_interval_seconds: Mapped[int] = mapped_column(Integer, default=15, nullable=False)

    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, onupdate=utc_now, nullable=False
    )


class Position(Base):
    """Posição aberta ou encerrada no simulador."""

    __tablename__ = "positions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(24), index=True, nullable=False)
    timeframe: Mapped[str] = mapped_column(String(10), nullable=False)
    strategy: Mapped[str] = mapped_column(String(40), nullable=False)
    status: Mapped[str] = mapped_column(String(16), default="OPEN", index=True, nullable=False)

    entry_price: Mapped[float] = mapped_column(Numeric(18, 8, asdecimal=False), nullable=False)
    quantity: Mapped[float] = mapped_column(Numeric(18, 8, asdecimal=False), nullable=False)
    cost_brl: Mapped[float] = mapped_column(Numeric(18, 8, asdecimal=False), nullable=False)
    entry_fee_brl: Mapped[float] = mapped_column(Numeric(18, 8, asdecimal=False), nullable=False)

    highest_price: Mapped[float] = mapped_column(Numeric(18, 8, asdecimal=False), nullable=False)
    stop_loss_price: Mapped[float] = mapped_column(Numeric(18, 8, asdecimal=False), nullable=False)
    take_profit_price: Mapped[float | None] = mapped_column(
        Numeric(18, 8, asdecimal=False), nullable=True
    )
    trailing_active: Mapped[bool] = mapped_column(Boolean, default=False, nullable=False)
    trailing_stop_price: Mapped[float | None] = mapped_column(
        Numeric(18, 8, asdecimal=False), nullable=True
    )

    exit_price: Mapped[float | None] = mapped_column(
        Numeric(18, 8, asdecimal=False), nullable=True
    )
    exit_reason: Mapped[str | None] = mapped_column(String(255), nullable=True)
    realized_pnl_brl: Mapped[float | None] = mapped_column(
        Numeric(18, 8, asdecimal=False), nullable=True
    )

    entry_indicators: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    opened_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, nullable=False
    )
    closed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)

    trades: Mapped[list["Trade"]] = relationship(back_populates="position")


class Trade(Base):
    """Livro razão (ledger) imutável de todas as ordens simuladas executadas."""

    __tablename__ = "trades"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    position_id: Mapped[int | None] = mapped_column(
        ForeignKey("positions.id", ondelete="SET NULL"), index=True, nullable=True
    )
    symbol: Mapped[str] = mapped_column(String(24), index=True, nullable=False)
    strategy: Mapped[str] = mapped_column(String(40), nullable=False)
    side: Mapped[str] = mapped_column(String(8), nullable=False)  # BUY | SELL
    price: Mapped[float] = mapped_column(Numeric(18, 8, asdecimal=False), nullable=False)
    quantity: Mapped[float] = mapped_column(Numeric(18, 8, asdecimal=False), nullable=False)
    total_brl: Mapped[float] = mapped_column(Numeric(18, 8, asdecimal=False), nullable=False)
    fee_brl: Mapped[float] = mapped_column(Numeric(18, 8, asdecimal=False), nullable=False)
    realized_pnl_brl: Mapped[float | None] = mapped_column(
        Numeric(18, 8, asdecimal=False), nullable=True
    )
    reason: Mapped[str] = mapped_column(String(255), nullable=False)
    indicators_snapshot: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    executed_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, index=True, nullable=False
    )

    position: Mapped[Position | None] = relationship(back_populates="trades")


class BotEvent(Base):
    """Eventos de negócio e auditoria exibidos no painel (separados de logs técnicos)."""

    __tablename__ = "bot_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    level: Mapped[str] = mapped_column(String(16), default="INFO", nullable=False)
    event_type: Mapped[str] = mapped_column(String(48), index=True, nullable=False)
    symbol: Mapped[str | None] = mapped_column(String(24), nullable=True)
    message: Mapped[str] = mapped_column(Text, nullable=False)
    payload: Mapped[dict[str, Any] | None] = mapped_column(JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, index=True, nullable=False
    )


class EquitySnapshot(Base):
    """Histórico do patrimônio total (caixa BRL + posições abertas) para curva de capital."""

    __tablename__ = "equity_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    cash_brl: Mapped[float] = mapped_column(Numeric(18, 8, asdecimal=False), nullable=False)
    positions_value_brl: Mapped[float] = mapped_column(
        Numeric(18, 8, asdecimal=False), nullable=False
    )
    total_equity_brl: Mapped[float] = mapped_column(
        Numeric(18, 8, asdecimal=False), nullable=False
    )
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utc_now, index=True, nullable=False
    )
