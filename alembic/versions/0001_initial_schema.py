"""Initial schema with TimescaleDB candles hypertable.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-19 22:00:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op
from sqlalchemy.dialects import postgresql

revision: str = "0001_initial_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.create_table(
        "candles",
        sa.Column("symbol", sa.String(length=24), nullable=False),
        sa.Column("timeframe", sa.String(length=10), nullable=False),
        sa.Column("timestamp", sa.DateTime(timezone=True), nullable=False),
        sa.Column("open", sa.Float(), nullable=False),
        sa.Column("high", sa.Float(), nullable=False),
        sa.Column("low", sa.Float(), nullable=False),
        sa.Column("close", sa.Float(), nullable=False),
        sa.Column("volume", sa.Float(), nullable=False),
        sa.PrimaryKeyConstraint("symbol", "timeframe", "timestamp"),
    )
    op.create_index(
        "ix_candles_symbol_tf_ts_desc",
        "candles",
        ["symbol", "timeframe", "timestamp"],
        unique=False,
    )

    # Ativa TimescaleDB hypertable automaticamente quando disponível
    op.execute(
        """
        DO $$
        BEGIN
            CREATE EXTENSION IF NOT EXISTS timescaledb;
            PERFORM create_hypertable('candles', 'timestamp', if_not_exists => TRUE);
        EXCEPTION WHEN OTHERS THEN
            RAISE NOTICE 'TimescaleDB indisponivel; mantendo tabela padrao PostgreSQL.';
        END $$;
        """
    )

    op.create_table(
        "bot_config",
        sa.Column("id", sa.Integer(), nullable=False),
        sa.Column("is_running", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("symbol", sa.String(length=24), nullable=False, server_default="SOL/BRL"),
        sa.Column("timeframe", sa.String(length=10), nullable=False, server_default="5m"),
        sa.Column("strategy", sa.String(length=40), nullable=False, server_default="ema_rsi"),
        sa.Column("initial_balance_brl", sa.Numeric(18, 8), nullable=False, server_default="10000"),
        sa.Column("cash_balance_brl", sa.Numeric(18, 8), nullable=False, server_default="10000"),
        sa.Column("trade_amount_brl", sa.Numeric(18, 8), nullable=False, server_default="1000"),
        sa.Column("stop_loss_pct", sa.Float(), nullable=False, server_default="3.0"),
        sa.Column("take_profit_pct", sa.Float(), nullable=True, server_default="6.0"),
        sa.Column("trailing_stop_pct", sa.Float(), nullable=True, server_default="2.5"),
        sa.Column("trailing_activation_pct", sa.Float(), nullable=False, server_default="2.0"),
        sa.Column("fee_rate", sa.Float(), nullable=False, server_default="0.001"),
        sa.Column("slippage_rate", sa.Float(), nullable=False, server_default="0.0005"),
        sa.Column("poll_interval_seconds", sa.Integer(), nullable=False, server_default="15"),
        sa.Column("updated_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )

    op.create_table(
        "positions",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("symbol", sa.String(length=24), nullable=False),
        sa.Column("timeframe", sa.String(length=10), nullable=False),
        sa.Column("strategy", sa.String(length=40), nullable=False),
        sa.Column("status", sa.String(length=16), nullable=False, server_default="OPEN"),
        sa.Column("entry_price", sa.Numeric(18, 8), nullable=False),
        sa.Column("quantity", sa.Numeric(18, 8), nullable=False),
        sa.Column("cost_brl", sa.Numeric(18, 8), nullable=False),
        sa.Column("entry_fee_brl", sa.Numeric(18, 8), nullable=False),
        sa.Column("highest_price", sa.Numeric(18, 8), nullable=False),
        sa.Column("stop_loss_price", sa.Numeric(18, 8), nullable=False),
        sa.Column("take_profit_price", sa.Numeric(18, 8), nullable=True),
        sa.Column("trailing_active", sa.Boolean(), nullable=False, server_default=sa.text("false")),
        sa.Column("trailing_stop_price", sa.Numeric(18, 8), nullable=True),
        sa.Column("exit_price", sa.Numeric(18, 8), nullable=True),
        sa.Column("exit_reason", sa.String(length=40), nullable=True),
        sa.Column("realized_pnl_brl", sa.Numeric(18, 8), nullable=True),
        sa.Column("entry_indicators", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("opened_at", sa.DateTime(timezone=True), nullable=False),
        sa.Column("closed_at", sa.DateTime(timezone=True), nullable=True),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_positions_symbol", "positions", ["symbol"], unique=False)
    op.create_index("ix_positions_status", "positions", ["status"], unique=False)

    op.create_table(
        "trades",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("position_id", sa.Integer(), nullable=True),
        sa.Column("symbol", sa.String(length=24), nullable=False),
        sa.Column("strategy", sa.String(length=40), nullable=False),
        sa.Column("side", sa.String(length=8), nullable=False),
        sa.Column("price", sa.Numeric(18, 8), nullable=False),
        sa.Column("quantity", sa.Numeric(18, 8), nullable=False),
        sa.Column("total_brl", sa.Numeric(18, 8), nullable=False),
        sa.Column("fee_brl", sa.Numeric(18, 8), nullable=False),
        sa.Column("realized_pnl_brl", sa.Numeric(18, 8), nullable=True),
        sa.Column("reason", sa.String(length=64), nullable=False),
        sa.Column("indicators_snapshot", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("executed_at", sa.DateTime(timezone=True), nullable=False),
        sa.ForeignKeyConstraint(["position_id"], ["positions.id"], ondelete="SET NULL"),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_trades_position_id", "trades", ["position_id"], unique=False)
    op.create_index("ix_trades_symbol", "trades", ["symbol"], unique=False)
    op.create_index("ix_trades_executed_at", "trades", ["executed_at"], unique=False)

    op.create_table(
        "bot_events",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("level", sa.String(length=16), nullable=False, server_default="INFO"),
        sa.Column("event_type", sa.String(length=48), nullable=False),
        sa.Column("symbol", sa.String(length=24), nullable=True),
        sa.Column("message", sa.Text(), nullable=False),
        sa.Column("payload", postgresql.JSONB(astext_type=sa.Text()), nullable=True),
        sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index("ix_bot_events_event_type", "bot_events", ["event_type"], unique=False)
    op.create_index("ix_bot_events_created_at", "bot_events", ["created_at"], unique=False)

    op.create_table(
        "equity_snapshots",
        sa.Column("id", sa.Integer(), autoincrement=True, nullable=False),
        sa.Column("cash_brl", sa.Numeric(18, 8), nullable=False),
        sa.Column("positions_value_brl", sa.Numeric(18, 8), nullable=False),
        sa.Column("total_equity_brl", sa.Numeric(18, 8), nullable=False),
        sa.Column("recorded_at", sa.DateTime(timezone=True), nullable=False),
        sa.PrimaryKeyConstraint("id"),
    )
    op.create_index(
        "ix_equity_snapshots_recorded_at", "equity_snapshots", ["recorded_at"], unique=False
    )


def downgrade() -> None:
    op.drop_table("equity_snapshots")
    op.drop_table("bot_events")
    op.drop_table("trades")
    op.drop_table("positions")
    op.drop_table("bot_config")
    op.drop_table("candles")
