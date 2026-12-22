"""Widen exit_reason and reason columns to VARCHAR(255).

Revision ID: 0002_widen_reason_columns
Revises: 0001_initial_schema
Create Date: 2026-12-20 08:40:00.000000
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_widen_reason_columns"
down_revision: str | Sequence[str] | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.alter_column(
        "positions",
        "exit_reason",
        existing_type=sa.String(length=40),
        type_=sa.String(length=255),
        existing_nullable=True,
    )
    op.alter_column(
        "trades",
        "reason",
        existing_type=sa.String(length=64),
        type_=sa.String(length=255),
        existing_nullable=False,
    )


def downgrade() -> None:
    op.alter_column(
        "trades",
        "reason",
        existing_type=sa.String(length=255),
        type_=sa.String(length=64),
        existing_nullable=False,
    )
    op.alter_column(
        "positions",
        "exit_reason",
        existing_type=sa.String(length=255),
        type_=sa.String(length=40),
        existing_nullable=True,
    )
