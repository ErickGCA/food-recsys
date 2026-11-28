"""Add idempotency_key to orders and O(1) aggregates + version to users.

Revision ID: 0002_idempotency_and_user_aggregates
Revises: 0001_initial_schema
Create Date: 2026-11-28
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0002_idempotency_aggregates"
down_revision: str | Sequence[str] | None = "0001_initial_schema"
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    user_cols = {col["name"] for col in inspector.get_columns("users")}
    if "order_count" not in user_cols:
        op.add_column(
            "users",
            sa.Column("order_count", sa.Integer(), nullable=False, server_default="0"),
        )
    if "total_spend" not in user_cols:
        op.add_column(
            "users",
            sa.Column("total_spend", sa.Float(), nullable=False, server_default="0.0"),
        )
    if "version" not in user_cols:
        op.add_column(
            "users",
            sa.Column("version", sa.Integer(), nullable=False, server_default="1"),
        )

    order_cols = {col["name"] for col in inspector.get_columns("orders")}
    if "idempotency_key" not in order_cols:
        op.add_column(
            "orders",
            sa.Column("idempotency_key", sa.String(length=128), nullable=True),
        )
        op.create_unique_constraint(
            "uq_orders_idempotency_key",
            "orders",
            ["idempotency_key"],
        )


def downgrade() -> None:
    op.drop_constraint("uq_orders_idempotency_key", "orders", type_="unique")
    op.drop_column("orders", "idempotency_key")
    op.drop_column("users", "version")
    op.drop_column("users", "total_spend")
    op.drop_column("users", "order_count")
