"""Initial schema: users, restaurants, and orders tables.

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-11-28
"""

from collections.abc import Sequence

import sqlalchemy as sa
from alembic import op

revision: str = "0001_initial_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    bind = op.get_bind()
    inspector = sa.inspect(bind)

    if not inspector.has_table("users"):
        op.create_table(
            "users",
            sa.Column("user_id", sa.String(length=64), primary_key=True),
            sa.Column("avg_ticket", sa.Float(), nullable=False),
            sa.Column("preferred_cuisine", sa.String(length=64), nullable=False),
        )

    if not inspector.has_table("restaurants"):
        op.create_table(
            "restaurants",
            sa.Column("restaurant_id", sa.String(length=64), primary_key=True),
            sa.Column("name", sa.String(length=128), nullable=False),
            sa.Column("cuisine", sa.String(length=64), nullable=False),
            sa.Column("price_tier", sa.Integer(), nullable=False),
            sa.Column("rating", sa.Float(), nullable=False),
            sa.Column("avg_delivery_min", sa.Integer(), nullable=False),
            sa.Column("open_hour", sa.Integer(), nullable=False, server_default="0"),
            sa.Column("close_hour", sa.Integer(), nullable=False, server_default="23"),
        )
        op.create_index("ix_restaurants_cuisine", "restaurants", ["cuisine"])

    if not inspector.has_table("orders"):
        op.create_table(
            "orders",
            sa.Column("order_id", sa.String(length=64), primary_key=True),
            sa.Column(
                "user_id", sa.String(length=64), sa.ForeignKey("users.user_id"), nullable=False
            ),
            sa.Column(
                "restaurant_id",
                sa.String(length=64),
                sa.ForeignKey("restaurants.restaurant_id"),
                nullable=False,
            ),
            sa.Column("order_value", sa.Float(), nullable=False),
            sa.Column("created_at", sa.DateTime(timezone=True), nullable=False),
        )
        op.create_index("ix_orders_user_created", "orders", ["user_id", "created_at"])


def downgrade() -> None:
    op.drop_index("ix_orders_user_created", table_name="orders")
    op.drop_table("orders")
    op.drop_index("ix_restaurants_cuisine", table_name="restaurants")
    op.drop_table("restaurants")
    op.drop_table("users")
