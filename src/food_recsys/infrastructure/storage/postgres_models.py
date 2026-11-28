"""SQLAlchemy 2.0 ORM models for operational metadata (PostgreSQL)."""

from datetime import datetime

from sqlalchemy import DateTime, Engine, Float, ForeignKey, Index, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.pool import StaticPool


class Base(DeclarativeBase):
    """Declarative base for relational catalog, user, and order tables."""


class UserRecord(Base):
    """Relational table storing user profiles and O(1) incremental aggregates."""

    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    avg_ticket: Mapped[float] = mapped_column(Float, nullable=False)
    preferred_cuisine: Mapped[str] = mapped_column(String(64), nullable=False)
    order_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    total_spend: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    version: Mapped[int] = mapped_column(Integer, nullable=False, default=1)


class RestaurantRecord(Base):
    """Relational table storing restaurant catalog metadata."""

    __tablename__ = "restaurants"

    restaurant_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    cuisine: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    price_tier: Mapped[int] = mapped_column(Integer, nullable=False)
    rating: Mapped[float] = mapped_column(Float, nullable=False)
    avg_delivery_min: Mapped[int] = mapped_column(Integer, nullable=False)
    open_hour: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    close_hour: Mapped[int] = mapped_column(Integer, nullable=False, default=23)


class OrderRecord(Base):
    """Relational table storing online orders placed through POST /orders."""

    __tablename__ = "orders"
    __table_args__ = (Index("ix_orders_user_created", "user_id", "created_at"),)

    order_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    user_id: Mapped[str] = mapped_column(String(64), ForeignKey("users.user_id"), nullable=False)
    restaurant_id: Mapped[str] = mapped_column(
        String(64), ForeignKey("restaurants.restaurant_id"), nullable=False
    )
    order_value: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    idempotency_key: Mapped[str | None] = mapped_column(String(128), unique=True, nullable=True)


def create_db_engine(
    database_url: str,
    pool_size: int = 10,
    max_overflow: int = 20,
    pool_timeout: int = 30,
) -> Engine:
    """Create a tuned SQLAlchemy engine (PostgreSQL pool or in-memory SQLite for tests)."""
    if database_url.startswith("sqlite:///:memory:"):
        return create_engine(
            database_url,
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
    return create_engine(
        database_url,
        pool_pre_ping=True,
        pool_size=pool_size,
        max_overflow=max_overflow,
        pool_timeout=pool_timeout,
        pool_recycle=1800,
    )


def init_schema(engine: Engine) -> None:
    """Create tables if they do not exist yet."""
    Base.metadata.create_all(bind=engine)
