"""SQLAlchemy 2.0 ORM models for operational metadata (PostgreSQL)."""

from datetime import datetime

from sqlalchemy import DateTime, Engine, Float, ForeignKey, Index, Integer, String, create_engine
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column
from sqlalchemy.pool import StaticPool


class Base(DeclarativeBase):
    """Declarative base for relational catalog and user tables."""


class UserRecord(Base):
    """Relational table storing user profiles."""

    __tablename__ = "users"

    user_id: Mapped[str] = mapped_column(String(64), primary_key=True)
    avg_ticket: Mapped[float] = mapped_column(Float, nullable=False)
    preferred_cuisine: Mapped[str] = mapped_column(String(64), nullable=False)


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


def create_db_engine(database_url: str) -> Engine:
    """Create a SQLAlchemy engine (supports PostgreSQL and in-memory SQLite for tests)."""
    if database_url.startswith("sqlite:///:memory:"):
        return create_engine(
            database_url,
            connect_args={"check_same_thread": False},
            poolclass=StaticPool,
        )
    return create_engine(database_url, pool_pre_ping=True)


def init_schema(engine: Engine) -> None:
    """Create tables if they do not exist yet."""
    Base.metadata.create_all(bind=engine)
