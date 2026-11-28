"""SQLAlchemy repository adapters implementing UserRepository and RestaurantRepository."""

from collections.abc import Sequence

from sqlalchemy import Engine, select
from sqlalchemy.orm import Session, sessionmaker

from food_recsys.domain.entities import Order, Restaurant, User
from food_recsys.infrastructure.storage.postgres_models import (
    OrderRecord,
    RestaurantRecord,
    UserRecord,
)


class PostgresUserRepository:
    """Operational persistence adapter for users (PostgreSQL via SQLAlchemy)."""

    def __init__(self, engine: Engine) -> None:
        self._session_factory: sessionmaker[Session] = sessionmaker(bind=engine)

    def upsert_many(self, users: Sequence[User]) -> None:
        with self._session_factory() as session:
            for user in users:
                session.merge(
                    UserRecord(
                        user_id=user.user_id,
                        avg_ticket=user.avg_ticket,
                        preferred_cuisine=user.preferred_cuisine,
                    )
                )
            session.commit()

    def get_by_id(self, user_id: str) -> User | None:
        with self._session_factory() as session:
            record = session.get(UserRecord, user_id)
            if record is None:
                return None
            return User(
                user_id=record.user_id,
                avg_ticket=record.avg_ticket,
                preferred_cuisine=record.preferred_cuisine,
            )


class PostgresRestaurantRepository:
    """Operational persistence adapter for restaurants (PostgreSQL via SQLAlchemy)."""

    def __init__(self, engine: Engine) -> None:
        self._session_factory: sessionmaker[Session] = sessionmaker(bind=engine)

    def upsert_many(self, restaurants: Sequence[Restaurant]) -> None:
        with self._session_factory() as session:
            for rest in restaurants:
                session.merge(
                    RestaurantRecord(
                        restaurant_id=rest.restaurant_id,
                        name=rest.name,
                        cuisine=rest.cuisine,
                        price_tier=rest.price_tier,
                        rating=rest.rating,
                        avg_delivery_min=rest.avg_delivery_min,
                        open_hour=rest.open_hour,
                        close_hour=rest.close_hour,
                    )
                )
            session.commit()

    def get_by_ids(self, restaurant_ids: Sequence[str]) -> list[Restaurant]:
        if not restaurant_ids:
            return []
        with self._session_factory() as session:
            stmt = select(RestaurantRecord).where(
                RestaurantRecord.restaurant_id.in_(restaurant_ids)
            )
            records = session.scalars(stmt).all()
            by_id = {r.restaurant_id: self._to_entity(r) for r in records}
            return [by_id[rid] for rid in restaurant_ids if rid in by_id]

    def list_all(self) -> list[Restaurant]:
        with self._session_factory() as session:
            records = session.scalars(select(RestaurantRecord)).all()
            return [self._to_entity(r) for r in records]

    @staticmethod
    def _to_entity(record: RestaurantRecord) -> Restaurant:
        return Restaurant(
            restaurant_id=record.restaurant_id,
            name=record.name,
            cuisine=record.cuisine,
            price_tier=record.price_tier,
            rating=record.rating,
            avg_delivery_min=record.avg_delivery_min,
            open_hour=record.open_hour,
            close_hour=record.close_hour,
        )


class PostgresOrderRepository:
    """Operational persistence adapter for online orders (PostgreSQL via SQLAlchemy)."""

    def __init__(self, engine: Engine) -> None:
        self._session_factory: sessionmaker[Session] = sessionmaker(bind=engine)

    def create(self, order: Order) -> None:
        with self._session_factory() as session:
            session.add(
                OrderRecord(
                    order_id=order.order_id,
                    user_id=order.user_id,
                    restaurant_id=order.restaurant_id,
                    order_value=order.order_value,
                    created_at=order.created_at,
                )
            )
            session.commit()

    def list_by_user(self, user_id: str) -> list[Order]:
        with self._session_factory() as session:
            stmt = (
                select(OrderRecord)
                .where(OrderRecord.user_id == user_id)
                .order_by(OrderRecord.created_at.asc())
            )
            records = session.scalars(stmt).all()
            return [
                Order(
                    order_id=r.order_id,
                    user_id=r.user_id,
                    restaurant_id=r.restaurant_id,
                    order_value=r.order_value,
                    created_at=r.created_at,
                )
                for r in records
            ]
