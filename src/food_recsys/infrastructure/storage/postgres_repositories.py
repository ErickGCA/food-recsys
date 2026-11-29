"""SQLAlchemy repository adapters implementing User, Restaurant, and Order Ports."""

import threading
from collections.abc import Sequence
from datetime import UTC, datetime
from uuid import uuid4

from sqlalchemy import Engine, select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

from food_recsys.domain.entities import Order, OrderIngestionResult, Restaurant, User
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
                existing = session.get(UserRecord, user.user_id)
                if existing is None:
                    session.add(
                        UserRecord(
                            user_id=user.user_id,
                            avg_ticket=user.avg_ticket,
                            preferred_cuisine=user.preferred_cuisine,
                            order_count=0,
                            total_spend=0.0,
                            version=user.version,
                        )
                    )
                else:
                    existing.avg_ticket = user.avg_ticket
                    existing.preferred_cuisine = user.preferred_cuisine
                    existing.version = max(existing.version, user.version)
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
                version=record.version,
            )

    def get_by_ids(self, user_ids: Sequence[str]) -> list[User]:
        if not user_ids:
            return []
        with self._session_factory() as session:
            stmt = select(UserRecord).where(UserRecord.user_id.in_(user_ids))
            records = session.scalars(stmt).all()
            return [
                User(
                    user_id=r.user_id,
                    avg_ticket=r.avg_ticket,
                    preferred_cuisine=r.preferred_cuisine,
                    version=r.version,
                )
                for r in records
            ]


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
    """Operational persistence adapter for online orders with ACID idempotent ingestion."""

    def __init__(self, engine: Engine) -> None:
        self._engine = engine
        self._session_factory: sessionmaker[Session] = sessionmaker(bind=engine)
        self._is_sqlite = engine.dialect.name == "sqlite"
        # SQLite lacks SELECT ... FOR UPDATE; serialize in-process for concurrency tests
        self._sqlite_lock = threading.Lock()

    def create(self, order: Order) -> None:
        with self._session_factory() as session:
            session.add(
                OrderRecord(
                    order_id=order.order_id,
                    user_id=order.user_id,
                    restaurant_id=order.restaurant_id,
                    order_value=order.order_value,
                    created_at=order.created_at,
                    idempotency_key=order.idempotency_key,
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
            return [self._to_order(r) for r in records]

    def ingest_atomic(
        self,
        user_id: str,
        restaurant_id: str,
        order_value: float,
        idempotency_key: str,
    ) -> OrderIngestionResult | None:
        """Atomically record an idempotent order and update O(1) user aggregates.

        Uses SELECT ... FOR UPDATE on PostgreSQL to prevent lost updates under
        concurrent writes for the same user_id. Returns None if restaurant_id
        does not exist.
        """
        if self._is_sqlite:
            with self._sqlite_lock:
                return self._ingest_in_tx(user_id, restaurant_id, order_value, idempotency_key)
        return self._ingest_in_tx(user_id, restaurant_id, order_value, idempotency_key)

    def _ingest_in_tx(
        self,
        user_id: str,
        restaurant_id: str,
        order_value: float,
        idempotency_key: str,
    ) -> OrderIngestionResult | None:
        try:
            with self._session_factory() as session:
                # 1. Fast-path idempotency check
                existing_order = session.scalars(
                    select(OrderRecord).where(OrderRecord.idempotency_key == idempotency_key)
                ).first()
                if existing_order is not None:
                    user_rec = session.get(UserRecord, existing_order.user_id)
                    if user_rec is None:
                        return None
                    return OrderIngestionResult(
                        order=self._to_order(existing_order),
                        updated_user=self._to_user(user_rec),
                        is_replay=True,
                    )

                # 2. Validate restaurant exists
                rest_rec = session.get(RestaurantRecord, restaurant_id)
                if rest_rec is None:
                    return None

                # 3. Acquire row-level lock on user (or create if new)
                user_stmt = select(UserRecord).where(UserRecord.user_id == user_id)
                if not self._is_sqlite:
                    user_stmt = user_stmt.with_for_update()
                user_rec = session.scalars(user_stmt).first()

                if user_rec is None:
                    user_rec = UserRecord(
                        user_id=user_id,
                        avg_ticket=round(order_value, 2),
                        preferred_cuisine=rest_rec.cuisine,
                        order_count=1,
                        total_spend=order_value,
                        version=1,
                    )
                    session.add(user_rec)
                    session.flush()
                else:
                    user_rec.order_count += 1
                    user_rec.total_spend += order_value
                    user_rec.avg_ticket = round(user_rec.total_spend / user_rec.order_count, 2)
                    user_rec.preferred_cuisine = rest_rec.cuisine
                    user_rec.version += 1

                # 4. Insert order with unique idempotency_key
                order_rec = OrderRecord(
                    order_id=f"ord_{uuid4().hex[:12]}",
                    user_id=user_id,
                    restaurant_id=restaurant_id,
                    order_value=order_value,
                    created_at=datetime.now(tz=UTC),
                    idempotency_key=idempotency_key,
                )
                session.add(order_rec)
                session.commit()
                session.refresh(order_rec)
                session.refresh(user_rec)

                return OrderIngestionResult(
                    order=self._to_order(order_rec),
                    updated_user=self._to_user(user_rec),
                    is_replay=False,
                )
        except IntegrityError:
            # Concurrent race on identical idempotency_key or brand-new user_id
            with self._session_factory() as session:
                replay_order = session.scalars(
                    select(OrderRecord).where(OrderRecord.idempotency_key == idempotency_key)
                ).first()
                if replay_order is not None:
                    user_rec = session.get(UserRecord, replay_order.user_id)
                    if user_rec is not None:
                        return OrderIngestionResult(
                            order=self._to_order(replay_order),
                            updated_user=self._to_user(user_rec),
                            is_replay=True,
                        )
            # Retry once if the conflict was two threads simultaneously creating the same new user
            return self._ingest_in_tx(user_id, restaurant_id, order_value, idempotency_key)

    @staticmethod
    def _to_order(record: OrderRecord) -> Order:
        return Order(
            order_id=record.order_id,
            user_id=record.user_id,
            restaurant_id=record.restaurant_id,
            order_value=record.order_value,
            created_at=record.created_at,
            idempotency_key=record.idempotency_key,
        )

    @staticmethod
    def _to_user(record: UserRecord) -> User:
        return User(
            user_id=record.user_id,
            avg_ticket=record.avg_ticket,
            preferred_cuisine=record.preferred_cuisine,
            version=record.version,
        )
