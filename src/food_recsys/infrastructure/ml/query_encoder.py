"""PyTorch adapter implementing domain.ports.UserQueryEncoder."""

import torch

from food_recsys.domain.entities import Restaurant, User
from food_recsys.infrastructure.ml.preprocessing import FeatureEncoder
from food_recsys.infrastructure.ml.two_tower import TwoTowerModel


class PyTorchUserQueryEncoder:
    """Runs a single User Tower forward pass to produce an L2-normalized query vector."""

    def __init__(self, model: TwoTowerModel, encoder: FeatureEncoder) -> None:
        self._model = model
        self._encoder = encoder
        self._model.eval()

    def encode_user_vector(
        self,
        user: User,
        hour_of_day: int,
        day_of_week: int,
    ) -> list[float]:
        encoded = self._encoder.encode_user_context(
            user=user,
            hour_of_day=hour_of_day,
            day_of_week=day_of_week,
        )
        with torch.no_grad():
            vec = self._model.encode_user(
                user_idx=torch.tensor([encoded.user_idx], dtype=torch.long),
                cuisine_idx=torch.tensor([encoded.cuisine_idx], dtype=torch.long),
                continuous=torch.tensor([encoded.continuous], dtype=torch.float32),
            )  # (1, D)
        values: list[float] = vec.squeeze(0).tolist()
        return values

    def encode_catalog(self, restaurants: list[Restaurant]) -> tuple[list[str], list[list[float]]]:
        """Batch-encode all restaurants with the Item Tower for offline FAISS indexing."""
        encoded_items = [self._encoder.encode_restaurant(r) for r in restaurants]
        with torch.no_grad():
            vecs = self._model.encode_item(
                restaurant_idx=torch.tensor(
                    [e.restaurant_idx for e in encoded_items], dtype=torch.long
                ),
                cuisine_idx=torch.tensor([e.cuisine_idx for e in encoded_items], dtype=torch.long),
                continuous=torch.tensor([e.continuous for e in encoded_items], dtype=torch.float32),
            )  # (N, D)
        ids = [r.restaurant_id for r in restaurants]
        vectors: list[list[float]] = vecs.tolist()
        return ids, vectors
