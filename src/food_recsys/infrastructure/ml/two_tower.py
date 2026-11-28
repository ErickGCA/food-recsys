"""Two-Tower (Dual Encoder) neural network implemented from scratch in PyTorch.

Architecture:
- UserTower: encodes (user_id, preferred_cuisine, meal_time, avg_ticket) -> u in R^D
- ItemTower: encodes (restaurant_id, cuisine, price_tier, rating, delivery) -> v in R^D
- Both outputs are L2-normalized (||u||_2 = ||v||_2 = 1), so dot product equals
  exact cosine similarity in FAISS IndexFlatIP.
- Training uses In-Batch Softmax (contrastive) loss: each positive (user_i, item_i)
  pair is pulled together while all other items j != i in the batch act as negatives.
"""

from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as fn

USER_CONTINUOUS_DIM = 5
ITEM_CONTINUOUS_DIM = 3


@dataclass(frozen=True)
class TwoTowerConfig:
    """Hyperparameters defining the Two-Tower architecture."""

    num_users: int
    num_restaurants: int
    num_cuisines: int
    id_embed_dim: int = 32
    cuisine_embed_dim: int = 16
    hidden_dim: int = 64
    embedding_dim: int = 64
    temperature: float = 0.07


class UserTower(nn.Module):
    """Encodes user identity and meal-time context into an L2-normalized vector."""

    def __init__(self, config: TwoTowerConfig) -> None:
        super().__init__()
        self.user_embedding = nn.Embedding(config.num_users, config.id_embed_dim)
        self.cuisine_embedding = nn.Embedding(config.num_cuisines, config.cuisine_embed_dim)
        input_dim = config.id_embed_dim + config.cuisine_embed_dim + USER_CONTINUOUS_DIM
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.embedding_dim),
        )

    def forward(
        self,
        user_idx: torch.Tensor,
        cuisine_idx: torch.Tensor,
        continuous: torch.Tensor,
    ) -> torch.Tensor:
        u_emb = self.user_embedding(user_idx)  # (B, id_embed_dim)
        c_emb = self.cuisine_embedding(cuisine_idx)  # (B, cuisine_embed_dim)
        features = torch.cat([u_emb, c_emb, continuous], dim=-1)  # (B, input_dim)
        raw_vec: torch.Tensor = self.mlp(features)  # (B, embedding_dim)
        return fn.normalize(raw_vec, p=2, dim=-1)  # (B, embedding_dim), unit L2 norm


class ItemTower(nn.Module):
    """Encodes restaurant attributes into an L2-normalized vector."""

    def __init__(self, config: TwoTowerConfig) -> None:
        super().__init__()
        self.restaurant_embedding = nn.Embedding(config.num_restaurants, config.id_embed_dim)
        self.cuisine_embedding = nn.Embedding(config.num_cuisines, config.cuisine_embed_dim)
        input_dim = config.id_embed_dim + config.cuisine_embed_dim + ITEM_CONTINUOUS_DIM
        self.mlp = nn.Sequential(
            nn.Linear(input_dim, config.hidden_dim),
            nn.ReLU(),
            nn.Linear(config.hidden_dim, config.embedding_dim),
        )

    def forward(
        self,
        restaurant_idx: torch.Tensor,
        cuisine_idx: torch.Tensor,
        continuous: torch.Tensor,
    ) -> torch.Tensor:
        r_emb = self.restaurant_embedding(restaurant_idx)  # (B, id_embed_dim)
        c_emb = self.cuisine_embedding(cuisine_idx)  # (B, cuisine_embed_dim)
        features = torch.cat([r_emb, c_emb, continuous], dim=-1)  # (B, input_dim)
        raw_vec: torch.Tensor = self.mlp(features)  # (B, embedding_dim)
        return fn.normalize(raw_vec, p=2, dim=-1)  # (B, embedding_dim), unit L2 norm


class TwoTowerModel(nn.Module):
    """Dual-encoder retrieval model pairing UserTower and ItemTower."""

    def __init__(self, config: TwoTowerConfig) -> None:
        super().__init__()
        self.config = config
        self.user_tower = UserTower(config)
        self.item_tower = ItemTower(config)

    def encode_user(
        self,
        user_idx: torch.Tensor,
        cuisine_idx: torch.Tensor,
        continuous: torch.Tensor,
    ) -> torch.Tensor:
        out: torch.Tensor = self.user_tower(user_idx, cuisine_idx, continuous)
        return out

    def encode_item(
        self,
        restaurant_idx: torch.Tensor,
        cuisine_idx: torch.Tensor,
        continuous: torch.Tensor,
    ) -> torch.Tensor:
        out: torch.Tensor = self.item_tower(restaurant_idx, cuisine_idx, continuous)
        return out

    def compute_in_batch_loss(
        self,
        user_vecs: torch.Tensor,
        item_vecs: torch.Tensor,
        item_log_probs: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Compute in-batch softmax (InfoNCE) loss with optional LogQ correction.

        LogQ correction (Yi et al., Google 2019) subtracts log(P(item_j)) from each
        column j of the logit matrix so ultra-popular items do not dominate retrieval
        during training.

        Args:
            user_vecs: L2-normalized user embeddings of shape (B, D).
            item_vecs: L2-normalized positive item embeddings of shape (B, D).
            item_log_probs: Optional log sampling probabilities of shape (B,).
        """
        logits = torch.matmul(user_vecs, item_vecs.T) / self.config.temperature  # (B, B)
        if item_log_probs is not None:
            logits = logits - item_log_probs.unsqueeze(0)  # (B, B) LogQ bias correction
        labels = torch.arange(logits.size(0), device=logits.device)  # (B,)
        return fn.cross_entropy(logits, labels)
