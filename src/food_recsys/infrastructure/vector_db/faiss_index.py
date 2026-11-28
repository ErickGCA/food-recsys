"""FAISS vector search adapter implementing the VectorIndex hexagonal port.

Uses faiss.IndexFlatIP (Inner Product). Because both Two-Tower embeddings are
L2-normalized (||v||_2 = 1), inner product equals exact cosine similarity.
"""

import json
from collections.abc import Sequence
from pathlib import Path

import faiss
import numpy as np


class FaissVectorIndex:
    """In-memory and persistable FAISS IndexFlatIP adapter."""

    def __init__(self, dimension: int) -> None:
        if dimension <= 0:
            raise ValueError("dimension must be positive.")
        self._dimension = dimension
        self._index: faiss.Index = faiss.IndexFlatIP(dimension)
        self._item_ids: list[str] = []

    @property
    def size(self) -> int:
        return len(self._item_ids)

    def add(self, item_ids: Sequence[str], vectors: Sequence[Sequence[float]]) -> None:
        if len(item_ids) != len(vectors):
            raise ValueError("item_ids and vectors must have the same length.")
        if not item_ids:
            return
        matrix = np.asarray(vectors, dtype=np.float32)  # (N, D)
        if matrix.ndim != 2 or matrix.shape[1] != self._dimension:
            raise ValueError(
                f"Expected vectors of shape (N, {self._dimension}), got {matrix.shape}"
            )
        self._index.add(matrix)
        self._item_ids.extend(item_ids)

    def search(self, query_vector: Sequence[float], top_k: int) -> list[tuple[str, float]]:
        if self.size == 0 or top_k <= 0:
            return []
        query = np.asarray(query_vector, dtype=np.float32).reshape(1, -1)  # (1, D)
        if query.shape[1] != self._dimension:
            raise ValueError(
                f"Expected query vector of dimension {self._dimension}, got {query.shape[1]}"
            )
        k = min(top_k, self.size)
        scores, indices = self._index.search(query, k)  # (1, k), (1, k)
        results: list[tuple[str, float]] = []
        for idx, score in zip(indices[0].tolist(), scores[0].tolist(), strict=True):
            if 0 <= idx < len(self._item_ids):
                results.append((self._item_ids[idx], float(score)))
        return results

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        faiss.write_index(self._index, str(path))
        ids_path = path.with_suffix(".ids.json")
        ids_path.write_text(
            json.dumps({"dimension": self._dimension, "item_ids": self._item_ids}),
            encoding="utf-8",
        )

    def load(self, path: Path) -> None:
        ids_path = path.with_suffix(".ids.json")
        metadata = json.loads(ids_path.read_text(encoding="utf-8"))
        self._dimension = int(metadata["dimension"])
        self._item_ids = list(metadata["item_ids"])
        self._index = faiss.read_index(str(path))
