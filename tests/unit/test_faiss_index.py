"""Unit tests for the FAISS VectorIndex adapter."""

from pathlib import Path

import pytest

from food_recsys.domain.ports import VectorIndex
from food_recsys.infrastructure.vector_db.faiss_index import FaissVectorIndex


class TestFaissVectorIndex:
    def test_conforms_to_vector_index_protocol(self) -> None:
        index = FaissVectorIndex(dimension=4)
        assert isinstance(index, VectorIndex)

    def test_returns_nearest_vectors_by_cosine_similarity(self) -> None:
        index = FaissVectorIndex(dimension=3)
        index.add(
            item_ids=["r_pizza", "r_sushi", "r_bakery"],
            vectors=[
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 1.0],
            ],
        )

        results = index.search(query_vector=[0.95, 0.05, 0.0], top_k=2)

        assert len(results) == 2
        assert results[0][0] == "r_pizza"
        assert results[0][1] == pytest.approx(0.95, abs=1e-4)
        assert results[1][0] == "r_sushi"

    def test_persists_and_reloads_index_from_disk(self, tmp_path: Path) -> None:
        index_path = tmp_path / "catalog.faiss"
        original = FaissVectorIndex(dimension=2)
        original.add(
            item_ids=["r_1", "r_2"],
            vectors=[[1.0, 0.0], [0.0, 1.0]],
        )
        original.save(index_path)

        reloaded = FaissVectorIndex(dimension=2)
        reloaded.load(index_path)

        results = reloaded.search(query_vector=[0.0, 1.0], top_k=1)
        assert reloaded.size == 2
        assert results[0][0] == "r_2"
        assert results[0][1] == pytest.approx(1.0, abs=1e-4)
