---
description: PyTorch modeling, reproducibility, training hygiene, and vector search conventions.
---

# ML & PyTorch Rules

## 1. Reproducibility
- Every training run, mock data generation, and evaluation MUST accept an explicit `seed: int` (default `42`) and seed `random`, `numpy`, and `torch`.

## 2. Two-Tower Modeling Conventions
- **User Tower** and **Item (Restaurant) Tower** MUST output embeddings of the exact same `embedding_dim` (default `64`).
- Both towers MUST apply **L2 normalization** (`F.normalize(x, p=2, dim=-1)`) at the output layer. This ensures that `IndexFlatIP` (inner product) in FAISS computes exact **cosine similarity**.
- Document tensor shapes inline on non-trivial operations:
  ```python
  user_vec = self.user_tower(user_features)  # (B, D)
  item_vec = self.item_tower(item_features)  # (B, D)
  scores = torch.matmul(user_vec, item_vec.T)  # (B, B) in-batch logits
  ```

## 3. Data Leakage Prevention
- Never use random row splits for time-ordered order histories. Always use a **temporal split** (e.g., train on earlier timestamps, validate/test on the most recent orders).
- Fit encoders/scalers (vocabulary maps, price normalization) strictly on the **training split**, then transform validation/test.

## 4. Offline Evaluation Metrics
- Report at least **`Recall@K`** and **`NDCG@K`** (default `K=10`) against the full item catalog indexed in FAISS, comparing:
  1. **Random baseline**
  2. **Popularity baseline** (top-K most frequent training items)
  3. **Stage-1 Two-Tower retrieval**
  4. **Stage-2 Cross-Feature Ranking** (when enabled)
