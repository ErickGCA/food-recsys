---
name: train-and-eval
description: Run the offline Two-Tower training pipeline, export L2-normalized restaurant embeddings to FAISS, compute Recall@K and NDCG@K against a baseline, and save an experiment report.
---

# Train and Evaluate Two-Tower Pipeline

Use this skill when training or tuning the Two-Tower neural network and updating the FAISS index.

## Steps

1. **Verify Data Split & Contracts**:
   - Ensure the dataset adapter produces valid `User`, `Restaurant`, and `Interaction` records conforming to `.agents/rules/data-contracts.md`.
   - Confirm a **temporal split** is used (no future interactions leaking into training).
2. **Run ML Sanity Checks**:
   - Run `uv run pytest tests/ml` to verify tensor shapes, unit L2 norms, and gradient flow on a mini-batch before full training.
3. **Train Model & Build FAISS Index**:
   - Run the training pipeline with an explicit seed (default `42`).
   - Encode the full restaurant catalog with the Item Tower, assert L2 norm `≈ 1.0`, and persist the FAISS index + ID mapping under `artifacts/`.
4. **Evaluate Against Baseline**:
   - Compute `Recall@10` and `NDCG@10` on the temporal validation set for both:
     - Random / Popularity baseline
     - Trained Two-Tower + FAISS retrieval
   - Confirm the trained model outperforms the baseline and summarize results (loss curve, metrics, hyperparameters).
