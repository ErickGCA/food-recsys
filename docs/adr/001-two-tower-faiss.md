# ADR-001: Two-Tower Neural Network + FAISS for Candidate Generation

- **Status**: Accepted
- **Date**: 2026-11-28

## Context
Food delivery catalogs contain tens to hundreds of thousands of restaurants/dishes, while recommendation latency budgets in production are typically under 50–100 ms. A single joint neural network (e.g., Neural Collaborative Filtering / NCF) requires running a forward pass for every `(user, item)` pair at request time, which does not scale to large catalogs.

## Decision
Use a **Two-Tower (Dual Encoder)** neural network in PyTorch paired with **FAISS** (`IndexFlatIP`) for vector retrieval:
1. **User Tower** encodes `(user_id, avg_ticket, preferred_cuisine, hour_of_day, day_of_week)` into a 64-dim L2-normalized vector.
2. **Item Tower** encodes `(restaurant_id, cuisine, price_tier, rating, avg_delivery_min)` into a 64-dim L2-normalized vector.
3. **Training Objective**: In-batch softmax (contrastive / sampled softmax loss) maximizes inner-product similarity for observed `(user, restaurant)` order pairs while pushing apart in-batch negatives.
4. **Serving**: Precompute all item vectors offline into FAISS; at request time, compute one User Tower vector and query FAISS for Top-K nearest items.

## Consequences
- **Positive**: O(1) neural forward passes per request; directly mirrors real-world industry retrieval architectures (iFood, DoorDash, Uber Eats); naturally incorporates temporal context (`hour_of_day`, `day_of_week`).
- **Trade-off**: Late interaction (dot product only) cannot model fine-grained cross-features between a specific user and item. In v2, an optional Stage-2 **Ranking** model (MLP/DeepFM) can re-score the Top-50 FAISS candidates.
