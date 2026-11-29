# Food RecSys: Trilha de Sistemas de Recomendacao (Under the Hood)

> Read this in [English](README.md).

O **Food RecSys** e o backend da trilha de **Sistemas de Recomendacao** dentro do laboratorio interativo [**Under the Hood**](https://github.com/ErickGCA/food-recsys-lab).

## O que voce aprende na pratica

Em vez de apenas ler diagramas estaticos sobre como motores de recomendacao modernos funcionam, voce pode rodar, inspecionar e experimentar um sistema completo de dois estagios localmente:

- **Retrieval + Ranking em Dois Estagios:** Uma rede neural **Two-Tower em PyTorch** (com In-Batch Softmax, normalizacao L2 e **correcao de popularidade LogQ**) integrada ao **FAISS**, geracao multi-source de candidatos (Two-Tower + Historico Pessoal) e um **Cross-Feature MLP Ranker** no Estagio 2.
- **Loop Real de Infraestrutura:** **PostgreSQL 16** (catalogo, pedidos e migracoes Alembic), **Redis 7** (feature store online com script Lua monotonico, degradacao graciosa em falhas e ingestao assincrona via Redis Streams com Dead Letter Queue) e **FastAPI** com metricas Prometheus.
- **Endpoints de Inspecao e Aprendizado:** Inspecione cada estagio do funil de recomendacao (`POST /inspect/funnel`), navegue pela evolucao dos embeddings 2D entre epocas de treino (`GET /inspect/epochs`), compare LogQ ligado vs. desligado (`GET /inspect/logq-ab`), limpe o cache Redis ao vivo (`DELETE /cache/users/{user_id}`) e dispare atualizacoes em tempo real via pedidos idempotentes (`POST /orders`).

Use o frontend interativo em React no repositorio [**`food-recsys-lab`**](https://github.com/ErickGCA/food-recsys-lab) para explorar esses endpoints visualmente com trilhas guiadas, Funnel X-Ray, Mapa de Embeddings 2D, Time Machine de treino e comparacao A/B de LogQ.

![Under the Hood - Funnel X-Ray](https://raw.githubusercontent.com/ErickGCA/food-recsys-lab/main/docs/assets/funnel-playground.png)

---

## Mapa da Documentacao

- [**Design Tecnico (`docs/design.md`)**](docs/design.md): Documento organizado por decisao arquitetural (problema, escolha, alternativas rejeitadas, custo, resultado medido, diagramas Mermaid e limitacoes).
- [**ADRs (`docs/adr/`)**](docs/adr/): Sete registros de decisao cobrindo Two-Tower + FAISS, Storage/Redis, Ranking de Estagio 2, Loop de Pedidos, Ingestao em Producao, Redis Streams e Rigor de ML Anti-Leakage.
- [**Log de Experimentos (`docs/milestones.md`)**](docs/milestones.md): Historico dos 13 estagios e benchmarks offline.
- [**Nota sobre o Dataset (`docs/dataset-mapping.md`)**](docs/dataset-mapping.md): Como o dataset publico Instacart (supermercado) e mapeado para o dominio de restaurantes e quais sao seus limites.
- [**Frontend Hub (`food-recsys-lab`)**](https://github.com/ErickGCA/food-recsys-lab): Laboratorio visual interativo e licoes guiadas.

---

## Como Rodar

### 1. Instalar dependencias (com `uv`)

```bash
uv sync
bash scripts/install-hooks.sh
```

### 2. Execucao local rapida (sem infraestrutura externa)

```bash
# Treinar Two-Tower + Stage-2 Ranker e exportar artifacts/
uv run python -m food_recsys.cli

# Subir a API FastAPI
uv run uvicorn food_recsys.api.main:app --reload
```

- **Swagger UI:** `http://localhost:8000/docs`
- **Metricas Prometheus:** `http://localhost:8000/metrics`
- **Laboratorio Visual:** Rode o [`food-recsys-lab`](https://github.com/ErickGCA/food-recsys-lab) em `http://localhost:5173` apontando para `http://localhost:8000`.

### 3. Stack completa com PostgreSQL 16 + Redis 7 (Podman / Docker)

```bash
cp .env.example .env
docker compose up -d
uv run alembic upgrade head
uv run python -m food_recsys.cli --seed-infra
USE_EXTERNAL_INFRA=1 uv run uvicorn food_recsys.api.main:app --reload
```

### 4. Dataset real do Instacart

```bash
mkdir -p data/raw/instacart
for f in departments.csv products.csv order_products__prior.csv order_products__train.csv orders.csv; do
  curl -sL "https://huggingface.co/datasets/attik/Instacart-Market-Basket-Analysis/resolve/main/$f" -o "data/raw/instacart/$f"
done

uv run python -m food_recsys.cli --dataset instacart --data-dir data/raw/instacart --seed-infra
DATASET_SOURCE=instacart USE_EXTERNAL_INFRA=1 uv run uvicorn food_recsys.api.main:app --reload
```

---

## Como Este Projeto e Construido

Este repositorio segue um **fluxo de engenharia AI-first**:

- **Agentes implementam; o mantenedor e dono da arquitetura, dos ADRs e da revisao.** Cada feature e correcao parte de criterios de aceitacao claros e decisoes arquiteturais registradas.
- **O harness faz parte do material didatico.** Confira [`AGENTS.md`](AGENTS.md), [`.agents/rules/`](.agents/rules/), [`.agents/skills/`](.agents/skills/), `scripts/check_test_presence.py` e [`.github/workflows/ci.yml`](.github/workflows/ci.yml) para ver como fronteiras hexagonais, TDD e gates automatizados funcionam na pratica.

## Quality Gates

```bash
uv run ruff check .
uv run ruff format --check .
uv run mypy src tests
uv run pytest --cov=food_recsys --cov-fail-under=85
```

## Licenca

- **Codigo:** [Licenca MIT](LICENSE)
- **Conteudo didatico e documentacao:** [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)
