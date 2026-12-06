# Agentic Multi-Model Financial Research & Backtesting Pipeline (FinResPi)

An enterprise-grade, institutional-tier multi-agent financial platform built in Python that automates fundamental research, multi-turn adversarial investment committee debates, hybrid vector-augmented RAG retrieval, quantitative backtesting, automated PDF tearsheet reports, live WebSocket streaming, and automated CI container testing.

Unlike standard LLM wrapper scripts, this platform orchestrates specialised autonomous agents powered by **Ollama** and **LangGraph** that actively debate investment theses over multiple self-correction rounds before passing validated positions into an institutional quantitative validation layer, a high-performance **FastAPI** microservice, persistent database logging, and an event-driven quantitative backtesting loop.

---

## What This Project Was For

This project was engineered to bridge the gap between qualitative AI reasoning and rigorous institutional quantitative finance, featuring robust support for isolated, air-gapped server environments:

* **Multi-Turn Autonomous Investment Committee Simulation:** Simulating a hedge fund where a Macro Analyst, Bullish Researcher, and Bearish Devil's Advocate debate market theses through iterative refinement rounds.
* **Institutional Quantitative Validation Layer:** Programmatically gating trade approvals using advanced statistical metrics via `StrategyRobustnessChecker` (Probabilistic Sharpe Ratio, Deflated Sharpe Ratio, Monte Carlo permutation testing, In/Out-of-Sample stability, and bear market regime consistency).
* **Hybrid Search RAG & SEC Filing Retrieval:** Combining sparse keyword search (`rank_bm25` for exact tickers, CUSIPs, and GAAP accounting terms) with dense vector search (ChromaDB) via Reciprocal Rank Fusion (RRF) to ensure filings are queried with maximum precision.
* **Automated RAG Evaluation Suite (`evals/`):** Dedicated benchmarking scripts measuring retrieval precision, context recall, and query latency to enforce strict production reliability.
* **Modern Portfolio Theory (MPT) Optimisation:** Computing optimal asset weights across multi-asset universes using Mean-Variance optimisation via `cvxpy`.
* **Institutional Risk Governance:** Calculating Sharpe Ratio, Sortino Ratio, Calmar Ratio, Maximum Drawdown, 95% Daily Value at Risk (VaR), Conditional Value at Risk (CVaR), and automated quantitative guardrail overrides.
* **Standalone Quantitative Evaluation Script:** Rapid local verification and risk profiling on real historical market data via `evaluate_strategy.py`.
* **Automated PDF Tearsheet Reports:** Instantly generating and downloading publication-ready PDF reports containing full agent verdicts and quantitative backtest metrics.
* **Live WebSocket Streaming:** Broadcasting real-time agent deliberations and progress states directly to clients.
* **Persistent Auditing & Webhooks:** Storing every analysis run and debate transcript in a SQLAlchemy database and dispatching real-time trade signals to webhooks.
* **Automated CI & Local VM Deployment:** Fully containerised microservices integrated with GitHub Actions CI testing, while deployment runs locally inside your air-gapped Multipass VM via `deploy.sh`.

---

## Detailed System Architecture & Data Flow

```text
┌─────────────────┐       HTTP JSON / WebSocket   ┌──────────────────────┐
│ Streamlit UI    │ ────────────────────────────> │ FastAPI Backend      │
│ (:8501)         │ <──────────────────────────── │ (:8001/analyze)      │
└─────────────────┘       Metrics & Reports       └──────────────────────┘
                                                             │
                                                             ▼
                                                  ┌──────────────────────┐
                                                  │ LangGraph Workflow   │
                                                  │ (Multi-Turn Debate)  │
                                                  └──────────────────────┘
                                                             │
                                                             ▼
                                                  ┌──────────────────────┐
                                                  │ Hybrid Search RAG    │
                                                  │ (BM25 + ChromaDB RRF)│
                                                  └──────────────────────┘
                                                             │
                                                             ▼
                                                  ┌──────────────────────┐
                                                  │ Quant Backtester     │
                                                  │ (MPT + VaR/CVaR)     │
                                                  └──────────────────────┘
                                                             │
                                                             ▼
                                                  ┌──────────────────────┐
                                                  │ Quantitative Checker │
                                                  │ (PSR, DSR & Regimes) │
                                                  └──────────────────────┘
                                                             │
                                                             ▼
                                                  ┌──────────────────────┐
                                                  │ SQLAlchemy Database  │
                                                  │ (Persistent Audit)   │
                                                  └──────────────────────┘


```

---

## Agent Pipeline Breakdown

1. **Macro Data Analyst (`src/agents/graph.py`):** Ingests macroeconomic indicators and market rate summaries via Ollama to establish baseline context.
2. **Bullish Researcher (`src/agents/graph.py`):** Constructs aggressive buy theses backed by earnings growth, market momentum, and hybrid RAG document snippets.
3. **Bearish Devil's Advocate (`src/agents/graph.py`):** Proactively stress-tests the bullish thesis against valuation multiples, macro headwinds, and black-swan risk factors.
4. **Risk Manager & Quantitative Gatekeeper (`src/agents/graph.py`):** Acts as the final gatekeeper combining qualitative critique with a rigorous **institutional validation layer** (`StrategyRobustnessChecker`). Computes Probabilistic Sharpe Ratio (PSR), Deflated Sharpe Ratio (DSR), Monte Carlo permutation p-values, and regime consistency checks, automatically triggering hard guardrail overrides (`NEUTRAL` stance, 0.0% position size) if statistical robustness fails.
5. **Backtesting Engine & MPT (`src/backtest/engine.py`):** Executes historical equity curve simulations over Pandas DataFrames to compute Sharpe, Sortino, Calmar ratios, VaR, CVaR, and hit rates based on agent stances (`LONG` / `SHORT`) and position sizes.

---

## Comprehensive Project Repository Structure

```text
financial_research_pipeline/
├── .github/
│   └── workflows/              # CI workflow for automated testing (pytest)
├── evals/                      # RAG evaluation benchmarks and telemetry suites
│   └── evaluate_rag.py         # Automated benchmark measuring retrieval recall & latency
├── src/
│   ├── agents/                 # LangGraph state graph and node definitions
│   │   ├── __init__.py
│   │   ├── graph.py            # LangGraph workflow compilation & quantitative guardrails
│   │   └── state.py            # Pydantic schemas and AgentState definition
│   ├── backtest/               # Event-driven backtesting engine & robustness metrics
│   │   ├── __init__.py
│   │   ├── engine.py           # Pandas-based backtester & advanced risk metrics
│   │   └── robustness.py       # Standalone statistical validation module (PSR/DSR)
│   ├── utils/                  # Logging, telemetry, database, RAG, and report utilities
│   │   ├── __init__.py
│   │   ├── alerts.py           # Webhook notification dispatcher
│   │   ├── database.py         # SQLAlchemy ORM models & audit logging
│   │   ├── hybrid_search.py    # BM25 sparse keyword + ChromaDB dense vector RRF retriever
│   │   ├── logger.py           # Centralised logging configuration
│   │   ├── market_data.py      # Historical price data fetcher (yfinance)
│   │   ├── pdf_generator.py    # ReportLab PDF investment report generator
│   │   ├── portfolio_optimizer.py # MPT & Mean-Variance asset weight optimisation
│   │   ├── rag.py              # ChromaDB vector store wrapper supporting hybrid search
│   │   └── sec_scraper.py      # Automated SEC EDGAR Form 4 / 10-Q scraper
│   ├── api.py                  # FastAPI backend service endpoints (/analyze, /download-pdf, /audit-logs, /ws/analysis/{ticker})
│   └── app.py                  # Streamlit frontend interactive dashboard
├── wheelhouse/                 # Pre-cached Python 3.11 wheels for 100% offline pip installation
├── tests/                      # Automated test suite (11 passing tests, ~85% coverage)
│   ├── test_agent.py           # Agent unit tests
│   ├── test_backtest.py        # Backtest engine tests
│   └── test_pipeline.py        # Pipeline integration and guardrail override tests
├── seed_db.py                  # Utility script to populate vector store with test SEC filings
├── evaluate_strategy.py        # Standalone quantitative evaluation script for real historical data
├── .env                        # Environment configuration (OLLAMA_MODEL / local settings)
├── .gitignore                  # Git ignore rules (.venv/, wheelhouse/, actions-runner/, __pycache__)
├── Dockerfile.backend          # Backend container build configuration (offline wheelhouse support)
├── Dockerfile.frontend         # Frontend container build configuration (offline wheelhouse support)
├── docker-compose.yml          # Multi-container orchestration specification
├── deploy.sh                   # Automated local deployment script for target VM
├── requirements.txt            # Pinned Python dependencies (including rank_bm25, scipy, pytest-cov)
└── README.md                   # Comprehensive project documentation


```

---

## Tech Stack & Core Libraries

* **Orchestration:** LangGraph (Multi-turn stateful agent graphs & memory checkpointing)
* **LLM Provider:** LangChain Ollama (`ChatOllama` / Local LLM)
* **Backend API:** FastAPI & Uvicorn (REST & WebSockets)
* **Frontend UI:** Streamlit & Plotly
* **Vector Store & Hybrid Search:** ChromaDB, `rank_bm25` (Reciprocal Rank Fusion) & SEC EDGAR Scraper
* **Evaluation Frameworks:** Custom automated RAG latency and recall test suites (`evals/`)
* **Portfolio Optimisation:** CVXPY (Modern Portfolio Theory & Efficient Frontier)
* **Quantitative Validation:** SciPy (`norm`, `skew`, `kurtosis`), NumPy, Pandas
* **PDF Generation:** ReportLab
* **Quant & Data Processing:** Pandas, NumPy (`1.26.4`), yfinance
* **Persistence:** SQLAlchemy & SQLite/PostgreSQL
* **Containerization & CI:** Docker, Docker Compose, GitHub Actions (`pytest-cov` CI suite)
* **License:** Open-source MIT License

---

## Quick Start & Deployment Guide

### Option A: Containerised Deployment (Recommended for Production)

1. **Set Up Environment Variables**
Create a `.env` file in the root directory of your project and configure your local Ollama connection (plus optional webhook URL):

```env
OLLAMA_MODEL=llama3
ALERT_WEBHOOK_URL=[https://hooks.slack.com/services/your/webhook/here](https://hooks.slack.com/services/your/webhook/here)


```

2. **Launch Containers with Docker Compose**
Spin up the application containers on your host or Multipass VM:

```bash
docker compose up --build -d


```

3. **Automated VM Deployment Script**
For manual deployments or air-gapped offline environments, execute the deployment script:

```bash
./deploy.sh


```

---

### Option B: Manual Local Execution (Without Docker)

If you prefer running the services natively inside your local Python virtual environment for development, debugging, or standalone testing:

1. **Activate your virtual environment:**

```bash
source .venv/bin/activate


```

2. **Seed the Vector Database with Sample SEC Filings:**

```bash
python seed_db.py


```

3. **Start the FastAPI Backend Server:**

```bash
uvicorn src.api:app --reload --port 8001


```

4. **Verify Backend Health & Test Analysis via `curl`:**
Open a separate terminal window and check the health probe:

```bash
curl http://localhost:8001/health


```

Trigger a full multi-agent research and quantitative validation workflow:

```bash
curl -X 'POST' \
  'http://localhost:8001/analyze' \
  -H 'accept: application/json' \
  -H 'Content-Type: application/json' \
  -d '{
  "ticker": "AAPL",
  "initial_capital": 100000,
  "period": "1y"
}'


```

5. **Start the Streamlit Interactive Dashboard:**
In another terminal tab (with `.venv` active), launch the UI:

```bash
streamlit run src/app.py


```

---

## Standalone Quantitative Strategy & RAG Evaluation

### 1. RAG Retrieval & Latency Evaluation (`evaluate_rag.py`)

To run automated benchmarks verifying retrieval accuracy, keyword recall, and round-trip query latencies against your vector store:

```bash
python evaluate_rag.py


```

### 2. Standalone Quantitative Strategy Evaluation (`evaluate_strategy.py`)

> **Developer Note:** You don't need `evaluate_strategy.py` for the app to function—your users will use Streamlit and FastAPI. However, keeping it in your repository gives you (the developer) a lightweight scalpel to inspect, debug, and benchmark the quantitative engine in isolation whenever you need to.

You can benchmark risk metrics directly on real historical market data using this standalone utility:

#### Interactive Mode (Default)

Running the script without any arguments will dynamically prompt you in the terminal to enter any target stock symbol of your choice:

```bash
python evaluate_strategy.py


```

#### Command-Line Flag Mode

You can also bypass the prompt by supplying arguments directly:

```bash
python evaluate_strategy.py --ticker NVDA --period 1y --stance LONG --capital 100000


```

**CLI Options:**

* `--ticker`: Stock symbol to evaluate (defaults to interactive prompt if omitted)
* `--period`: Historical data timeframe, e.g., `6mo`, `1y`, `2y` (default: `1y`)
* `--stance`: Trading position stance, either `LONG` or `SHORT` (default: `LONG`)
* `--capital`: Initial portfolio capital amount in USD (default: `100000.0`)

---

## Running the Automated Test Suite

To verify system integrity, run pytest with full coverage reporting across all modules:

```bash
pytest --cov=src --cov-report=term-missing -v


```

---

## Access the Services

* **Streamlit Interactive Dashboard:** `http://localhost:8501`
* **FastAPI Interactive Documentation (Swagger UI):** `http://localhost:8001/docs`
* **Health Check Endpoint:** `http://localhost:8001/health`
* **Audit Logs Endpoint:** `http://localhost:8001/audit-logs`

---

## API Endpoints Reference

| Endpoint | Method | Payload / Params | Description |
| --- | --- | --- | --- |
| `/` | `GET` | None | Welcome message and documentation link. |
| `/health` | `GET` | None | Health check probe for container monitoring. |
| `/audit-logs` | `GET` | None | Retrieves persistent SQLAlchemy session audit logs and past trade metrics. |
| `/analyze` | `POST` | `{"ticker": "AAPL", "initial_capital": 100000, "period": "1mo"}` | Executes multi-turn agent debate, hybrid RAG lookup, MPT weights, quantitative validation metrics, backtest, and logs audit data. |
| `/download-pdf` | `POST` | `{"ticker": "AAPL", "initial_capital": 100000, "period": "1mo"}` | Generates and streams an institutional PDF investment committee tearsheet report. |
| `/ws/analysis/{ticker}` | `WebSocket` | Ticker path parameter | Streams real-time agent deliberations and session milestones live to clients. |

---

## License

Distributed under the **MIT License**. See the repository for more details.

