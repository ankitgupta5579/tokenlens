# TokenLens

Prompt optimization studio that cuts LLM token costs and verifies meaning preservation.

## Features

- **Rule-Based Prompt Compression (`POST /v1/optimize`)**: Strips filler phrases, collapses whitespace, and drops duplicate sentences while preserving numbers, negations, and quoted text.
- **Model-Aware Token & Cost Savings (`GET /v1/models`)**: Supports `default` (gateway cheap/strong tier routing) as well as reference pricing and tokenizers for Gemini 2.5 Flash/Pro, GPT-4o / GPT-4o mini, and Claude 3.5 Haiku/Sonnet.
- **Token Waste Detector**: Counts filler phrases, duplicate sentences, and wasted tokens with exact removed items.
- **Heuristic Meaning Check**: Verifies numbers, negations (`not`/`no`/`never`/`n't`), constraints (`exactly`, `only`, `must`, `at most`, `at least`, `in N words`, `JSON`/`table`/`bullets`), and keyword retention (`safe` vs `review`).
- **Model Tier Router & Budget Guardian**: Routes long/reasoning prompts to `strong` and simple ones to `cheap`, warns when `budget_tokens` is exceeded, and can auto-redefine prompts under budget (`fit_budget: true`).
- **A/B Prompt Testing Lab (`POST /v1/compare`)**: Runs original vs optimized prompts side by side, scores Jaccard word-set overlap, and caches results in memory by prompt hash.
- **Multimodal & File Optimization (`POST /v1/optimize/files`)**: Estimates and optimizes tokens for uploaded photos, videos, audio, code, JSON, logs, and PDFs.
- **Adaptive Context Manager (`POST /v1/context/trim`)**: Compresses conversation history and keeps system + most relevant/recent turns within a `max_tokens` budget.
- **Session Analytics (`GET /v1/analytics`)**: Tracks aggregate token/cost savings and recent metadata-only optimization events (never storing raw prompts).
- **Built-in Test Frontend (`GET /`)**: Interactive single-page UI served directly by FastAPI to test all endpoints and sample prompts.

## Project Structure

```text
tokenlens/
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── app/
│   ├── main.py
│   ├── config.py
│   ├── schemas.py
│   ├── pipeline.py
│   ├── optimizer/
│   │   ├── budget.py
│   │   ├── compressor.py
│   │   ├── context.py
│   │   ├── meaning.py
│   │   ├── router.py
│   │   ├── tokens.py
│   │   └── waste.py
│   └── llm/
│       ├── base.py
│       ├── gemini.py
│       └── mock.py
├── ui/
│   └── index.html
├── samples/
│   └── prompts.json
└── tests/
    ├── test_compressor.py
    ├── test_meaning.py
    └── test_pipeline.py
```

## API Endpoints

- `GET /health` → `{"status": "ok"}`
- `POST /v1/optimize` → `{"prompt": str, "model": str = "default", "budget_tokens": int = 0, "fit_budget": bool = false}`
- `POST /v1/compare` → `{"prompt": str}`
- `POST /v1/optimize/files` → `multipart/form-data` with prompt + uploaded photos, videos, audio, code, or docs
- `POST /v1/context/trim` → `{"messages": [{"role": "system|user|assistant", "content": str}], "max_tokens": int, "model": str}`
- `GET /v1/analytics` → aggregate session token/cost savings
- `GET /v1/models` → selectable target models and reference pricing
- `GET /v1/samples` → 5 verbose demo prompts

## Setup & Run

```bash
cd tokenlens
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
# macOS/Linux:
# source .venv/bin/activate

pip install -r requirements.txt
copy .env.example .env   # or: cp .env.example .env
uvicorn app.main:app --reload
```

- Test UI: `http://localhost:8000/`
- Swagger Docs: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/health`

By default, `.env` uses `LLM_PROVIDER=mock` so everything runs offline with zero API quota usage. Set `LLM_PROVIDER=gemini` and `GEMINI_API_KEY=...` in `.env` when ready to test live Gemini calls.

## Tests & Linting

```bash
pytest
ruff check .
```

## Deploy to Render

1. Push this repo to GitHub (`render.yaml` is already included).
2. In [Render](https://render.com), click **New + → Web Service** (or **Blueprint**) and connect `ankitgupta5579/tokenlens`.
3. Render automatically uses:
   - **Build Command:** `pip install -r requirements.txt`
   - **Start Command:** `uvicorn app.main:app --host 0.0.0.0 --port $PORT`
   - **Health Check:** `/health`
4. Set `GEMINI_API_KEY` in the Render Environment tab (or set `LLM_PROVIDER=mock` to run without an API key).

## Honest Limits

- Meaning check is a deterministic rule-based heuristic, not true semantic embedding similarity.
- A/B answer similarity uses word-set overlap (Jaccard), which is approximate compared to embeddings or an LLM judge.
- Token counts use `tiktoken` (`cl100k_base` / `o200k_base`) and are approximate for non-OpenAI models and media files.
- Cost estimates depend on reference/configured per-1K prices.
