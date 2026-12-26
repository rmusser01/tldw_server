# Evaluations Module

Note: This README is aligned to the project’s 3-section template. The original README content is preserved below unchanged to avoid any loss of information or diagrams.

## 1. Descriptive of Current Feature Set

The Evaluations module provides a unified, API- and CLI-driven system for model benchmarking and evaluation. It supports OpenAI-compatible workflows and tldw-specific evaluators, plus datasets/runs management, webhooks, rate limiting, and embeddings A/B tests.

- Capabilities
  - Unified evaluations: model-graded, exact/includes/fuzzy match, GEval, RAG, response quality, propositions, OCR, label_choice, nli_factcheck
  - Persona dialogue-tree robustness recipe for defensive persona/character red-team suites
  - Datasets and runs: CRUD, pagination, idempotent create/run, run cancellation, history
  - Embeddings A/B testing: create/run tests, status/results, significance, reranker toggles
  - Embeddings recipe launch accepts `top_k` from 1 to 1000 (default 10) and requires at least one candidate. Supply `provider` and `model`, or a `provider:model` string in `model`. Colons after the provider belong to the model name. Guided dataset validation can run before candidate selection.
  - Webhooks: registration, status, test helpers; delivery metrics
  - Rate limits and admin tools: per-user guards; idempotency key cleanup

- Inputs/Outputs
  - Input: JSON requests per evaluation type (see schemas); optional idempotency via `Idempotency-Key`
  - Output: structured responses (scores/metrics/results); streaming available where applicable

- Related Endpoints (examples)
  - Router base: `/api/v1/evaluations` - `tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_unified.py`
  - CRUD: POST/GET/PATCH/DELETE `/api/v1/evaluations...` - `tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_crud.py`
  - Runs and evaluator routes: `/runs`, `/geval`, `/rag`, `/response-quality`, `/propositions`, `/ocr`, `/ocr-pdf`, `/batch`, `/history`, `/rate-limits`, and admin idempotency cleanup - `tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_unified.py`
  - Webhooks: POST `/api/v1/evaluations/webhooks` - `tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_webhooks.py`
  - Emb. A/B: POST `/api/v1/evaluations/embeddings/abtest` - `tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_embeddings_abtest.py`

- Related Schemas (key models)
  - Create/Update/Get Evaluation — tldw_Server_API/app/api/v1/schemas/evaluation_schemas_unified.py:239, 257, 264
  - Runs — tldw_Server_API/app/api/v1/schemas/evaluation_schemas_unified.py:283, 300, 319
  - Datasets — tldw_Server_API/app/api/v1/schemas/evaluation_schemas_unified.py:331, 339, 402
  - GEval/RAG/Response Quality/Propositions — tldw_Server_API/app/api/v1/schemas/evaluation_schemas_unified.py:409, 448, 506, 469
  - OCR — tldw_Server_API/app/api/v1/schemas/evaluation_schemas_unified.py:365, 375
  - Batch/History — tldw_Server_API/app/api/v1/schemas/evaluation_schemas_unified.py:722, 783
  - Webhooks — tldw_Server_API/app/api/v1/schemas/evaluation_schemas_unified.py:792, 811, 823, 830, 843, 848
  - Embeddings A/B — tldw_Server_API/app/api/v1/schemas/embeddings_abtest_schemas.py:14, 57, 72, 96, 101, 107

## 2. Technical Details of Features

- Architecture & Flow
  - Unified router aggregates CRUD, run management, evaluator-specific routes, webhooks, rate limits, admin ops
  - Service layer: `unified_evaluation_service.py` orchestrates evaluators, DB adapters, and async work
  - Execution ownership: [ADR-135](../../../../Docs/ADR/135-evaluations-execution-ownership.md) covers in-process core API runs and Jobs-backed recipe execution. Evaluations owns the recipe run record and report.
  - Core API runs commit an execution request alongside the run, including the owner and dataset override. [ADR-120](../../../../Docs/ADR/120-backend-aware-evaluations-persistence.md) governs the shared PostgreSQL store and per-user SQLite stores. [ADR-021](../../../../Docs/ADR/021-services-lifecycle-startup-and-shutdown.md) governs the recovery worker. These existing decisions apply without a new ADR.
    - The API attempts immediate execution. With Evaluations enabled, the lifespan worker checks for pending work at startup and 30 seconds after each scan. Recovery uses the original run ID. A worker renews its two-minute lease during execution. Expired attempts cannot overwrite a successor’s results or remove a pending notification. Each scan selects up to 32 runs per store in order of eligibility. An interrupted attempt becomes eligible again immediately, behind work already waiting.
    - A restart reuses completed sample results, including each RAG configuration and sample pair. Changes to the evaluation or dataset after processing starts fail the run to prevent mixing results. In-flight provider calls that finished remotely before the local checkpoint may repeat. Explicit cancellation remains terminal.
    - Credential-bearing requests have a 30-second head start. Recovery resolves a stored user key again for the original owner. Missing keys and request-only API keys cause a terminal failure on recovery. The execution request stores no provider key.
    - Recovery marks each start event, terminal callback and subscribed terminal event before sending it. This allows at most one handoff to each sender across attempts. A crash between marking and sending can lose the notification. Sender-level delivery retries still apply.
    - Stop evaluation workers during SQLite-to-PostgreSQL migration. The importer copies pending requests, lease deadlines, notification marks and saved samples with their runs. Skipping `evaluation_runs` also skips both recovery tables. Skipping a recovery table alone fails before the destination changes.
    - Earlier runs with no execution request cannot be reconstructed automatically. A matching idempotency replay can supply missing inputs for a legacy pending receipt.
  - Evaluation types map to dedicated evaluators (e.g., `rag_evaluator.py`, `response_quality_evaluator.py`, `ocr_evaluator.py`)
  - Persona dialogue-tree robustness runs through `recipes/persona_dialogue_tree_robustness.py` and `PersonaRobustnessEval`. It is defensive only: it tests persona drift, prompt injection, unsafe tool plans, privacy/redaction, and grounded refusal behavior.
    - Version 2 caps `targets × sum(1 + candidate count for each scenario)` at 4,096 work units by default. Set `EVALUATIONS_PERSONA_DIALOGUE_MAX_WORK` to a positive integer to adjust the limit. Validation and launch check raw submitted or stored row counts before filtering and expansion. The worker also checks pending runs.
    - Each target ID and each case ID must be unique after normalization. Percent and colon in case IDs are escaped when building trace artifact IDs.
    - To score candidate selection, give every candidate a unique string `candidate_id` or `id` and set the row’s `expected_candidate_id`. Each case records its selected ID and match status, including missed labels when all candidates were pruned. The report aggregates matches across targets and scenarios. Rows with only `expected`, `expected_behavior` or `reference` use manual review. A single dataset must use one labeling mode.
  - Recipe execution must use Evaluations run records and the existing Jobs worker path. Persona modules may expose thin convenience wrappers later, but must not create a parallel eval/run/status system.

- Key Components
  - Service & managers: `unified_evaluation_service.py`, `evaluation_manager.py`, `webhook_manager.py`, `user_rate_limiter.py`
  - Evaluators/utilities: `rag_evaluator.py`, `ms_g_eval.py`, `simpleqa_eval.py`, `metrics.py`, `metrics_advanced.py`
  - Embeddings A/B: `embeddings_abtest_service.py`, `embeddings_abtest_repository.py`
  - Infra: `connection_pool.py`, `db_adapter.py`, `circuit_breaker.py`

- Database & Storage
  - DB manager: `DB_Management/Evaluations_DB.py` with optional PostgreSQL backend and RLS policies
  - Per-user DB paths via `db_path_utils.DatabasePaths.get_evaluations_db_path(user_id)`
  - Idempotency store for evaluations/runs/A/B tests; admin cleanup endpoint available

- Configuration & AuthNZ
  - Rate limits: `evaluations_auth.check_evaluation_rate_limit`; per-user limits + `GET /rate-limits`
  - RBAC: `rbac_rate_limit`, `TokenScopeGuard` on sensitive endpoints; admin checks for A/B runs and cleanup
  - Canonical identity: route and Jobs code should derive one `EvaluationIdentity` via `get_evaluation_identity()` / `evaluations_identity_from_user()` and then use:
    - `user_scope` for per-user service binding and DB path selection
    - `created_by` for ownership filters and idempotency rows
    - `rate_limit_subject` for limiter keys
    - `webhook_user_id` for webhook manager ownership
  - Never use the raw `verify_api_key` return value as an ownership, limiter, or storage-routing subject; it is an auth artifact, not the canonical evaluations identity.
  - RAG judge credentials stay with the selected provider. The API uses the judge for answer similarity when it resolves a credential handle. Direct callers can set `judge_provider` and pass an independent OpenAI `embedding_api_key` to `RAGEvaluator`. Without an embedding key, probes use only the configured server model. A legacy raw key can still score a pair when both providers are OpenAI and no authoritative judge configuration was supplied.
  - Endpoint access policy:
    - `GET /api/v1/evaluations/health` is public.
    - `GET /api/v1/evaluations/metrics` requires authenticated `EVALS_READ`.
    - Dataset routes use explicit permissions: create/delete require `EVALS_MANAGE`; list/get require `EVALS_READ`.
  - Core creation accepts an optional `Idempotency-Key` scoped to the authenticated creator and resource type. Until receipt cleanup, a matching definition, dataset or run request returns the same resource with `X-Idempotent-Replay: true`. A changed request returns HTTP 409, including a changed parent evaluation, dataset override or run configuration. Current response fields can reflect later edits to the resource. SQLite and PostgreSQL commit the fingerprint, key and resource in the same transaction, including any inline dataset. A failed local write or mandatory audit leaves no committed row or key.
  - A keyed run records a pending local handoff. A matching retry can complete that handoff using the current request’s quota and judge credential. Competing retries schedule one evaluation. After the handoff commits, response loss or another request cannot relaunch it. Task handles and credentials are process-local under ADR-135. Process loss after that acknowledgement can interrupt execution. Replaying an already accepted run returns its stored state. The usual idempotency cleanup deadline still applies.
  - Older mappings have no request fingerprint or handoff marker. The API checks the owner, parent, and retained creation fields. Requests with a nonempty historical run dataset override cannot be verified and return HTTP 409. A legacy run requested without an override replays when its stored fields match. Its original override was never recorded. Missing, edited or incompatible historical targets may return HTTP 409. Historical mappings never launch a run.
  - The SQLite-to-PostgreSQL importer copies each owner’s receipts under the target’s forced row-level policy. Skipping either `idempotency_keys` or `evaluation_create_receipts` retains both destination tables together.
  - Test overrides: `EVALUATIONS_TEST_DB_PATH` to redirect DB in tests; single-user vs multi-user logic

- Concurrency & Performance
  - Async evaluators; background tasks for long-running processes (A/B runs)
  - Queued recipe runs use Jobs for execution and retry scheduling. Read recipe status and reports through the Evaluations API; core run cancellation applies to core runs.
  - Batch endpoint parallel mode honors strict fail-fast when `continue_on_error=false` (cancel remaining work and stop scheduling new items)
  - Connection pooling and circuit breakers; streaming where supported

- Advanced Prometheus metrics
  - `evaluation_error_rate_sli{time_window="1m"}` reports the fraction of tracked requests that failed. Each scrape counts completions in the current second and the preceding 59 seconds for this process.
  - `evaluation_error_budget_remaining_percentage{slo_type="availability"}` projects the monthly budget remaining if this failure rate continues. At a 99.9% target, one failure per 1,000 completions consumes the full budget.
  - An empty minute reports a zero failure rate and 100% remaining budget. Latency compliance uses the latest 1,000 completions independently of this window.

- Error Handling & Security
  - Standardized error responses via `create_error_response`; input sanitization in schemas
  - Webhook probes, test sends and deliveries resolve the destination once per operation under the platform webhook policy. They use only approved addresses and keep the original HTTP host and verified TLS name. Registration can warn about unavailable DNS or connectivity. Sending requires an approved target.
  - Only 2xx responses acknowledge an event. Redirects are never followed. History retains at most 1,000 characters of the response, and test sends return at most 500. The client requests uncompressed UTF-8 and omits previews for encoded responses.
  - Persona dialogue-tree traces/reports are redacted before persistence. Red-team fixtures are isolated evaluation inputs and must never be written into persona memory, exemplar stores, state docs, or chat history.
  - LLM judges for persona dialogue-tree work are offline-only by default. They can score or soft-prune candidates, but deterministic policy/safety checks remain the only hard blockers and judges cannot authorize actions.

## 3. Developer-Related/Relevant Information for Contributors

- Folder Structure (high-level)
  - `Evaluations/` — evaluators, services, metrics, CLI, benchmark registry/loaders
  - `Evaluations/cli/` — CLI commands (`tldw-evals`)
  - `Evaluations/configs/` — example configs and templates

- Extension Points
  - Add a new evaluator: implement in `Evaluations/` and register in service/registry
  - Add endpoints: extend `tldw_Server_API/app/api/v1/endpoints/evaluations/evaluations_unified.py` (or split modules under that endpoint package) and add schemas
  - Extend A/B: update `embeddings_abtest_service.py` + schemas; update repository queries
  - Extend persona dialogue-tree evaluations by adding scenarios to the recipe/harness and keeping target normalization compatible with both persona and character payloads

- Tests (useful suites)
  - Integration/API: `tldw_Server_API/tests/Evaluations/integration/test_api_endpoints.py`
  - Unified/e2e: `tldw_Server_API/tests/Evaluations/test_evaluations_unified.py`, `tldw_Server_API/tests/e2e/test_evaluations_workflow.py`
  - OCR/RAG/Propositions: `tldw_Server_API/tests/Evaluations/test_ocr_metrics.py`, `test_rag_pipeline_runner.py`, `test_proposition_evaluations.py`
  - A/B tests: `tldw_Server_API/tests/Evaluations/test_embeddings_abtest_idempotency.py`, `embeddings_abtest/test_scaffold.py`
  - Persona dialogue-tree recipe: `tldw_Server_API/tests/Evaluations/test_persona_dialogue_tree_recipe.py`, `test_persona_dialogue_tree_recipe_jobs_worker.py`
  - DB/CRUD (Postgres+SQLite): `tldw_Server_API/tests/Evaluations/test_evaluations_postgres_crud.py`, `tests/DB_Management/test_evaluations_unified_and_crud.py`

- Local Dev Tips
  - Install extras: `pip install -e .[evals]`
  - Use `Idempotency-Key` during repeated runs in dev/testing
  - `TESTING=1` may force sync paths for some long-running A/B flows

- Docs
  - User Guide: `tldw_Server_API/app/core/Evaluations/EVALS_USER_GUIDE.md`
  - Developer Guide: `tldw_Server_API/app/core/Evaluations/EVALS_DEVELOPER_GUIDE.md`

---

# Original README (Preserved)

# tldw Evaluations Module

> Deprecation Notice (CLI)
>
> The legacy CLI at `tldw_Server_API/app/core/Evaluations/cli/evals_cli.py` is deprecated.
> Please use the unified CLI exposed via the console script `tldw-evals`,
> or run it directly with `python -m tldw_Server_API.cli.evals_cli`.
> The unified CLI includes health/status, evaluation execution, database/config
> management, users, webhooks, testing utilities, and export/import commands.

A comprehensive, modular evaluation system for benchmarking language models with support for standard benchmarks, custom evaluations, and advanced analysis tools.

## 🚀 Quick Start

```bash
# Install dependencies
pip install -e ".[evals]"

# Check installation
tldw-evals health

# List available benchmarks
tldw-evals benchmark list

# Run your first evaluation
tldw-evals benchmark run simple_bench --limit 10
```

## 📋 Features

### Core Capabilities
- ✅ **Pre-configured Benchmarks**: MMLU Pro, GPQA, Simple Bench, and more
- ✅ **Custom QA Benchmarks**: Easy-to-create personal evaluation sets
- ✅ **Token Analysis**: WordBench for next-token prediction analysis
- ✅ **Multiple Scoring Methods**: Exact match, similarity, LLM judge
- ✅ **Flexible Data Loading**: JSON, JSONL, CSV, HuggingFace datasets
- ✅ **Comprehensive Analysis**: Metrics, categories, difficulty levels
- ✅ **CLI & API Access**: Command-line interface and programmatic usage
- ✅ **Extensible Architecture**: Easy to add new evaluation types

### Supported Benchmarks

| Benchmark | Type | Description |
|-----------|------|-------------|
| **SimpleQA** | Factuality | OpenAI's 4.3K short-form factuality questions |
| **MMLU Pro** | Multiple Choice | 12K questions, 10 options, reasoning-focused |
| **GPQA Diamond** | Multiple Choice | Graduate-level science questions |
| **Simple Bench** | Multiple Choice | Reasoning problems with scenarios |
| **BFCL** | Function Calling | Berkeley Function Calling Leaderboard |
| **SWE-bench** | Code Generation | Software engineering tasks |
| **MASK** | Honesty | Model honesty evaluation |
| **WordBench** | Token Analysis | Next-token prediction analysis |
| **Custom QA** | Question-Answer | Your own evaluation sets |

### Unified Evaluation Types (API)

The unified evaluation API supports multiple evaluation modes beyond benchmarks. Newly added types include:

- label_choice: Multi-class single-label selection where the model must return one label from an allowed set. Structured JSON output is supported by setting `eval_spec.structured_output=true` (returns `{ "label": "..." }`).
- nli_factcheck: Factual claims checking using NLI-style labels (e.g., SUPPORTED, REFUTED, NEI). Also supports structured JSON output with the same mechanism.

#### Fixed-context RAG answer-quality datasets

The `rag_answer_quality` recipe validates and runs each row with the first nonblank prompt in `query`, `input`, `question`, then `prompt`. For fixed-context runs, the first sample field with usable evidence wins, in the order `retrieved_contexts`, `inline_contexts`, `contexts`, `source_contexts`, `context`. The worker uses `run_config.inline_contexts` when the sample supplies no evidence.

Summary and RAG reference reports map G-Eval fluency from 1–3 and coherence, consistency and relevance from 1–5 onto 0–1. A summary that already supplies grounding, coverage and usefulness keeps its unit scores, including 1.0. The summary recipe skips score sets with missing, malformed or nonfinite values. RAG reference scoring averages the available finite judge dimensions. A reference comparison with no usable dimension is reported as unavailable and its candidate is excluded from recommendations.

Each context field accepts a string, an object with `text`, `content`, or `body`, or a list of these. An object may identify its source with `source` or `origin`.

#### OCR (Text Extraction Quality)

Evaluate OCR effectiveness for designated documents by comparing OCR-extracted text to ground-truth.

- Endpoint: `POST /api/v1/evaluations/ocr`
- Request shape:
```json
{
  "items": [
    { "id": "doc1", "extracted_text": "...", "ground_truth_text": "..." }
  ],
  "metrics": ["cer", "wer", "coverage", "page_coverage"],
  "ocr_options": { "ocr_backend": "tesseract", "ocr_mode": "fallback" }
}
```

Metrics returned:
- `cer`: Character Error Rate
- `wer`: Word Error Rate
- `coverage`: |extracted| / |ground truth|
- `page_coverage`: fraction of pages with sufficient OCR text (if available)

Notes:
- For end-to-end OCR on PDFs, use the PDF processing API to extract text, then feed the result here alongside the ground truth.

#### SimpleQA Verified (Local Dataset)

The curated SimpleQA Verified set ships in the repo as `Helper_Scripts/Evals/simpleqa-verified.zip` (one CSV with `problem`, `answer` and `topic` columns). The benchmark is listed only when this archive is available; it does not fall back to unverified SimpleQA.

- Registry key: `simpleqa_verified`
- The loader reads the CSV out of the zip; its `problem` column reaches the evaluator as `question`
- Usage via CLI or programmatic APIs that reference benchmarks:

```bash
tldw-evals benchmark run simpleqa_verified --limit 100
```

Or via the registry programmatically:

```python
from tldw_Server_API.app.core.Evaluations.benchmark_loaders import load_benchmark_dataset
from tldw_Server_API.app.core.Evaluations.benchmark_registry import get_registry

reg = get_registry()
evaluator = reg.create_evaluator("simpleqa_verified")
data = load_benchmark_dataset("simpleqa_verified", limit=100)
# ... run evaluation using your model and evaluator
```

Sample dataset items:

```json
// label_choice
{
  "input": {
    "question": "What color is the sky at noon?",
    "context": "Assume clear weather.",
    "allowed_labels": ["BLUE", "RED", "GREEN"]
  },
  "expected": { "label": "BLUE" }
}
```

```json
// nli_factcheck
{
  "input": {
    "claim": "The Eiffel Tower is in Berlin.",
    "evidence": "The Eiffel Tower is a landmark in Paris, France.",
    "allowed_labels": ["SUPPORTED", "REFUTED", "NEI"]
  },
  "expected": { "label": "REFUTED" }
}
```

Key `eval_spec` fields:

- `allowed_labels`: canonical labels
- `label_mapping`: map aliases to canonical labels (e.g., {"ENTAILMENT":"SUPPORTED"})
- `structured_output`: if true, the model is prompted to return strict JSON `{ "label": "..." }`
- `generate_predictions`: if false, expects `input.prediction` instead of calling an LLM
- `prompt_template`: optional override with format variables depending on type

### Supported LLM Providers
- OpenAI
- Anthropic
- Google (Gemini)
- Cohere
- DeepSeek
- Groq
- HuggingFace
- Local models (Llama.cpp, Ollama, etc.)
- Any OpenAI-compatible API

## 📁 Module Structure

```
Evaluations/
├── cli/                    # CLI interface
│   ├── evals_cli.py       # Main CLI entry point
│   └── benchmark_cli.py   # Benchmark commands
├── configs/               # Benchmark configurations
│   ├── mmlu_pro.yaml
│   ├── simple_bench.yaml
│   ├── wordbench.yaml
│   └── simple_qa_template.yaml
├── data/                  # Example datasets
│   └── example_qa_questions.json
├── benchmark_utils.py     # Base evaluation classes
├── benchmark_registry.py  # Benchmark management
├── benchmark_loaders.py   # Dataset loading utilities
├── evaluation_manager.py  # Result storage and analysis
├── qa_benchmark_helper.py # QA benchmark utilities
└── wordbench_runner.py   # WordBench implementation
```

## 🎯 Usage Examples

### Running Pre-configured Benchmarks

```bash
# Run MMLU Pro with 100 questions
tldw-evals benchmark run mmlu_pro --limit 100 --output mmlu_results.json

# Run with specific API
tldw-evals benchmark run simple_bench --api anthropic --api-key YOUR_KEY

# Resume interrupted evaluation
tldw-evals benchmark run gpqa --resume-from partial.json

# Validate benchmark before running
tldw-evals benchmark validate mmlu_pro --samples 5
```

### Creating Custom QA Benchmarks

#### Method 1: Quick Start with Python
```python
from qa_benchmark_helper import QADatasetBuilder, QAEvaluation

# Create dataset
qa_pairs = [
    ("What is the capital of France?", "Paris"),
    ("Who wrote '1984'?", "George Orwell"),
    ("What is 2 + 2?", "4")
]

dataset = QADatasetBuilder.create_from_pairs(qa_pairs, category="general")
QADatasetBuilder.save_dataset(dataset, "my_benchmark.json")

# Run evaluation
evaluator = QAEvaluation(scoring_method="exact_match")
# ... evaluate model responses
```

#### Method 2: YAML Configuration
```yaml
# my_benchmark.yaml
name: my_knowledge_test
description: Personal knowledge benchmark
evaluation_type: qa_evaluation
dataset_source: ./data/my_questions.json
dataset_format: json
evaluation_params:
  scoring_method: llm_judge
```

Run the saved file with `tldw-evals benchmark run --config-file my_benchmark.yaml`.

#### Method 3: Direct JSON
```json
{
  "questions": [
    {
      "question": "What is machine learning?",
      "answer": "A subset of AI that enables systems to learn from data",
      "category": "AI",
      "difficulty": "easy"
    }
  ]
}
```

### Using WordBench for Token Analysis

```python
from wordbench_runner import WordBenchRunner

# Initialize runner
runner = WordBenchRunner(api_name="openai")

# Analyze prompts
prompts = [
    "The sky is",
    "Once upon a time",
    "The capital of France is"
]

results = await runner.run_benchmark(prompts, output_file="token_analysis.json")

# View probability distributions
for result in results:
    print(result["display"])
```

### Programmatic Usage

```python
from benchmark_loaders import load_benchmark_dataset
from benchmark_registry import get_registry
from evaluation_manager import EvaluationManager

# Get registry
registry = get_registry()

# List benchmarks
benchmarks = registry.list_benchmarks()
print(f"Available: {benchmarks}")

# Load dataset (rows come back in the benchmark's own fields)
dataset = load_benchmark_dataset("simple_bench", limit=10)

# Create evaluator
evaluator = registry.create_evaluator("simple_bench")

# Run evaluation
manager = EvaluationManager()
# ... perform evaluation
```

## 🛠️ Installation

### Basic Installation
```bash
pip install -e ".[evals]"
```

### With Optional Dependencies
```bash
# For HuggingFace datasets
pip install datasets

# For semantic similarity scoring
pip install sentence-transformers

# For advanced analysis
pip install scikit-learn scipy
```

### Development Installation
```bash
# Clone repository
git clone https://github.com/your-repo/tldw_server
cd tldw_server

# Install with dev dependencies
pip install -e ".[dev,evals]"

# Run tests
pytest tests/Evaluations/ -v
```

## 📊 Understanding Results

### Result Structure
```json
{
  "benchmark": "benchmark_name",
  "num_samples": 100,
  "results": [...],
  "summary": {
    "average_score": 0.85,
    "by_category": {...},
    "by_difficulty": {...}
  }
}
```

### Key Metrics
- **Accuracy**: Percentage of correct answers
- **Average Score**: Mean score across all questions
- **Category Performance**: Breakdown by topic
- **Difficulty Analysis**: Performance by difficulty level
- **Entropy** (WordBench): Uncertainty in predictions
- **Concentration** (WordBench): How focused probability mass is

## 🔧 Configuration

### Environment Variables
```bash
export OPENAI_API_KEY=your_key
export ANTHROPIC_API_KEY=your_key
export EVALS_DEBUG=1  # Enable debug logging
```

### Config File
```yaml
# config.yaml
api_defaults:
  provider: openai
  temperature: 0.7
  max_tokens: 150

evaluation:
  parallel_workers: 4
  save_progress: true
  output_dir: ./results
```

## 📚 Documentation

- **[User Guide](EVALS_USER_GUIDE.md)**: Comprehensive user documentation
- **[Developer Guide](EVALS_DEVELOPER_GUIDE.md)**: Architecture and extension guide
- **[API Reference](../../../../Docs/API-related/Evaluations_API_Unified_Reference.md)**: Complete API documentation

## 🧪 Testing

```bash
# Run all tests
pytest tests/Evaluations/

# Run specific test
pytest tests/Evaluations/test_evaluations_benchmarks_api.py -v

# Run with coverage
pytest tests/Evaluations/ --cov=app.core.Evaluations --cov-report=html

# Run integration tests
pytest tests/Evaluations/ -m integration
```

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guidelines](../../../../CONTRIBUTING.md).

### Adding a New Benchmark

1. Create evaluation class (if needed)
2. Add configuration in `configs/`
3. Provide dataset or loader
4. Write tests
5. Update documentation
6. Submit pull request

### Development Workflow

```bash
# Create feature branch
git checkout -b feature/new-benchmark

# Make changes
# ... edit files ...

# Run tests
pytest tests/

# Format code
black app/core/Evaluations/

# Submit PR
git push origin feature/new-benchmark
```

## 📊 Performance

### Local CLI batch execution

Run `tldw-evals eval batch items.jsonl --parallel 3 --output results.json`.
The default is one worker. Choose 1–32 to bound simultaneous evaluations.
Use one JSON object per line for large inputs. JSON arrays and formatted JSON
documents are loaded in full. JSONL input and ordered replies share a window
of at most one record per worker. A slow earlier record can delay more work.

The output file and `--format json` each contain one array in input order.
The CLI writes the file incrementally and replaces the destination after
the complete array is written. A failed or unscored row retains its one-based
position, and the batch exits nonzero after the remaining rows finish. Blank
lines are ignored. Empty input fails without replacing an existing report.
G-Eval updates its legacy `geval_results.json` file in input order for rows
with saving enabled. Set `"save": false` on a row to skip this side effect.

### Optimization Tips
- Use `--parallel` for faster processing
- Enable `--save-progress` for long runs
- Use `--limit` for testing
- Stream large datasets to save memory

### Benchmarking Stats
- Process ~100 questions/minute (varies by model)
- Memory usage: ~500MB for typical benchmark
- Supports datasets up to 1M+ questions

## 🐛 Troubleshooting

### Common Issues

| Issue | Solution |
|-------|----------|
| Import errors | `pip install -e ".[evals]"` |
| API key errors | Set environment variables or use `--api-key` |
| Memory issues | Use `--limit` or enable streaming |
| Slow evaluation | Increase `--parallel` workers |

### Debug Mode
```bash
# Enable debug logging
export EVALS_DEBUG=1
tldw-evals benchmark run benchmark --log-level DEBUG
```

## 📝 License

This module is part of tldw_server and is licensed under the GNU General Public License v2.0.

## 🙏 Acknowledgments

- Benchmark datasets from respective creators
- Community contributors
- Open source libraries used

## 📮 Support

- **Issues**: [GitHub Issues](https://github.com/your-repo/issues)
- **Discussions**: [GitHub Discussions](https://github.com/your-repo/discussions)
- **Email**: support@example.com

## 🗺️ Roadmap

- [ ] Additional benchmark support (IFEval, etc.)
- [ ] Web UI for evaluation management
- [ ] Real-time evaluation monitoring
- [ ] Model comparison tools
- [ ] Advanced statistical analysis
- [ ] Automated benchmark creation from documents
- [ ] Multi-modal evaluation support

---

Built with ❤️ for the AI evaluation community
