# Evaluations Module User Guide

See also: [Benchmark Creation and Runs (API + WebUI/Extension)](Benchmark_Creation_API_WebUI_Extension_Guide.md)

## Table of Contents
- [Overview](#overview)
- [Getting Started](#getting-started)
- [Maintaining the local evaluation database](#maintaining-the-local-evaluation-database)
- [Built-in Evaluation Types](#built-in-evaluation-types)
- [Creating Custom Evaluations](#creating-custom-evaluations)
- [Uploading Vendor Evaluations](#uploading-vendor-evaluations)
- [Running Evaluations](#running-evaluations)
- [Synthetic draft batches and promotion](#synthetic-draft-batches-and-promotion)
- [Interpreting Results](#interpreting-results)
- [Best Practices](#best-practices)
- [Examples](#examples)

## Overview

The Evaluations module in tldw_server provides a comprehensive framework for evaluating AI model outputs, including summarizations, RAG systems, and custom metrics. It follows the OpenAI Evals API specification for compatibility with existing tools and workflows.

### Key Features
- **Multiple evaluation types**: G-Eval, exact match, fuzzy match, includes, and model-graded evaluations
- **Async processing**: Run evaluations in the background with progress tracking
- **Dataset management**: Store and reuse evaluation datasets
- **Flexible metrics**: Define custom evaluation criteria
- **OpenAI-compatible API**: Works with existing evaluation tools

## Synthetic draft batches and promotion

Each successful `POST /api/v1/evaluations/synthetic/drafts/generate` creates a new batch. Save its `generation_batch_id` to retrieve the same drafts with `GET /api/v1/evaluations/synthetic/queue`. Real, seed and generated examples receive batch-specific IDs unless you supply a `sample_id`. Explicit IDs remain stable. Reusing one, including twice in a request, returns HTTP 409 and rolls back the whole batch. Retrying a request that uses only generated IDs creates a separate batch.

Submit unique, approved draft IDs from one recipe to `POST /api/v1/evaluations/synthetic/promotions`. The dataset preserves your selection order and commits together with its promotion records. A failed selection or write leaves the previous state intact. Each successful submission creates a separate dataset snapshot. If the response is lost, check your datasets before submitting again.

The review queue uses the signed-in account. Existing drafts with an assigned owner keep their ID and history. Legacy rows without a known owner stay outside account queues and require verified owner attribution before use.

## Getting Started

### Prerequisites
- tldw_server running (default: http://localhost:8000)
- API key for authentication (`SINGLE_USER_API_KEY` set to a strong value; generate via `python -m tldw_Server_API.app.core.AuthNZ.initialize`)
- (Optional) LLM API key for model-graded evaluations (OpenAI, Anthropic, etc.)

### Edit the evaluation CLI configuration

Pass an existing evaluation YAML file with `--config` to select it for reading and writing. Without that option, the CLI uses its normal discovery order, starting with an existing file named by `TLDW_EVALS_CONFIG`.

```bash
tldw-evals --config evaluations_config.yaml config set monitoring.logging.level WARNING
tldw-evals --config evaluations_config.yaml export import settings.json --type config
tldw-evals --config evaluations_config.yaml config show --section monitoring
```

Import merges the JSON object's values into the selected YAML file and preserves other settings in the same section. The CLI displays effective settings, including inherited defaults and command-line overrides. Edits persist only the file's own settings and the requested changes.

### Quick Setup

1. **Verify the server is running:**
```bash
curl http://localhost:8000/health
```

2. **Set your authentication:**
```bash
export TLDW_API_KEY="${SINGLE_USER_API_KEY:-YOUR_API_KEY}"
```

3. **Test with a simple evaluation:**
```bash
curl -X POST http://localhost:8000/api/v1/evaluations \
  -H "Authorization: Bearer $TLDW_API_KEY" \
  -H "Content-Type: application/json" \
  -d '{
    "name": "my_first_eval",
    "eval_type": "exact_match",
    "eval_spec": {"threshold": 1.0},
    "dataset": [
      {"input": {"output": "hello"}, "expected": {"output": "hello"}}
    ]
  }'
```

## Maintaining the local evaluation database

Use `--db-path` before `db` to select the SQLite file. Set `EVAL_DB` to the evaluation database used by your installation.

```bash
tldw-evals --db-path "$EVAL_DB" db status --format json
tldw-evals --db-path "$EVAL_DB" db backup ./backups/evaluations.db
tldw-evals --db-path "$EVAL_DB" db cleanup --days 90 --dry-run
```

`status` checks the evaluation schema through a read-only connection. The connection counts describe the CLI while it performs the check. An unreadable or uninitialized store returns an unhealthy status and a nonzero exit code.

`backup` includes committed transactions from a live SQLite writer. The previous backup stays in place until the new file is ready. Close clients using the destination before replacing it.

`cleanup` counts evaluation audit events older than the retention window in the selected file. Run the same command without `--dry-run` to delete those events. The minimum window is one day. Evaluation results and definitions are retained.

## Built-in Evaluation Types

### 1. G-Eval (Summarization)
Evaluates text summarization quality using four metrics:
- **Fluency**: Grammar, spelling, punctuation (1-3 scale)
- **Consistency**: Factual alignment with source (1-5 scale)
- **Relevance**: Selection of important content (1-5 scale)
- **Coherence**: Structure and organization (1-5 scale)

**Example:**
```json
{
  "name": "summarization_eval",
  "eval_type": "model_graded",
  "eval_spec": {
    "sub_type": "summarization",
    "evaluator_model": "openai",
    "metrics": ["fluency", "consistency", "relevance", "coherence"],
    "threshold": 0.7
  },
  "dataset": [
    {
      "input": {
        "source_text": "The original long document text...",
        "summary": "A concise summary of the document."
      }
    }
  ]
}
```

### 2. Exact Match
Checks if outputs exactly match expected values (case-insensitive).

**Example:**
```json
{
  "name": "exact_match_eval",
  "eval_type": "exact_match",
  "eval_spec": {"threshold": 1.0},
  "dataset": [
    {"input": {"output": "Paris"}, "expected": {"output": "paris"}}
  ]
}
```

### 3. Fuzzy Match
Uses string similarity for approximate matching.

**Example:**
```json
{
  "name": "fuzzy_eval",
  "eval_type": "fuzzy_match",
  "eval_spec": {"threshold": 0.8},
  "dataset": [
    {"input": {"output": "The cat sat on the mat"},
     "expected": {"output": "The cat was sitting on the mat"}}
  ]
}
```

### 4. Includes
Checks if output contains expected keywords or phrases.

**Example:**
```json
{
  "name": "includes_eval",
  "eval_type": "includes",
  "eval_spec": {"threshold": 0.7},
  "dataset": [
    {
      "input": {"output": "Paris is the capital of France"},
      "expected": {"includes": ["Paris", "capital", "France"]}
    }
  ]
}
```

### 5. RAG Evaluation
Evaluates Retrieval-Augmented Generation systems:
- **Relevance**: Response relevance to query
- **Faithfulness**: Grounding in retrieved contexts
- **Answer Similarity**: Similarity to ground truth
- **Context Precision**: Quality of retrieved contexts
- **Context Recall**: Coverage of necessary information

**Example:**
```json
{
  "name": "rag_eval",
  "eval_type": "model_graded",
  "eval_spec": {
    "sub_type": "rag",
    "evaluator_model": "openai",
    "metrics": ["relevance", "faithfulness", "context_precision"],
    "threshold": 0.7
  },
  "dataset": [
    {
      "input": {
        "query": "What is the capital of France?",
        "contexts": ["Paris is the capital city of France.", "France is in Europe."],
        "response": "The capital of France is Paris."
      },
      "expected": {"answer": "Paris"}
    }
  ]
}
```

### 6. Response Quality
Evaluates general response quality against custom criteria.

**Example:**
```json
{
  "name": "quality_eval",
  "eval_type": "model_graded",
  "eval_spec": {
    "sub_type": "response_quality",
    "evaluator_model": "openai",
    "custom_criteria": {
      "technical_accuracy": "Response should be technically correct",
      "clarity": "Response should be clear and easy to understand"
    }
  }
}
```

## Creating Custom Evaluations

### Step 1: Define Your Evaluation
```python
import requests

evaluation = {
    "name": "custom_code_eval",
    "description": "Evaluates code generation quality",
    "eval_type": "model_graded",
    "eval_spec": {
        "evaluator_model": "gpt-4o",
        "metrics": ["correctness", "efficiency", "readability"],
        "threshold": 0.8,
        "custom_prompt": """
        Evaluate the generated code on:
        1. Correctness: Does it solve the problem?
        2. Efficiency: Is it optimized?
        3. Readability: Is it clean and well-structured?

        Score each from 0-1.
        """
    }
}

response = requests.post(
    "http://localhost:8000/api/v1/evaluations",
    json=evaluation,
    headers={"Authorization": f"Bearer {API_KEY}"}
)
eval_id = response.json()["id"]
```

### Step 2: Create Your Dataset
```python
dataset = {
    "name": "code_problems",
    "description": "Programming challenges",
    "samples": [
        {
            "input": {
                "problem": "Write a function to reverse a string",
                "solution": "def reverse(s): return s[::-1]"
            },
            "expected": {
                "passes_tests": True,
                "is_efficient": True
            }
        }
    ]
}

response = requests.post(
    "http://localhost:8000/api/v1/evaluations/datasets",
    json=dataset,
    headers={"Authorization": f"Bearer {API_KEY}"}
)
dataset_id = response.json()["id"]
```

## Uploading Vendor Evaluations

### From OpenAI Evals
```python
# Import OpenAI eval format
openai_eval = {
    "name": "imported_openai_eval",
    "eval_type": "model_graded",
    "eval_spec": {
        # Copy eval spec from OpenAI format
        "evaluator_model": "gpt-4o",
        "metrics": ["accuracy"],
        "threshold": 0.8
    },
    "dataset": [
        # Convert OpenAI dataset format
        {"input": sample["input"], "expected": sample["ideal"]}
        for sample in openai_samples
    ]
}
```

### From Custom Formats
```python
def convert_vendor_eval(vendor_data):
    """Convert vendor-specific format to tldw format"""
    return {
        "name": vendor_data["test_name"],
        "eval_type": determine_eval_type(vendor_data),
        "eval_spec": {
            "evaluator_model": vendor_data.get("model", "gpt-4o"),
            "metrics": vendor_data.get("metrics", ["accuracy"]),
            "threshold": vendor_data.get("pass_threshold", 0.7)
        },
        "dataset": [
            transform_sample(s) for s in vendor_data["samples"]
        ]
    }
```

## Running Evaluations

### Basic Run
```python
# Start evaluation run
run_request = {
    "target_model": "gpt-4o",
    "config": {
        "temperature": 0.0,
        "max_workers": 4,
        "timeout_seconds": 300
    }
}

response = requests.post(
    f"http://localhost:8000/api/v1/evaluations/{eval_id}/runs",
    json=run_request,
    headers={"Authorization": f"Bearer {API_KEY}"}
)
run_id = response.json()["id"]
```

### Compare RAG answer candidates

For a `rag_answer_quality` recipe run, each entry in `run_config.candidates`
can set `generation_config.temperature` to a number from 0 through 2. For example,
`{"generation_model": "openai:gpt-4.1-mini", "generation_config": {"temperature": 0}}`
requests a temperature of zero. A candidate
without a temperature inherits `run_config.execution_policy.temperature`. When
both are omitted, the provider's configured default applies. Other candidate
generation options produce a validation error before a run is created.

Use `candidate_id` to supply a stable external name. When omitted, the recipe
builds the ID from the provider, model, prompt variant, citation format and
one-based candidate position. The stored configuration and new result report
show the resolved identity and candidate overrides.

### Monitor Progress
```python
import time

while True:
    response = requests.get(
        f"http://localhost:8000/api/v1/evaluations/runs/{run_id}",
        headers={"Authorization": f"Bearer {API_KEY}"}
    )
    status = response.json()["status"]

    if status == "completed":
        break
    elif status == "failed":
        print("Evaluation failed:", response.json().get("error_message"))
        break

    print(f"Progress: {response.json().get('progress', {})}")
    time.sleep(2)
```

### Stream Progress (Server-Sent Events)
```python
# Streaming is not available on the unified router.
# Poll the run endpoint at a shorter interval for near-real-time updates.
import time

while True:
    response = requests.get(
        f"http://localhost:8000/api/v1/evaluations/runs/{run_id}",
        headers={"Authorization": f"Bearer {API_KEY}"}
    )
    payload = response.json()
    print(f"status={payload['status']} progress={payload.get('progress', {})}")
    if payload["status"] in {"completed", "failed", "cancelled"}:
        break
    time.sleep(1)
```

## Interpreting Results

### Recipe evidence and summarization timing

Recipe run and report responses include candidate results and the evidence used
to build the report. The database stores a single copy of shared sample and trace
collections. The API restores the report arguments when it reads the run.

For new summarization samples, `latency_ms` measures candidate generation and
breaks ties between equally scored summaries. `total_latency_ms` includes
generation and judging. Older samples retain their recorded `latency_ms`, which
included judging, and have no separate total.

### Understanding Metrics
```python
# Get results
response = requests.get(
    # Results are included in the run object when completed.
    # f"http://localhost:8000/api/v1/evaluations/runs/{run_id}/results",
    headers={"Authorization": f"Bearer {API_KEY}"}
)
results = response.json()

# Aggregate metrics
print(f"Mean Score: {results['results']['aggregate']['mean_score']:.2f}")
print(f"Pass Rate: {results['results']['aggregate']['pass_rate']:.1%}")
print(f"Std Dev: {results['results']['aggregate']['std_dev']:.3f}")

# Per-metric breakdown
for metric, stats in results['results']['by_metric'].items():
    print(f"{metric}: {stats['mean']:.2f} (±{stats['std']:.3f})")

# Sample-level results
for sample in results['results']['sample_results'][:5]:
    print(f"Sample {sample['sample_id']}: {'✓' if sample['passed'] else '✗'}")
    for metric, score in sample['scores'].items():
        print(f"  {metric}: {score:.2f}")
```

### Result Structure
```json
{
  "results": {
    "aggregate": {
      "mean_score": 0.85,
      "std_dev": 0.12,
      "min_score": 0.60,
      "max_score": 0.98,
      "pass_rate": 0.75,
      "total_samples": 100,
      "failed_samples": 5
    },
    "by_metric": {
      "fluency": {"mean": 0.88, "std": 0.10},
      "relevance": {"mean": 0.82, "std": 0.15}
    },
    "sample_results": [...]
  }
}
```

## Best Practices

### 1. Dataset Design
- **Representative samples**: Include edge cases and typical inputs
- **Balanced distribution**: Mix easy and hard cases
- **Clear expectations**: Define unambiguous expected outputs
- **Sufficient size**: At least 20-50 samples for statistical significance

### 2. Evaluation Configuration
- **Appropriate metrics**: Choose metrics that align with your goals
- **Reasonable thresholds**: Set pass/fail criteria based on requirements
- **Model selection**: Use capable evaluator models (GPT-4o for complex evals)
- **Temperature settings**: Use 0.0 for consistency, 0.1-0.3 for variation

### 3. Performance Optimization
- **Batch processing**: Use `max_workers` for parallel evaluation
- **Timeout settings**: Set appropriate timeouts for your use case
- **Resource management**: Monitor API usage and costs
- **Caching**: Reuse datasets across evaluations

### 4. Result Analysis
- **Statistical significance**: Consider standard deviation and sample size
- **Error analysis**: Review failed samples for patterns
- **Metric correlation**: Check if metrics align with human judgment
- **Iterative improvement**: Use results to refine your evaluation

## Examples

### Complete Summarization Evaluation
```python
import requests
import json

# Configuration
API_KEY = "your-api-key"
BASE_URL = "http://localhost:8000"
headers = {"Authorization": f"Bearer {API_KEY}"}

# 1. Create evaluation
eval_config = {
    "name": "news_summarization_quality",
    "description": "Evaluate news article summarization",
    "eval_type": "model_graded",
    "eval_spec": {
        "sub_type": "summarization",
        "evaluator_model": "gpt-4o",
        "metrics": ["fluency", "consistency", "relevance", "coherence"],
        "threshold": 0.75
    },
    "dataset": [
        {
            "input": {
                "source_text": """
                Scientists at MIT have developed a new type of battery that could
                revolutionize energy storage. The aluminum-sulfur battery is made
                from abundant materials and costs a fraction of lithium-ion batteries.
                Initial tests show it can charge in under a minute and maintains
                capacity after thousands of cycles. The breakthrough could accelerate
                adoption of renewable energy by solving intermittent storage challenges.
                """,
                "summary": "MIT scientists created an affordable aluminum-sulfur battery that charges quickly and could advance renewable energy storage."
            }
        }
        # Add more samples...
    ]
}

response = requests.post(f"{BASE_URL}/api/v1/evaluations", json=eval_config, headers=headers)
eval_id = response.json()["id"]
print(f"Created evaluation: {eval_id}")

# 2. Run evaluation
run_config = {
    "target_model": "gpt-4o",  # Model being evaluated
    "config": {
        "temperature": 0.0,
        "max_workers": 2,
        "timeout_seconds": 120
    }
}

response = requests.post(
    f"{BASE_URL}/api/v1/evaluations/{eval_id}/runs",
    json=run_config,
    headers=headers
)
run_id = response.json()["id"]
print(f"Started run: {run_id}")

# 3. Wait for completion
import time
while True:
    response = requests.get(f"{BASE_URL}/api/v1/evaluations/runs/{run_id}", headers=headers)
    status = response.json()["status"]
    if status in ["completed", "failed"]:
        break
    time.sleep(2)

# 4. Get results
if status == "completed":
    # Results are included in the run when status becomes 'completed'.
    # response = requests.get(f"{BASE_URL}/api/v1/evaluations/runs/{run_id}/results", headers=headers)
    results = response.json()

    print("\n=== Evaluation Results ===")
    print(f"Overall Score: {results['results']['aggregate']['mean_score']:.2%}")
    print(f"Pass Rate: {results['results']['aggregate']['pass_rate']:.1%}")

    print("\nMetric Breakdown:")
    for metric, stats in results['results']['by_metric'].items():
        print(f"  {metric}: {stats['mean']:.2f}")
```

### Batch Evaluation with Multiple Models
```python
models_to_test = ["gpt-4o", "gpt-4o-mini", "anthropic/claude-opus-4-20250514"]
results_comparison = {}

for model in models_to_test:
    # Run evaluation for each model
    run_config = {"target_model": model, "config": {"temperature": 0.0}}
    response = requests.post(
        f"{BASE_URL}/api/v1/evaluations/{eval_id}/runs",
        json=run_config,
        headers=headers
    )
    run_id = response.json()["id"]

    # Wait and collect results
    # ... (monitoring code)

    results_comparison[model] = results

# Compare models
for model, results in results_comparison.items():
    score = results['results']['aggregate']['mean_score']
    print(f"{model}: {score:.2%}")
```

## Troubleshooting

### Common Issues

1. **"API key required" error**
   - Ensure you're setting the Authorization header correctly
   - Check if the API requires a specific key for model-graded evaluations

2. **"Evaluation failed" with no results**
   - Check API keys for the evaluator model (e.g., OpenAI API key)
   - Verify the evaluator model name is correct
   - Check logs for detailed error messages

3. **Slow evaluation performance**
   - Increase `max_workers` for parallel processing
   - Use a faster evaluator model for development
   - Reduce dataset size for testing

4. **Inconsistent results**
   - Use temperature=0.0 for deterministic evaluation
   - Ensure your evaluation criteria are well-defined
   - Consider using a more capable evaluator model

### Getting Help
- Check the API documentation at `/docs` endpoint
- Review example notebooks in the repository
- Submit issues on GitHub with evaluation configuration and error logs

## Next Steps
- Explore the [Developer Guide](../../Code_Documentation/Evaluations_Developer_Guide.md) for extending the module
- Review the [API Reference](../../API-related/Evaluations_API_Reference.md) for detailed endpoint documentation
- Try the example evaluations in the `examples/` directory
