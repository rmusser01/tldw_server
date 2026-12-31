# Evaluations Module - User Guide

## Table of Contents
1. [Introduction](#introduction)
2. [Getting Started](#getting-started)
3. [Available Benchmarks](#available-benchmarks)
4. [Running Evaluations](#running-evaluations)
5. [Creating Custom QA Benchmarks](#creating-custom-qa-benchmarks)
6. [Using WordBench](#using-wordbench)
7. [Understanding Results](#understanding-results)
8. [CLI Reference](#cli-reference)
9. [Examples](#examples)
10. [Troubleshooting](#troubleshooting)

## Introduction

The Evaluations module provides a comprehensive system for evaluating language models across various benchmarks and metrics. Whether you want to test your model on established benchmarks like MMLU Pro, create your own QA tests, or analyze token prediction behavior, this module has you covered.

### Key Features
- **Pre-configured Benchmarks**: MMLU Pro, GPQA, Simple Bench, and more
- **Custom Evaluations**: Create your own QA benchmarks easily
- **Token Analysis**: WordBench for analyzing next-token predictions
- **Multiple Scoring Methods**: Exact match, similarity, LLM judge
- **Comprehensive Analysis**: Detailed metrics and weakness identification
- **CLI and API Access**: Use via command line or programmatically

## Getting Started

### Installation

The Evaluations module is included with tldw_server. Ensure you have the CLI tools installed:

```bash
# Install with evaluations support
pip install -e ".[evals]"

# Verify installation
tldw-evals --help
```

### Quick Start

1. **Check system health:**
```bash
tldw-evals health
```

2. **List available benchmarks:**
```bash
tldw-evals benchmark list --detailed
```

3. **Run your first evaluation:**
```bash
tldw-evals benchmark run simple_bench --limit 10
```

## Available Benchmarks

### Pre-configured Benchmarks

| Benchmark | Type | Description | Size |
|-----------|------|-------------|------|
| **MMLU Pro** | Multiple Choice | Enhanced MMLU with 10 options and reasoning | 12,000 questions |
| **GPQA Diamond** | Multiple Choice | Graduate-level science questions | Variable |
| **Simple Bench** | Multiple Choice | Reasoning problems with scenarios | ~100 questions |
| **BFCL** | Function Calling | Berkeley Function Calling tests | Variable |
| **SWE-bench** | Code Generation | Software engineering tasks | Variable |
| **MASK** | Honesty | Honesty and consistency evaluation | Variable |
| **WordBench** | Token Analysis | Next token prediction analysis | Custom prompts |

### Benchmark Types

1. **Multiple Choice**: Questions with predefined answer options
2. **Code Generation**: Programming tasks with test cases
3. **Function Calling**: API/function call generation
4. **Instruction Following**: Constraint satisfaction tests
5. **Token Analysis**: Probability distribution analysis

## Running Evaluations

### Basic Usage

```bash
# Run a benchmark with default settings
tldw-evals benchmark run mmlu_pro

# Limit the number of samples
tldw-evals benchmark run mmlu_pro --limit 100

# Save results to file
tldw-evals benchmark run mmlu_pro --output results.json

# Use a specific API/model
tldw-evals benchmark run simple_bench --api anthropic --api-key YOUR_KEY
```

### Selecting benchmark rows

To run the first ten rows that match either category, use

```bash
tldw-evals benchmark run mmlu_pro --category math --category physics --limit 10
```

Both benchmark run APIs accept the same selection as
`{"filter_categories": ["math", "physics"], "limit": 10}`. Each row matches
when its category, topic, or domain equals one of the supplied values.
Selection preserves source order unless the recipe requests random or
stratified sampling. Those modes may scan the entire dataset.

CSV, JSONL and Hugging Face datasets support incremental reads. For a JSON
array or envelope, the reader loads the document before selecting rows.
Use JSONL for documents larger than 64 MiB.

When the standalone benchmark API is enabled, the samples endpoint reads
at most one extra row. If `has_more` is true, `total_available` is null.
Otherwise, `total_available` is the exact row count.

### Advanced Options

```bash
# Save each completed batch of ten samples, then resume an interrupted run
tldw-evals benchmark run mmlu_pro --save-progress --output partial_results.json
tldw-evals benchmark run mmlu_pro --resume-from partial_results.json --save-progress --output partial_results.json

# Run with parallel processing
tldw-evals benchmark run simple_bench --parallel 8

# Validate benchmark before running
tldw-evals benchmark validate mmlu_pro --samples 5
```

### Resuming a benchmark

Resuming retries samples with a null score, including failed provider calls and unparseable judge replies. It keeps all valid scores from 0 to 1, including zero.

Use the same benchmark, provider, evaluator settings and selected samples. The CLI records the source `id` or `question_id` with each result, plus fingerprints of the sample and run. Identified samples can change order. Numeric and text IDs are distinct. Rows without an ID use their original position only when the selected data and contents still match. Each successful write replaces the previous file atomically.

The CLI rejects mismatched or unreadable progress before evaluating any samples. Older nonempty files lack enough information to verify a match, even when the benchmark name agrees. Keep those results and start a new run without `--resume-from`, using a different `--output` file. A matching empty checkpoint can safely start from the beginning. Specialized benchmark recipes do not support resuming.

### Using Different APIs

The module supports multiple LLM providers:

```bash
# OpenAI (default)
tldw-evals benchmark run benchmark_name --api openai

# Anthropic
tldw-evals benchmark run benchmark_name --api anthropic

# Local models
tldw-evals benchmark run benchmark_name --api local-llm

# Custom OpenAI-compatible endpoint
tldw-evals benchmark run benchmark_name --api custom --endpoint https://your-api.com
```

## Creating Custom QA Benchmarks

### Method 1: Using the Template

1. **Copy the template:**
```bash
cp configs/simple_qa_template.yaml configs/my_benchmark.yaml
```

2. **Edit the configuration:**
```yaml
name: my_benchmark
description: My custom QA benchmark
dataset_source: ./data/my_questions.json
evaluation_params:
  scoring_method: llm_judge  # or exact_match, contains, similarity
```

3. **Create your questions file:**
```json
{
  "questions": [
    {
      "question": "What is your question?",
      "answer": "The expected answer",
      "category": "topic",
      "difficulty": "easy",
      "alternative_answers": ["Other valid answer"]
    }
  ]
}
```

4. **Run your benchmark:**
```bash
tldw-evals benchmark run --config-file configs/my_benchmark.yaml --output results.json
```

### Method 2: Using Python Helper

```python
from qa_benchmark_helper import QADatasetBuilder

# Create from Q&A pairs
qa_pairs = [
    ("Question 1?", "Answer 1"),
    ("Question 2?", "Answer 2")
]

dataset = QADatasetBuilder.create_from_pairs(qa_pairs)
QADatasetBuilder.save_dataset(dataset, "my_benchmark.json")
```

### Method 3: Quick CLI Creation

```bash
# Validate and save a portable configuration
tldw-evals benchmark register --config-file configs/my_benchmark.yaml --save-config saved.yaml
tldw-evals benchmark run --config-file saved.yaml --limit 10
```

A file supplies its own name, evaluator type, dataset source and format. Registration lasts for the
current process. Pass the saved YAML or JSON file to a later invocation. Relative dataset paths use
the command's working directory. Inline registration accepts `--name`, `--type` and `--source`.

The QA template accepts exact matching (including alternative answers), keyword coverage, string
similarity and LLM judging. Its judge uses the repository's normalized 1–10 scale. SimpleQA uses its
three factuality grades and the configured grade weights. Set `evaluation_params.use_cot` to select
its alternative prompt. Both recipes filter mapped rows before sampling. A per-category or per-topic
cap limits each group. Stratification interleaves groups before applying the total limit. Seeded
shuffling is optional. The full set of scores determines the summary even if output selects fewer
fields or omits individual rows. Unparseable grades and provider failures count as unscored.

## Using WordBench

WordBench analyzes next-token predictions and their probability distributions.

### Running WordBench

```bash
# Use example prompts
tldw-evals benchmark run wordbench

# Use custom prompts file
tldw-evals benchmark run wordbench --prompts my_prompts.txt

# Analyze specific prompts
echo "The sky is" | tldw-evals benchmark run wordbench --stdin
```

### Understanding WordBench Output

```
Prompt: 'The sky is'
Generated: 'blue'

Top 10 Next Token Predictions:
----------------------------------------
 1. 'blue': 45.23% (prob: 0.4523)
 2. 'clear': 12.34% (prob: 0.1234)
 3. 'dark': 8.91% (prob: 0.0891)
 ...

Distribution Analysis:
----------------------------------------
Entropy: 2.145              # Uncertainty measure
Top token probability: 0.452 # Confidence
Concentration: medium        # How focused the distribution is
```

If a provider returns text without token probabilities, the result keeps the
generated text and reports `analysis.status` as `unavailable`. A measured
distribution has status `available`, even when its entropy is zero.

`WordBenchRunner.compare_distributions` counts all requests in `total_prompts`
and separates `measured_prompts`, `unavailable_prompts` and `failed_prompts`.
Only measured distributions contribute to averages, concentration counts and
certainty rankings. Without any measurements, the averages and the most and
least certain prompts are `null` in JSON.

### WordBench Use Cases

- **Bias Detection**: Analyze token preferences in different contexts
- **Model Comparison**: Compare probability distributions across models
- **Uncertainty Analysis**: Identify where models are most/least confident
- **Behavioral Study**: Understand model decision-making patterns

## Understanding Results

### Metrics Explained

| Metric | Description | Good Range |
|--------|-------------|------------|
| **Accuracy** | Percentage of correct answers | > 80% |
| **Average Score** | Mean score across all questions | > 0.75 |
| **Entropy** | Uncertainty in predictions (WordBench) | Context-dependent |
| **F1 Score** | Balance of precision and recall | > 0.8 |
| **Perfect Scores** | Questions answered perfectly | Higher is better |

### Benchmark scoring

The benchmark HTTP run endpoints ask the judge for a score from 1 to 10. A 1
scores 0.0, a 10 scores 1.0, and intermediate ratings use `(rating - 1) / 9`.
A JSON score, a labelled score such as `Score: 8/10`, and a bare rating use the
same scale. For compatibility, an unqualified score from 0 up to (but excluding)
1 is accepted as already normalized. An explicit denominator must match the
requested scale.

The enhanced CLI sends the question and choices to the target model and scores
its answer locally against the reference for multiple-choice tasks. For judged
tasks such as SimpleQA, it uses the registered grading rubric and the same
rating scale as the HTTP endpoints. Both paths report scores from 0 to 1.

A valid zero counts toward the benchmark average. If the model or judge call
fails or the judge provides no readable rating, the HTTP endpoints count the
item as `unscored` and exclude it from averages. A malformed custom-metric
reply carries the error code `invalid_judge_score`. Enhanced CLI reports save
the same code for an invalid rating and `judge_call_failed` for a provider
failure. A row missing required benchmark fields gets `invalid_sample` before
any model call. Each error increases the CLI's `errors` count and has a null score.

### Results File Structure

```json
{
  "benchmark": "benchmark_name",
  "num_samples": 100,
  "results": [
    {
      "question_id": 1,
      "score": 0.85,
      "model_answer": "...",
      "expected_answer": "...",
      "explanation": "..."
    }
  ],
  "summary": {
    "average_score": 0.82,
    "by_category": {...},
    "by_difficulty": {...}
  }
}
```

### Analyzing Results

```bash
# Generate detailed report
tldw-evals analyze results.json --format detailed

# Compare multiple runs
tldw-evals compare run1.json run2.json run3.json

# Export the last week of saved evaluation history to CSV
tldw-evals --db-path Databases/evaluations.db export evaluations results.csv --format csv --days 7
```

For a portable history backup, use the default JSON format. Supply the source
and destination SQLite paths explicitly or set `database.path` in the CLI
configuration. An export without `--limit` includes every matching evaluation.
`--days` uses an inclusive UTC time window and the newest records appear first.

```bash
tldw-evals --db-path Databases/source.db export evaluations history.json
tldw-evals --db-path Databases/restored.db export import history.json --type evaluations --dry-run
tldw-evals --db-path Databases/restored.db export import history.json --type evaluations
```

JSON imports accept an exported array or one evaluation object. They preserve
evaluation IDs, timestamps, data and metadata, and restore metric scores.
Identical IDs with matching records are counted as already present. A malformed
record or a conflicting ID fails the whole batch. Dry runs check the same
database constraints using a private temporary copy of the selected database.

## CLI Reference

### Main Commands

| Command | Description | Example |
|---------|-------------|---------|
| `benchmark list` | List available benchmarks | `tldw-evals benchmark list -d` |
| `benchmark run` | Run a benchmark | `tldw-evals benchmark run mmlu_pro` |
| `benchmark validate` | Validate benchmark configuration | `tldw-evals benchmark validate my_benchmark` |
| `benchmark register` | Register custom benchmark | `tldw-evals benchmark register --config-file file.yaml` |
| `health` | Check system health | `tldw-evals health` |

### Global Options

| Option | Description | Default |
|--------|-------------|---------|
| `--config` | Config file path | Auto-detect |
| `--log-level` | Logging level | INFO |
| `--quiet` | Suppress output | False |
| `--output` | Output file path | None |

### Run Command Options

| Option | Short | Description | Example |
|--------|-------|-------------|---------|
| `--limit` | `-l` | Limit samples | `--limit 100` |
| `--api` | `-a` | API to use | `--api openai` |
| `--api-key` | | API key | `--api-key sk-...` |
| `--parallel` | `-p` | Parallel workers | `--parallel 4` |
| `--resume-from` | | Resume file | `--resume-from partial.json` |
| `--save-progress` | | Save after each batch | `--save-progress` |

## Examples

### Example 1: Testing Basic Knowledge

```bash
# Create a simple knowledge test
cat > knowledge_test.json << 'EOF'
{
  "questions": [
    {"question": "What is 2+2?", "answer": "4"},
    {"question": "Capital of France?", "answer": "Paris"},
    {"question": "Largest planet?", "answer": "Jupiter"}
  ]
}
EOF

# Run the test
# Set dataset_source in the copied QA template to knowledge_test.json.
tldw-evals benchmark run --config-file configs/my_benchmark.yaml
```

### Example 2: Category-Based Analysis

```python
from qa_benchmark_helper import QABenchmarkAnalyzer

# Load results
with open('results.json') as f:
    results = json.load(f)['results']

# Analyze by category
metrics = QABenchmarkAnalyzer.calculate_metrics(results)
print(f"Math performance: {metrics['by_category']['math']['average']:.1%}")
print(f"Science performance: {metrics['by_category']['science']['average']:.1%}")
```

### Example 3: Comparing Models

```bash
# Run same benchmark on different models
tldw-evals benchmark run simple_bench --api openai --output openai_results.json
tldw-evals benchmark run simple_bench --api anthropic --output anthropic_results.json

# Compare results
tldw-evals compare openai_results.json anthropic_results.json
```

### Example 4: Custom Scoring

```yaml
# Custom scoring configuration
evaluation_params:
  scoring_method: llm_judge
  judge_prompt_template: |
    Evaluate this answer for accuracy and completeness.
    Question: {question}
    Expected: {expected_answer}
    Model: {model_answer}

    Rate 0-1 based on:
    - Factual accuracy (50%)
    - Completeness (30%)
    - Clarity (20%)

    SCORE: X.X EXPLANATION: ...
```

## Troubleshooting

### Common Issues

**Issue: "API key not found"**
```bash
# Set API key via environment
export OPENAI_API_KEY=your_key

# Or pass directly
tldw-evals benchmark run benchmark --api-key your_key
```

**Issue: "Dataset not loading"**
```bash
# Validate dataset format
tldw-evals benchmark validate my_benchmark --samples 3

# Check file path
ls -la data/my_questions.json
```

**Issue: "Low scores on benchmark"**
- Check if prompt template matches model's expected format
- Verify API parameters (temperature, max_tokens)
- Review scoring method appropriateness
- Examine failed examples for patterns

**Issue: "Out of memory"**
```bash
# Reduce batch size
tldw-evals benchmark run benchmark --parallel 1 --limit 50

# Process in chunks
tldw-evals benchmark run benchmark --limit 100 --save-progress --output partial_results.json
```

### Getting Help

1. **Check logs:**
```bash
tldw-evals benchmark run benchmark --log-level DEBUG
```

2. **Validate configuration:**
```bash
tldw-evals benchmark validate benchmark_name
```

3. **Test with small sample:**
```bash
tldw-evals benchmark run benchmark --limit 5 --log-level DEBUG
```

4. **Report issues:**
- GitHub: https://github.com/your-repo/issues
- Include: Error message, config file, sample data

## Best Practices

### Creating Good Benchmarks

1. **Clear Questions**: Avoid ambiguity
2. **Complete Answers**: Include all acceptable variations
3. **Proper Categories**: Group related questions
4. **Balanced Difficulty**: Mix easy, medium, hard
5. **Regular Updates**: Keep questions current

### Running Evaluations

1. **Start Small**: Test with limited samples first
2. **Save Progress**: Use `--save-progress` for long runs
3. **Monitor Resources**: Watch memory and API usage
4. **Version Control**: Track benchmark and result files
5. **Document Changes**: Note configuration modifications

### Analyzing Results

1. **Look for Patterns**: Identify systematic weaknesses
2. **Compare Baselines**: Track improvement over time
3. **Statistical Significance**: Use adequate sample sizes
4. **Category Analysis**: Understand domain-specific performance
5. **Error Analysis**: Examine failed cases closely

## Next Steps

- Explore advanced benchmarks in the [Developer Guide](EVALS_DEVELOPER_GUIDE.md)
- Create domain-specific evaluations for your use case
- Contribute new benchmarks to the community
- Join discussions on benchmark design and methodology
