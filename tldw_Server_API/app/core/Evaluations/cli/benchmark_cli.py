"""
Benchmark evaluation commands for the CLI.
"""

import asyncio
import hashlib
import json
import sys
from contextlib import closing
from itertools import islice
from pathlib import Path
from typing import Any, Optional

import click
import yaml
from pydantic import ValidationError
from rich.progress import BarColumn, Progress, SpinnerColumn, TextColumn

from tldw_Server_API.app.core.Evaluations.benchmark_loaders import iter_benchmark_dataset, load_benchmark_dataset
from tldw_Server_API.app.core.Evaluations.benchmark_recipes import QARecipe, SimpleQARecipe, WordBenchRecipe
from tldw_Server_API.app.core.Evaluations.benchmark_registry import BenchmarkConfig, get_registry
from tldw_Server_API.app.core.Evaluations.benchmark_utils import format_benchmark_summary
from tldw_Server_API.app.core.Evaluations.evaluation_manager import EvaluationManager
from tldw_Server_API.cli.utils.async_runner import run_async_safely
from tldw_Server_API.cli.utils.output import (
    print_error,
    print_info,
    print_json,
    print_success,
    print_table,
    print_warning,
)
from tldw_Server_API.cli.wizard.utils.files import atomic_write


@click.group(name='benchmark')
def benchmark_group():
    """Benchmark evaluation commands."""
    pass


@benchmark_group.command('list')
@click.option('--detailed', '-d', is_flag=True, help='Show detailed information')
@click.option('--output-format', '-o', type=click.Choice(['table', 'json']), default='table')
@click.pass_context
def list_benchmarks(ctx, detailed, output_format):
    """List available benchmarks."""
    registry = get_registry()
    benchmarks = registry.list_benchmarks()

    if not benchmarks and output_format != 'json':
        print_warning("No benchmarks registered")
        return

    if output_format == 'json':
        data = {}
        for name in benchmarks:
            info = registry.get_benchmark_info(name)
            data[name] = info
        print_json(data, "Available Benchmarks")
    else:
        if detailed:
            for name in benchmarks:
                info = registry.get_benchmark_info(name)
                print_info(f"\n{name}")
                print(f"  Description: {info.get('description', 'N/A')}")
                print(f"  Type: {info.get('evaluation_type', 'N/A')}")
                print(f"  Source: {info.get('dataset_source', 'N/A')}")
                if info.get('metadata'):
                    print(f"  Metadata: {json.dumps(info['metadata'], indent=4)}")
        else:
            headers = ["Name", "Type", "Description"]
            rows = []
            for name in benchmarks:
                info = registry.get_benchmark_info(name)
                rows.append([
                    name,
                    info.get('evaluation_type', 'N/A'),
                    info.get('description', 'N/A')[:50] + '...' if len(info.get('description', '')) > 50 else info.get('description', 'N/A')
                ])
            print_table(rows, headers, "Available Benchmarks")


@benchmark_group.command('info')
@click.argument('benchmark_name')
@click.pass_context
def benchmark_info(ctx, benchmark_name):
    """Show detailed information about a benchmark."""
    registry = get_registry()
    config = registry.get(benchmark_name)

    if not config:
        print_error(f"Benchmark '{benchmark_name}' not found")
        return

    print_info(f"Benchmark: {config.name}")
    print(f"Description: {config.description}")
    print(f"Evaluation Type: {config.evaluation_type}")
    print(f"Dataset Source: {config.dataset_source}")
    print(f"Dataset Format: {config.dataset_format}")

    if config.field_mappings:
        print("\nField Mappings:")
        for target, source in config.field_mappings.items():
            print(f"  {target} <- {source}")

    if config.evaluation_params:
        print("\nEvaluation Parameters:")
        for key, value in config.evaluation_params.items():
            print(f"  {key}: {value}")

    if config.metadata:
        print("\nMetadata:")
        for key, value in config.metadata.items():
            print(f"  {key}: {value}")


def _read_config(path) -> BenchmarkConfig:
    try:
        return BenchmarkConfig.from_file(path)
    except ValidationError as exc:
        details = "; ".join(f"{'.'.join(map(str, error['loc']))}: {error['msg']}" for error in exc.errors())
        raise click.ClickException(f"{path}: {details}") from exc
    except (OSError, ValueError, TypeError, yaml.YAMLError) as exc:
        raise click.ClickException(f"{path}: {exc}") from exc


def _fingerprint(value: Any) -> str:
    """Hash canonical JSON, keeping strings, booleans and numbers distinct."""
    data = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def _checkpoint_metadata(
    dataset: list[dict[str, Any]], benchmark: str, config: BenchmarkConfig, model: str
) -> list[dict[str, Any]]:
    """Bind each result to its input, evaluator settings and selected sample set."""
    samples = []
    seen = set()
    for index, item in enumerate(dataset):
        identity: dict[str, Any] = {"sample_index": index}
        for field in ("id", "question_id"):
            value = item.get(field)
            if value is not None and value != "":
                identity = {field: value}
                break
        key = _fingerprint(identity)
        if key in seen:
            raise ValueError("duplicate sample identifier in benchmark dataset")
        seen.add(key)
        samples.append({**identity, "sample_sha256": _fingerprint([identity, item])})

    # Sorting allows identified samples to move. Anonymous positions remain
    # bound to their original input, including when only a prefix was scored.
    settings = {
        name: getattr(config, name, None)
        for name in ("evaluation_type", "evaluation_params", "dataset_source", "dataset_format", "field_mappings")
    }
    run_hash = _fingerprint(
        {
            "version": 1,
            "benchmark": benchmark,
            "model": model,
            "settings": settings,
            "samples": sorted(sample["sample_sha256"] for sample in samples),
        }
    )
    return [{**sample, "benchmark": benchmark, "run_sha256": run_hash} for sample in samples]


def _resume_results(path: str, benchmark: str, samples: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Validate the entire checkpoint before dispatching work or replacing output."""
    try:
        saved = json.loads(Path(path).read_text(encoding="utf-8"))
        if not isinstance(saved, dict) or saved.get("benchmark") != benchmark:
            raise ValueError("benchmark name does not match")
        rows = saved.get("results")
        if not isinstance(rows, list) or saved.get("num_samples") != len(rows):
            raise ValueError("invalid checkpoint results or count")
        by_hash = {sample["sample_sha256"]: index for index, sample in enumerate(samples)}
        validated = {}
        for row in rows:
            if not isinstance(row, dict) or "run_sha256" not in row:
                raise ValueError("legacy result lacks verifiable sample and run information")
            index = by_hash.get(row.get("sample_sha256"))
            if index is None or index in validated:
                raise ValueError("unknown or duplicate checkpoint sample")
            expected = samples[index]
            actual = {key: row.get(key) for key in expected}
            if _fingerprint(actual) != _fingerprint(expected):
                raise ValueError("sample, configuration, model or dataset changed")
            score = row["score"]
            if score is not None and (type(score) not in (float, int) or not 0 <= score <= 1):
                raise ValueError("invalid checkpoint score")
            validated[index] = row
        # Unscored attempts still participate in identity and duplicate checks.
        return {index: row for index, row in validated.items() if row["score"] is not None}
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as exc:
        raise click.ClickException(
            f"Cannot use --resume-from {path}: {exc}. Check the run settings or start fresh with a new --output file."
        ) from exc


@benchmark_group.command('run')
@click.argument('benchmark_name', required=False)
@click.option('--config-file', type=click.Path(exists=True, dir_okay=False), help='Run this YAML or JSON configuration.')
@click.option('--prompts', type=click.File('r', encoding='utf-8'), help='WordBench prompts, one per line.')
@click.option('--stdin', 'use_stdin', is_flag=True, help='Read WordBench prompts from standard input.')
@click.option('--model', '--api', '-m', help='Model provider to use for evaluation')
@click.option('--api-key', help='API key for the model')
@click.option('--limit', '-l', type=click.IntRange(min=1), help='Limit number of samples to evaluate')
@click.option('--category', 'categories', multiple=True, help='Select a category, topic, or domain before limiting.')
@click.option('--output', '-o', type=click.Path(), help='Output file for results')
@click.option('--resume-from', type=click.Path(exists=True), help='Resume from previous results')
@click.option('--parallel', '-p', type=click.IntRange(min=1), default=4, help='Number of parallel workers')
@click.option('--save-progress', is_flag=True, help='Save progress after each batch')
@click.pass_context
def run_benchmark(ctx, benchmark_name, config_file, prompts, use_stdin, model, api_key, limit,
                  output, resume_from, parallel, save_progress, categories):
    """Run a benchmark evaluation."""
    registry = get_registry()
    if not benchmark_name and not config_file:
        raise click.UsageError("Supply a benchmark name or --config-file.")
    config: BenchmarkConfig | None
    if config_file:
        config = _read_config(config_file)
        if benchmark_name and benchmark_name != config.name:
            raise click.UsageError("The benchmark name must match the name in --config-file.")
        benchmark_name = config.name
        registry.register(config)
    else:
        config = registry.get(benchmark_name)
    if config is None and benchmark_name == "wordbench":
        config = _read_config(Path(__file__).resolve().parents[1] / "configs" / "wordbench.yaml")
    if config is None:
        raise click.ClickException(f"Benchmark '{benchmark_name}' not found")
    if config.evaluation_type in {"function_calling", "multi_turn"}:
        raise click.ClickException(f"Evaluation type {config.evaluation_type} is not implemented.")
    recipe = getattr(config, "recipe", None)
    if recipe and (resume_from or save_progress):
        raise click.UsageError("Specialized benchmark files do not support --resume-from or --save-progress.")
    if isinstance(recipe, WordBenchRecipe):
        if categories:
            raise click.UsageError("WordBench prompts have no categories.")
        if prompts and use_stdin:
            raise click.UsageError("Choose one of --prompts and --stdin.")
        if ctx.get_parameter_source("parallel") == click.core.ParameterSource.COMMANDLINE:
            raise click.UsageError("WordBench analyzes its prompts sequentially and does not support --parallel.")
        from tldw_Server_API.app.core.Evaluations.wordbench_runner import WordBenchRunner
        stream = sys.stdin if use_stdin else prompts
        prompts_iter = (line.rstrip("\r\n") for line in stream if line.strip()) if stream is not None else recipe.example_prompts
        items = list(islice(prompts_iter, limit))
        if not items:
            raise click.UsageError("WordBench needs example_prompts, --prompts or --stdin.")
        params = recipe.evaluation_params
        runner = WordBenchRunner(model or "openai", api_key, top_k=params.top_k, max_tokens=params.max_tokens,
                                 temperature=params.temperature)
        run_async_safely(runner.run_benchmark(items, output_file=output))
        return
    if prompts or use_stdin:
        raise click.UsageError("--prompts and --stdin apply only to WordBench.")

    print_info(f"Loading dataset for {benchmark_name}...")
    try:
        if isinstance(recipe, (QARecipe, SimpleQARecipe)):
            from tldw_Server_API.app.core.Evaluations.qa_recipe_runner import (
                evaluate_questions,
                output_rows,
                select_questions,
            )
            with closing(iter_benchmark_dataset(benchmark_name, config=config, filter_categories=categories)) as rows:
                dataset = select_questions(rows, recipe, limit)
            if not dataset:
                raise ValueError("no questions match the configured dataset and sampling filters")
            results = run_async_safely(evaluate_questions(benchmark_name, dataset, recipe, model or "openai", api_key, parallel))
            print(format_benchmark_summary(results, benchmark_name))
            if output:
                _save_results(results, benchmark_name, output, saved_rows=output_rows(results, recipe))
            return
        dataset = load_benchmark_dataset(benchmark_name, config=config, filter_categories=categories, limit=limit)
        if not dataset:
            raise ValueError("the dataset is empty or unavailable")
        print_success(f"Loaded {len(dataset)} samples")
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise click.ClickException(f"{benchmark_name}: {exc}") from exc

    samples = []
    if output or resume_from:
        try:
            samples = _checkpoint_metadata(dataset, benchmark_name, config, model or "openai")
        except (ValueError, TypeError) as exc:
            raise click.ClickException(f"Cannot identify benchmark samples: {exc}") from exc
    completed = _resume_results(resume_from, benchmark_name, samples) if resume_from else {}
    if resume_from:
        print_info(f"Resuming from {len(completed)} completed evaluations")
    remaining_indices = [index for index in range(len(dataset)) if index not in completed]

    def ordered_results() -> list[dict[str, Any]]:
        """Save rows in the current dataset order, including on reordered resume."""
        return [completed[index] for index in sorted(completed)]

    if not remaining_indices:
        print_success("All samples already evaluated!")
        if output:
            _save_results(ordered_results(), benchmark_name, output)
        return

    print_info(f"Evaluating {len(remaining_indices)} remaining samples...")

    # Create evaluator
    evaluator = registry.create_evaluator(benchmark_name)
    if not evaluator:
        print_error(f"Could not create evaluator for {benchmark_name}")
        return

    # Run evaluation with progress bar
    with Progress(
        SpinnerColumn(),
        TextColumn("[progress.description]{task.description}"),
        BarColumn(),
        TextColumn("[progress.percentage]{task.percentage:>3.0f}%"),
    ) as progress:
        task = progress.add_task(f"Evaluating {benchmark_name}", total=len(remaining_indices))

        # Process in batches
        batch_size = 10
        for i in range(0, len(remaining_indices), batch_size):
            indices = remaining_indices[i : i + batch_size]
            batch = [dataset[index] for index in indices]

            # Evaluate batch
            batch_results = run_async_safely(_evaluate_batch(
                batch, evaluator, model or "openai", api_key, parallel
            ))

            # _evaluate_batch preserves input order in both sequential and parallel mode.
            for index, result in zip(indices, batch_results, strict=True):
                completed[index] = {**result, **samples[index]} if samples else result
            progress.update(task, advance=len(batch))

            # Save progress if requested
            if save_progress and output:
                _save_results(ordered_results(), benchmark_name, output)

    # Generate summary
    results = ordered_results()
    summary = format_benchmark_summary(results, benchmark_name)
    print("\n" + summary)

    # Save final results
    if output:
        _save_results(results, benchmark_name, output)
        print_success(f"Results saved to {output}")


@benchmark_group.command('register')
@click.option('--name', '-n', help='Benchmark name')
@click.option('--description', '-d', help='Benchmark description')
@click.option('--type', '-t', 'eval_type',
              type=click.Choice(['multiple_choice', 'code_generation', 'instruction_following',
                               'function_calling', 'honesty', 'multi_turn', 'bullshit_detection', 'simpleqa',
                               'qa_evaluation', 'next_token_capture']))
@click.option('--source', '-s', help='Dataset source (URL, file, or HF dataset)')
@click.option('--format', '-f', 'data_format',
              type=click.Choice(['json', 'jsonl', 'csv', 'huggingface', 'custom']),
              default='json')
@click.option('--config-file', type=click.Path(), help='Load configuration from file')
@click.option('--save-config', type=click.Path(), help='Save configuration to file')
@click.pass_context
def register_benchmark(ctx, name, description, eval_type, source, data_format, config_file, save_config):
    """Register a new benchmark."""
    registry = get_registry()

    if config_file:
        config = _read_config(config_file)
        # Older invocations supplied redundant mandatory flags. Accept matching values and identify conflicts.
        inline = {"--name": (name, config.name), "--description": (description, config.description),
                  "--type": (eval_type, config.evaluation_type), "--source": (source, config.dataset_source)}
        if ctx.get_parameter_source("data_format") == click.core.ParameterSource.COMMANDLINE:
            inline["--format"] = (data_format, config.dataset_format)
        for flag, (given, configured) in inline.items():
            if given is not None and given != configured:
                raise click.UsageError(f"{flag} conflicts with --config-file.")
    else:
        if not name or not eval_type or not source:
            raise click.UsageError("Supply --config-file, or all of --name, --type and --source.")
        try:
            config = BenchmarkConfig.from_dict({
                "name": name, "description": description or f"Custom benchmark: {name}",
                "evaluation_type": eval_type, "dataset_source": source, "dataset_format": data_format,
            })
        except ValueError as exc:
            raise click.UsageError(str(exc)) from exc

    # Register the benchmark
    registry.register(config)
    print_success(f"Registered benchmark: {config.name}")

    # Save config if requested
    if save_config:
        registry.save_config(config, save_config)
        print_success(f"Config saved to {save_config}")


@benchmark_group.command('unregister')
@click.argument('benchmark_name')
@click.pass_context
def unregister_benchmark(ctx, benchmark_name):
    """Unregister a benchmark."""
    registry = get_registry()

    if benchmark_name not in registry.list_benchmarks():
        print_error(f"Benchmark '{benchmark_name}' not found")
        return

    registry.unregister(benchmark_name)
    print_success(f"Unregistered benchmark: {benchmark_name}")


@benchmark_group.command('validate')
@click.argument('benchmark_name')
@click.option('--samples', '-s', type=int, default=5, help='Number of samples to validate')
@click.pass_context
def validate_benchmark(ctx, benchmark_name, samples):
    """Validate a benchmark configuration by loading sample data."""
    registry = get_registry()
    config = registry.get(benchmark_name)

    if not config:
        print_error(f"Benchmark '{benchmark_name}' not found")
        return

    print_info(f"Validating benchmark: {benchmark_name}")

    # Try to load dataset
    try:
        dataset = load_benchmark_dataset(benchmark_name, limit=samples)
        if not dataset:
            print_error("Failed to load dataset")
            return

        print_success(f"Successfully loaded {len(dataset)} samples")

        # Show sample structure
        if dataset:
            print_info("\nSample structure:")
            sample = dataset[0]
            for key in sorted(sample.keys()):
                if key != '_original':
                    value = sample[key]
                    if isinstance(value, str) and len(value) > 100:
                        value = value[:100] + "..."
                    elif isinstance(value, list) and len(str(value)) > 100:
                        value = f"[list with {len(value)} items]"
                    print(f"  {key}: {value}")

        # Try to create evaluator
        evaluator = registry.create_evaluator(benchmark_name)
        if evaluator:
            print_success("Successfully created evaluator")

            # Try formatting first sample
            if dataset and config.field_mappings:
                try:
                    evaluator.format_for_custom_metric(dataset[0])
                    print_success("Successfully formatted sample for evaluation")
                except Exception as e:
                    print_warning(f"Error formatting sample: {e}")
        else:
            print_warning("Could not create evaluator (evaluation type may not be implemented)")

    except Exception as e:
        print_error(f"Validation failed: {e}")
        return


async def _evaluate_batch(batch: list[dict[str, Any]], evaluator,
                         model: str, api_key: Optional[str],
                         parallel: int) -> list[dict[str, Any]]:
    """Evaluate a batch of samples."""
    manager = EvaluationManager()
    results = []

    # Create tasks for parallel evaluation
    tasks = []
    for item in batch:
        # Format for evaluation
        eval_data = evaluator.format_for_custom_metric(item)

        # Create evaluation task
        task = manager.evaluate_custom_metric(
            metric_name=eval_data['name'],
            description=eval_data['description'],
            evaluation_prompt=eval_data['evaluation_prompt'],
            input_data=eval_data['input_data'],
            scoring_criteria=eval_data['scoring_criteria'],
            require_grade=eval_data.get("require_grade", False),
            api_name=model,
            api_key=api_key,
        )
        tasks.append(task)

    # Run evaluations in parallel
    if parallel > 1:
        # Batch into smaller groups to avoid overwhelming the API
        for i in range(0, len(tasks), parallel):
            batch_tasks = tasks[i:i+parallel]
            batch_results = await asyncio.gather(*batch_tasks)
            results.extend(batch_results)
    else:
        # Run sequentially
        for task in tasks:
            result = await task
            results.append(result)

    return results


def _save_results(results: list[dict[str, Any]], benchmark_name: str, output_path: str, *, saved_rows=None):
    """Save evaluation results to file."""
    scores = [r["score"] for r in results if r.get("score") is not None]  # an unscored item is in no average
    output_data = {
        "benchmark": benchmark_name,
        "num_samples": len(results),
        "results": results if saved_rows is None else saved_rows,
        "summary": {
            "total": len(results),
            "unscored": len(results) - len(scores),
            "average_score": sum(scores) / len(scores) if scores else 0
        }
    }

    try:
        atomic_write(Path(output_path), json.dumps(output_data, indent=2, allow_nan=False))
    except (OSError, TypeError, ValueError) as exc:
        raise click.ClickException(f"Could not save benchmark results to {output_path}: {exc}") from exc


# Add the benchmark group to the main CLI
def register_commands(cli):
    """Register benchmark commands with the main CLI."""
    cli.add_command(benchmark_group)
