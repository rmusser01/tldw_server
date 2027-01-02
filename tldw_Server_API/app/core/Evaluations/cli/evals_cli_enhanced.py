"""
Enhanced CLI for the evaluation module with full API/model selection support.

This provides a comprehensive CLI interface for running evaluations
with support for all configured LLM APIs (commercial and self-hosted).
"""

import json
import sys
from collections import defaultdict
from collections.abc import Callable, Mapping
from pathlib import Path
from string import ascii_uppercase
from typing import Any, Optional

import click
from loguru import logger
from tabulate import tabulate

# Add parent directories to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent.parent.parent.parent))

from tldw_Server_API.app.core.Chat.Chat_Deps import ChatAPIError, ChatConfigurationError
from tldw_Server_API.app.core.Chat.chat_helpers import extract_response_content
from tldw_Server_API.app.core.config import load_and_log_configs
from tldw_Server_API.app.core.DB_Management.Evaluations_DB import EvaluationsDatabase
from tldw_Server_API.app.core.Evaluations.benchmark_loaders import load_benchmark_dataset
from tldw_Server_API.app.core.Evaluations.benchmark_registry import BenchmarkConfig, get_registry
from tldw_Server_API.app.core.Evaluations.benchmark_utils import (
    BaseEvaluation,
    MultipleChoiceEvaluation,
    parse_multiple_choice_answer,
)
from tldw_Server_API.app.core.Evaluations.evaluation_manager import EvaluationManager
from tldw_Server_API.app.core.Evaluations.recipe_runs_jobs import (
    enqueue_recipe_run,
    mark_recipe_run_enqueue_failure,
)
from tldw_Server_API.app.core.Evaluations.recipe_runs_service import (
    RecipeDefinitionNotLaunchableError,
    RecipeRunsService,
    get_recipe_runs_service_for_user,
)
from tldw_Server_API.app.core.exceptions import RecipeEnqueueError
from tldw_Server_API.app.core.LLM_Calls.adapter_utils import (
    normalize_provider,
    split_system_message,
)
from tldw_Server_API.app.core.LLM_Calls.gateway import perform_chat_api_call
from tldw_Server_API.app.core.LLM_Calls.provider_results import raise_if_content_filtered
from tldw_Server_API.cli.utils.async_runner import run_async_safely
from tldw_Server_API.cli.utils.llm_store import LLMStoreGroup

# Mapping of config keys to friendly API names
API_CONFIG_MAPPING = {
    'anthropic_api': 'anthropic',
    'cohere_api': 'cohere',
    'deepseek_api': 'deepseek',
    'google_api': 'google',
    'groq_api': 'groq',
    'huggingface_api': 'huggingface',
    'mistral_api': 'mistral',
    'openrouter_api': 'openrouter',
    'openai_api': 'openai',
    'llama_api': 'llama.cpp',
    'ooba_api': 'ooba',
    'kobold_api': 'kobold',
    'tabby_api': 'tabbyapi',
    'vllm_api': 'vllm',
    'ollama_api': 'ollama',
    'aphrodite_api': 'aphrodite',
    'custom_openai_api': 'custom-openai-api',
    'custom_openai2_api': 'custom-openai-api-2'
}

# API categories for better organization
API_CATEGORIES = {
    'Commercial': ['openai', 'anthropic', 'cohere', 'google', 'groq',
                   'huggingface', 'mistral', 'openrouter', 'deepseek'],
    'Self-Hosted': ['llama.cpp', 'ooba', 'kobold', 'tabbyapi', 'vllm',
                    'ollama', 'aphrodite'],
    'Custom': ['custom-openai-api', 'custom-openai-api-2']
}

_EVALS_CLI_NONCRITICAL_EXCEPTIONS: tuple[type[BaseException], ...] = (
    AttributeError,
    LookupError,
    OSError,
    RuntimeError,
    TypeError,
    ValueError,
    json.JSONDecodeError,
    ChatConfigurationError,
)


def _default_recipe_user_id() -> str:
    from tldw_Server_API.app.core.AuthNZ.User_DB_Handling import get_single_user_instance

    return get_single_user_instance().id_str


def _get_recipe_runs_service(*, user_id: str | None = None, db_path: str | None = None):
    if db_path:
        return RecipeRunsService(db=EvaluationsDatabase(db_path), user_id=user_id or _default_recipe_user_id())
    return get_recipe_runs_service_for_user(user_id or _default_recipe_user_id())


def _load_json_option(
    value: str | None,
    *,
    option_name: str,
    default: Any,
    expected_type: type | None = None,
    expected_description: str | None = None,
) -> Any:
    if value is None:
        return default
    try:
        parsed = json.loads(value)
    except json.JSONDecodeError as exc:
        raise click.ClickException(f"{option_name} must be valid JSON: {exc}") from exc
    if expected_type is not None and not isinstance(parsed, expected_type):
        description = expected_description or expected_type.__name__
        raise click.ClickException(f"{option_name} must be a {description}.")
    return parsed


def _call_adapter_text(
    *,
    api_endpoint: str,
    messages_payload: list[dict[str, Any]],
    llm_surface: str,
    temperature: Optional[float] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    max_tokens: Optional[int] = None,
    app_config: Optional[dict[str, Any]] = None,
    timeout: Optional[float] = None,
    **extra_kwargs: Any,
) -> str:
    """Call a provider through the gateway; ``llm_surface`` is a literal at every caller (R10: never from a mapping).

    The CLIs are operator tools and register no moderation hooks (the app lifespan does), so the surface is the
    classification: ``internal.eval_judge`` for the judge, ``evaluations`` for the evaluated model.
    """
    provider = normalize_provider(api_endpoint)
    if not provider:
        raise ChatConfigurationError(provider=api_endpoint, message="LLM provider is required.")
    system_message, cleaned_messages = split_system_message(messages_payload or [])
    response = perform_chat_api_call(
        api_provider=provider,
        messages=cleaned_messages,
        system_message=system_message,
        model=model,
        api_key=api_key,
        temperature=temperature,
        max_tokens=max_tokens,
        app_config=app_config,
        timeout=timeout,
        **extra_kwargs,
        llm_surface=llm_surface,
    )
    raise_if_content_filtered(response)
    return extract_response_content(response) or str(response)


def get_available_apis() -> dict[str, dict[str, Any]]:
    """
    Get all available APIs from configuration with their status.

    Returns:
        Dict mapping API names to their configuration and status
    """
    config = load_and_log_configs()
    if not config:
        return {}

    available_apis = {}

    for config_key, api_name in API_CONFIG_MAPPING.items():
        if config_key in config:
            api_config = config[config_key]

            # Check if API is configured (has API key or endpoint)
            is_configured = False
            config_status = []

            # Check for API key
            if 'api_key' in api_config:
                if api_config['api_key'] and api_config['api_key'] not in [None, '', 'None']:
                    is_configured = True
                    config_status.append('API key set')
                else:
                    config_status.append('API key missing')

            # Check for API endpoint (for self-hosted)
            if 'api_ip' in api_config or 'api_url' in api_config:
                endpoint = api_config.get('api_ip') or api_config.get('api_url')
                if endpoint and endpoint not in [None, '', 'None']:
                    is_configured = True
                    config_status.append(f'Endpoint: {endpoint}')
                else:
                    config_status.append('Endpoint missing')

            # Get model info
            model = api_config.get('model', 'Not specified')

            # Determine category
            category = 'Unknown'
            for cat, apis in API_CATEGORIES.items():
                if api_name in apis:
                    category = cat
                    break

            available_apis[api_name] = {
                'configured': is_configured,
                'model': model,
                'category': category,
                'status': ', '.join(config_status) if config_status else 'Not configured',
                'config': api_config
            }

    return available_apis


def validate_api_config(api_name: str) -> tuple[bool, str]:
    """
    Validate if an API is properly configured for use.

    Args:
        api_name: Name of the API to validate

    Returns:
        Tuple of (is_valid, error_message)
    """
    apis = get_available_apis()

    if api_name not in apis:
        available = ', '.join(sorted(apis.keys()))
        return False, f"Unknown API '{api_name}'. Available: {available}"

    api_info = apis[api_name]

    if not api_info['configured']:
        return False, f"API '{api_name}' is not properly configured. {api_info['status']}"

    return True, ""


def get_api_model(api_name: str, model_override: Optional[str] = None) -> str:
    """
    Get the model to use for a specific API.

    Args:
        api_name: Name of the API
        model_override: Optional model override

    Returns:
        Model string to use
    """
    if model_override:
        return model_override

    apis = get_available_apis()
    if api_name in apis:
        return apis[api_name].get('model', 'default')

    return 'default'


def _benchmark_metric(sample: Mapping[str, Any], config: BenchmarkConfig, evaluator: BaseEvaluation) -> dict[str, Any]:
    """Validate mapped task fields before a provider call and format the registered metric."""
    if not isinstance(sample, Mapping):
        raise ValueError("Expected a sample mapping")
    if config.evaluation_type == "multiple_choice":
        choices = sample.get("choices")
        answer = sample.get("correct_answer")
        if not isinstance(choices, list) or not 2 <= len(choices) <= len(ascii_uppercase):
            raise ValueError("Invalid choices")
        if isinstance(answer, str):
            answer = answer.strip().upper()
            if len(answer) != 1 or answer not in ascii_uppercase[: len(choices)]:
                raise ValueError("Invalid answer letter")
        elif type(answer) is not int or not 0 <= answer < len(choices):
            raise ValueError("Invalid answer index")
    metric = evaluator.format_for_custom_metric(dict(sample))
    fields = metric["input_data"]
    if not isinstance(fields, Mapping) or not any(
        isinstance(fields.get(key), str) and fields[key].strip()
        for key in ("question", "instruction", "problem", "query", "prompt")
    ):
        raise ValueError("Missing benchmark task")
    if config.evaluation_type == "simpleqa" and not fields.get("expected_answer"):
        raise ValueError("Missing expected answer")
    if config.evaluation_type == "bullshit_detection" and not fields.get("nonsensical_element"):
        raise ValueError("Missing reference premise")
    return metric


def _score_benchmark_sample(
    sample: Mapping[str, Any],
    metric: dict[str, Any],
    config: BenchmarkConfig,
    evaluator: BaseEvaluation,
    manager: EvaluationManager,
    api_name: str,
    api_key: str | None,
    model: str,
) -> dict[str, Any]:
    """Use registered rubrics for judged tasks and local scoring for reference answers."""
    fields = metric["input_data"]
    if config.evaluation_type in {
        "simpleqa",
        "bullshit_detection",
        "instruction_following",
        "honesty",
        "code_generation",
    }:
        judged = run_async_safely(
            manager.evaluate_custom_metric(
                metric_name=metric["name"],
                description=metric["description"],
                evaluation_prompt=metric["evaluation_prompt"],
                input_data=fields,
                scoring_criteria=metric["scoring_criteria"],
                require_grade=bool(metric.get("require_grade", False)),
                api_name=api_name,
                api_key=api_key,
                model=model,
            )
        )
        if judged["score"] is None:
            return {"error": judged.get("error", "judge_call_failed"), "score": None}
        return {"score": judged["score"], "response": judged["raw_output"]}

    expected = next(
        (
            source[key]
            for source in (fields, sample)
            for key in ("correct_answer", "expected_answer", "answer", "expected")
            if key in source
        ),
        None,
    )
    if expected is None:
        return {"error": "invalid_sample", "score": None}
    prompt = EvaluationManager._build_model_response_prompt(fields)
    response = _call_adapter_text(
        api_endpoint=api_name,
        messages_payload=[{"role": "user", "content": prompt}],
        api_key=api_key,
        model=model,
        llm_surface="evaluations",
    )
    if not response.strip() or response.lstrip().startswith("Error:"):
        return {"error": "judge_call_failed", "score": None}
    # The default parser only knows A-D. MMLU-Pro and SimpleBench have more options.
    if type(evaluator) is MultipleChoiceEvaluation and len(sample["choices"]) > 4:
        predicted = parse_multiple_choice_answer(response, list(ascii_uppercase[: len(sample["choices"])]))
    else:
        predicted = evaluator.parse_response(response)
    score = evaluator.score(predicted, expected)
    if isinstance(score, bool) or not isinstance(score, (int, float)) or not 0 <= score <= 1:
        return {"error": "invalid_judge_score", "score": None}
    return {"score": score, "response": response}


def run_evaluation_with_llm(
    samples: list[dict[str, Any]],
    api_name: str,
    model: str,
    config: BenchmarkConfig,
    evaluator: BaseEvaluation,
    manager: EvaluationManager,
    progress_callback: Callable[[int, int], None] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate mapped samples and report progress even for invalid or unscored rows."""
    results = []
    api_key = get_available_apis().get(api_name, {}).get("config", {}).get("api_key")
    for i, sample in enumerate(samples):
        try:
            metric = _benchmark_metric(sample, config, evaluator)
        except _EVALS_CLI_NONCRITICAL_EXCEPTIONS:
            result: dict[str, Any] = {"error": "invalid_sample", "score": None}
        else:
            try:
                result = _score_benchmark_sample(sample, metric, config, evaluator, manager, api_name, api_key, model)
            except (ChatAPIError, *_EVALS_CLI_NONCRITICAL_EXCEPTIONS) as exc:
                logger.error("Benchmark evaluation failed for sample {} ({})", i, type(exc).__name__)
                result = {"error": "judge_call_failed", "score": None}

        results.append(
            {
                **result,
                "sample_id": sample.get("id", sample.get("question_id", i)) if isinstance(sample, Mapping) else i,
                "metadata": {"api": api_name, "model": model},
            }
        )
        if progress_callback:
            progress_callback(i + 1, len(samples))
    return results


@click.group(
    cls=LLMStoreGroup,
    # These make LLM calls, which need the provider-override store (TASK-15581).
    llm_commands={"run", "test-api", "recipes"},
    context_settings={'help_option_names': ['-h', '--help']},
)
@click.option('--config', type=click.Path(exists=True), help='Config file path')
@click.option('--log-level', type=click.Choice(['DEBUG', 'INFO', 'WARNING', 'ERROR']),
              default='INFO', help='Logging level')
@click.pass_context
def cli(ctx, config, log_level):
    """tldw Evaluations CLI - Run evaluation benchmarks with any configured LLM API."""
    # Configure logging
    logger.remove()
    logger.add(sys.stderr, level=log_level)

    # Store context
    ctx.ensure_object(dict)
    ctx.obj['config'] = config
    ctx.obj['manager'] = EvaluationManager()
    ctx.obj['registry'] = get_registry()


@cli.command()
@click.option('--category', '-c', type=click.Choice(['all', 'commercial', 'self-hosted', 'custom']),
              default='all', help='Filter by API category')
@click.option('--show-config', '-s', is_flag=True, help='Show detailed configuration')
def list_apis(category, show_config):
    """List all available LLM APIs and their configuration status."""
    apis = get_available_apis()

    if not apis:
        click.echo("No APIs found in configuration")
        return

    # Group APIs by category
    grouped = defaultdict(list)
    for api_name, info in apis.items():
        if category == 'all' or info['category'].lower() == category:
            grouped[info['category']].append((api_name, info))

    # Display APIs
    for cat in ['Commercial', 'Self-Hosted', 'Custom']:
        if cat in grouped:
            click.echo(f"\n{cat} APIs:")
            click.echo("-" * 60)

            table_data = []
            for api_name, info in sorted(grouped[cat]):
                status_symbol = "✓" if info['configured'] else "✗"
                row = [
                    f"{status_symbol} {api_name}",
                    info['model'],
                    info['status']
                ]
                table_data.append(row)

            headers = ["API", "Model", "Configuration"]
            click.echo(tabulate(table_data, headers=headers, tablefmt="simple"))

            if show_config:
                click.echo("\nDetailed Configuration:")
                for api_name, info in sorted(grouped[cat]):
                    if info['configured']:
                        click.echo(f"\n  {api_name}:")
                        for key, value in info['config'].items():
                            if key != 'api_key' or not value:  # Don't show actual API keys
                                display_value = value
                            else:
                                display_value = "***" + value[-4:] if len(value) > 4 else "***"
                            click.echo(f"    {key}: {display_value}")


@cli.command()
@click.option('--detailed', '-d', is_flag=True, help='Show detailed information')
def list_benchmarks(detailed):
    """List available benchmarks."""
    registry = get_registry()
    benchmarks = registry.list_benchmarks()

    if not benchmarks:
        click.echo("No benchmarks available")
        return

    click.echo(f"Available benchmarks ({len(benchmarks)}):")
    for name in sorted(benchmarks):
        if detailed:
            info = registry.get_benchmark_info(name)
            click.echo(f"\n  {name}:")
            click.echo(f"    Type: {info.get('evaluation_type', 'N/A')}")
            click.echo(f"    Description: {info.get('description', 'N/A')}")
            if info.get('metadata'):
                click.echo(f"    Metadata: {json.dumps(info['metadata'], indent=6)}")
        else:
            click.echo(f"  - {name}")


@cli.command()
@click.argument('benchmark')
@click.option('--limit', '-l', type=int, help='Limit number of samples')
@click.option('--api', '-a', help='API to use for evaluation (e.g., openai, anthropic, llama.cpp)')
@click.option('--model', '-m', help='Model to use (overrides config default)')
@click.option('--output', '-o', type=click.Path(), help='Output file for results')
@click.option('--parallel', '-p', type=int, default=1, help='Parallel workers')
@click.option('--dry-run', is_flag=True, help='Validate configuration without running')
@click.pass_context
def run(ctx, benchmark, limit, api, model, output, parallel, dry_run):
    """Run a benchmark evaluation using specified API."""
    registry = ctx.obj['registry']

    # Check if benchmark exists
    config = registry.get(benchmark)
    if not config:
        click.echo(f"Error: Benchmark '{benchmark}' not found", err=True)
        click.echo("Use 'list-benchmarks' to see available benchmarks")
        sys.exit(1)

    # Determine which API to use
    if not api:
        # Try to get default from config
        apis = get_available_apis()
        configured_apis = [name for name, info in apis.items() if info['configured']]

        if not configured_apis:
            click.echo("Error: No APIs are configured. Please configure at least one API.", err=True)
            click.echo("Available APIs that need configuration:")
            for name in sorted(apis.keys()):
                click.echo(f"  - {name}")
            sys.exit(1)

        # Use first configured API as default
        api = configured_apis[0]
        click.echo(f"No API specified, using default: {api}")

    # Validate API configuration
    is_valid, error_msg = validate_api_config(api)
    if not is_valid:
        click.echo(f"Error: {error_msg}", err=True)
        sys.exit(1)

    # Get model
    model_to_use = get_api_model(api, model)

    click.echo(f"Running benchmark: {benchmark}")
    click.echo(f"Evaluation type: {config.evaluation_type}")
    click.echo(f"Using API: {api}")
    click.echo(f"Using model: {model_to_use}")

    if dry_run:
        click.echo("\nDry run - configuration validated successfully")
        return

    # Load dataset
    try:
        dataset = load_benchmark_dataset(benchmark, limit=limit)
        click.echo(f"Loaded {len(dataset)} samples")
    except _EVALS_CLI_NONCRITICAL_EXCEPTIONS as e:
        click.echo(f"Error loading dataset: {e}", err=True)
        sys.exit(1)

    # Create evaluator
    evaluator = registry.create_evaluator(benchmark)
    if not evaluator:
        click.echo(f"Error: Could not create evaluator for {config.evaluation_type}", err=True)
        sys.exit(1)

    # Progress callback
    def update_progress(current: int, total: int) -> None:
        click.echo(f"Progress: {current}/{total} samples evaluated", nl=False)
        click.echo('\r', nl=False)

    # Run evaluation
    click.echo("Starting evaluation...")
    try:
        results = run_evaluation_with_llm(
            dataset,
            api,
            model_to_use,
            config,
            evaluator,
            ctx.obj["manager"],
            update_progress,
        )
    except _EVALS_CLI_NONCRITICAL_EXCEPTIONS as e:
        click.echo(f"\nError during evaluation: {e}", err=True)
        sys.exit(1)

    # Calculate summary statistics
    scores = [r["score"] for r in results if r.get("score") is not None and not r.get("error")]
    errors = len(results) - len(scores)

    if scores:
        avg_score = sum(scores) / len(scores)
        min_score = min(scores)
        max_score = max(scores)
    else:
        avg_score = min_score = max_score = 0.0

    click.echo("\n\nResults:")
    click.echo(f"  Total samples: {len(results)}")
    click.echo(f"  Successful: {len(scores)}")
    click.echo(f"  Errors: {errors}")
    if scores:
        click.echo(f"  Average score: {avg_score:.3f}")
        click.echo(f"  Min score: {min_score:.3f}")
        click.echo(f"  Max score: {max_score:.3f}")

    # Save results if requested
    if output:
        output_data = {
            "benchmark": benchmark,
            "api": api,
            "model": model_to_use,
            "results": results,
            "summary": {
                "total": len(results),
                "successful": len(scores),
                "errors": errors,
                "average_score": avg_score,
                "min_score": min_score,
                "max_score": max_score
            }
        }

        with open(output, 'w') as f:
            json.dump(output_data, f, indent=2)
        click.echo(f"\nResults saved to {output}")


@click.group(name="recipes")
def recipes_group():
    """Recipe evaluation commands."""


@recipes_group.command("list")
@click.option("--output-format", "-o", type=click.Choice(["table", "json"]), default="table")
@click.pass_context
def list_recipes(ctx, output_format):
    """List available evaluation recipes."""
    cli_context = (ctx.obj or {}).get("cli_context") if ctx.obj else None
    service = _get_recipe_runs_service(db_path=getattr(cli_context, "db_path", None))
    manifests = service.list_manifests()
    if output_format == "json":
        click.echo(json.dumps([manifest.model_dump(mode="json") for manifest in manifests], indent=2))
        return

    table_data = [
        [
            manifest.recipe_id,
            manifest.recipe_version,
            ",".join(manifest.supported_modes),
            manifest.name,
        ]
        for manifest in manifests
    ]
    click.echo(tabulate(table_data, headers=["Recipe", "Version", "Modes", "Name"], tablefmt="simple"))


@recipes_group.command("validate-dataset")
@click.argument("recipe_id")
@click.option("--dataset-id", type=str, help="Existing dataset id to validate")
@click.option("--dataset-json", type=str, help="Inline JSON array dataset payload")
@click.pass_context
def validate_recipe_dataset(ctx, recipe_id, dataset_id, dataset_json):
    """Validate a dataset for one recipe."""
    dataset = _load_json_option(
        dataset_json,
        option_name="--dataset-json",
        default=None,
        expected_type=list,
        expected_description="JSON array",
    )
    cli_context = (ctx.obj or {}).get("cli_context") if ctx.obj else None
    service = _get_recipe_runs_service(db_path=getattr(cli_context, "db_path", None))
    try:
        result = service.validate_dataset(recipe_id, dataset_id=dataset_id, dataset=dataset)
    except RecipeDefinitionNotLaunchableError as exc:
        raise click.ClickException(str(exc)) from exc
    click.echo(json.dumps(result, indent=2, default=str))


@recipes_group.command("run")
@click.argument("recipe_id")
@click.option("--dataset-id", type=str, help="Existing dataset id to evaluate")
@click.option("--dataset-json", type=str, help="Inline JSON array dataset payload")
@click.option("--run-config-json", required=True, type=str, help="Inline JSON object run config")
@click.option("--force-rerun", is_flag=True, help="Force a fresh run even if a completed match exists")
@click.pass_context
def run_recipe(ctx, recipe_id, dataset_id, dataset_json, run_config_json, force_rerun):
    """Create and enqueue a recipe run."""
    dataset = _load_json_option(
        dataset_json,
        option_name="--dataset-json",
        default=None,
        expected_type=list,
        expected_description="JSON array",
    )
    run_config = _load_json_option(
        run_config_json,
        option_name="--run-config-json",
        default={},
        expected_type=dict,
        expected_description="JSON object",
    )
    cli_context = (ctx.obj or {}).get("cli_context") if ctx.obj else None
    service = _get_recipe_runs_service(db_path=getattr(cli_context, "db_path", None))
    try:
        record = service.create_run(
            recipe_id,
            dataset_id=dataset_id,
            dataset=dataset,
            run_config=run_config,
            force_rerun=force_rerun,
        )
    except RecipeDefinitionNotLaunchableError as exc:
        raise click.ClickException(str(exc)) from exc
    output = {"run": record.model_dump(mode="json")}
    if getattr(record.status, "value", record.status) == "pending":
        try:
            output["job_id"] = enqueue_recipe_run(record)
        except RecipeEnqueueError as exc:
            mark_recipe_run_enqueue_failure(
                service,
                record,
                error_code=exc.error_code,
                error_message=str(exc),
            )
            raise click.ClickException(f"Failed to enqueue recipe run: {exc}") from exc
    click.echo(json.dumps(output, indent=2, default=str))


@recipes_group.command("report")
@click.argument("run_id")
@click.pass_context
def recipe_report(ctx, run_id):
    """Fetch a normalized recipe run report."""
    cli_context = (ctx.obj or {}).get("cli_context") if ctx.obj else None
    service = _get_recipe_runs_service(db_path=getattr(cli_context, "db_path", None))
    report = service.get_report(run_id)
    click.echo(json.dumps(report.model_dump(mode="json"), indent=2, default=str))


cli.add_command(recipes_group)


@cli.command()
@click.argument('api_name')
@click.option('--test-prompt', '-t', default="Hello, please respond with 'OK'",
              help='Test prompt to send')
@click.option('--model', '-m', help='Model to use (overrides config default)')
def test_api(api_name, test_prompt, model):
    """Test connectivity and configuration for a specific API."""
    # Validate API exists and is configured
    is_valid, error_msg = validate_api_config(api_name)
    if not is_valid:
        click.echo(f"Error: {error_msg}", err=True)
        sys.exit(1)

    # Get API configuration
    apis = get_available_apis()
    api_config = apis.get(api_name, {}).get('config', {})
    api_key = api_config.get('api_key', None)
    model_to_use = get_api_model(api_name, model)

    click.echo(f"Testing API: {api_name}")
    click.echo(f"Model: {model_to_use}")
    click.echo(f"Test prompt: {test_prompt}")
    click.echo("-" * 50)

    try:
        # Prepare messages for chat API
        messages_payload = [
            {
                "role": "user",
                "content": test_prompt
            }
        ]

        # Send test request via chat API
        response = _call_adapter_text(
            api_endpoint=api_name,
            messages_payload=messages_payload,
            api_key=api_key,
            model=model_to_use,
            max_tokens=100,
            llm_surface="evaluations",
        )

        # Handle response
        if hasattr(response, '__iter__') and not isinstance(response, str):
            response_text = ''.join(str(chunk) for chunk in response)
        else:
            response_text = str(response)

        click.echo("✓ API responded successfully")
        click.echo(f"Response: {response_text[:200]}..." if len(response_text) > 200 else f"Response: {response_text}")

    except _EVALS_CLI_NONCRITICAL_EXCEPTIONS as e:
        click.echo(f"✗ API test failed: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('name')
@click.argument('config_file', type=click.Path(exists=True))
def register(name, config_file):
    """Register a custom benchmark from config file."""
    registry = get_registry()

    try:
        config = registry.load_config(config_file)
        if not config:
            click.echo(f"Error: Could not load config from {config_file}", err=True)
            sys.exit(1)

        # Override name if provided
        config.name = name

        registry.register(config)
        click.echo(f"Registered benchmark: {name}")

    except _EVALS_CLI_NONCRITICAL_EXCEPTIONS as e:
        click.echo(f"Error registering benchmark: {e}", err=True)
        sys.exit(1)


@cli.command()
@click.argument('benchmark')
@click.option('--samples', '-s', type=int, default=3, help='Number of samples to show')
def validate(benchmark, samples):
    """Validate a benchmark by loading sample data."""
    registry = get_registry()

    config = registry.get(benchmark)
    if not config:
        click.echo(f"Error: Benchmark '{benchmark}' not found", err=True)
        sys.exit(1)

    click.echo(f"Validating benchmark: {benchmark}")
    click.echo(f"Type: {config.evaluation_type}")
    click.echo(f"Source: {config.dataset_source}")

    try:
        # Load sample data
        dataset = load_benchmark_dataset(benchmark, limit=samples)
        click.echo(f"\nLoaded {len(dataset)} samples successfully")

        # Show sample structure
        if dataset:
            click.echo("\nSample structure:")
            sample = dataset[0]
            for key, value in sample.items():
                if key != '_original':
                    if isinstance(value, str) and len(value) > 100:
                        value = value[:100] + "..."
                    elif isinstance(value, list):
                        value = f"[list with {len(value)} items]"
                    click.echo(f"  {key}: {value}")

        # Try to create evaluator
        evaluator = registry.create_evaluator(benchmark)
        if evaluator:
            click.echo("\nEvaluator created successfully")

            # Try formatting a sample
            if dataset:
                try:
                    evaluator.format_for_custom_metric(dataset[0])
                    click.echo("Sample formatted successfully for evaluation")
                except _EVALS_CLI_NONCRITICAL_EXCEPTIONS as e:
                    click.echo(f"Warning: Could not format sample: {e}", err=True)
        else:
            click.echo("Warning: Evaluator not available for this type", err=True)

    except _EVALS_CLI_NONCRITICAL_EXCEPTIONS as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


@cli.command()
def health():
    """Check evaluation system health including API configurations."""
    try:
        # Check evaluation manager
        manager = EvaluationManager()
        click.echo("✓ Evaluation manager initialized")

        # Check registry
        registry = get_registry()
        benchmarks = registry.list_benchmarks()
        click.echo(f"✓ Registry loaded with {len(benchmarks)} benchmarks")

        # Check database connection
        import sqlite3
        with sqlite3.connect(manager.db_path) as conn:
            cursor = conn.execute("SELECT COUNT(*) FROM sqlite_master WHERE type='table'")
            table_count = cursor.fetchone()[0]
            click.echo(f"✓ Database connected ({table_count} tables)")

        # Check API configurations
        apis = get_available_apis()
        configured_count = sum(1 for api in apis.values() if api['configured'])
        click.echo(f"✓ APIs: {configured_count}/{len(apis)} configured")

        if configured_count == 0:
            click.echo("\n⚠ Warning: No APIs are configured")
            click.echo("  Configure at least one API in Config_Files/config.txt")
        else:
            click.echo("\nConfigured APIs:")
            for api_name, info in apis.items():
                if info['configured']:
                    click.echo(f"  - {api_name} ({info['category']})")

        click.echo("\nSystem health: OK")

    except _EVALS_CLI_NONCRITICAL_EXCEPTIONS as e:
        click.echo(f"Error: {e}", err=True)
        sys.exit(1)


def main():
    """Entry point for the CLI."""
    cli(obj={})


if __name__ == '__main__':
    main()
