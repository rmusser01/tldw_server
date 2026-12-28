#######################################################################################################################
#
# Evaluations_Benchmarks_tab.py
#
# Description: This file contains the code to evaluate the generated text using G-Eval metric.
#
# Scripts taken from https://github.com/microsoft/promptflow/tree/main/examples/flows/evaluation/eval-summarization and modified.
#
import inspect
import json
import logging
import re
from time import monotonic
from typing import Any, Callable, Optional

from loguru import logger
from tenacity import (
    Retrying,
    after_log,
    before_sleep_log,
    retry_if_exception,
    stop_after_attempt,
    stop_after_delay,
    wait_random_exponential,
)

from tldw_Server_API.app.core.Chat.Chat_Deps import (
    ChatAPIError,
    ChatAuthenticationError,
    ChatBadRequestError,
    ChatConfigurationError,
)
from tldw_Server_API.app.core.Chat.chat_helpers import extract_response_content
from tldw_Server_API.app.core.config import load_comprehensive_config
from tldw_Server_API.app.core.custom_openai_providers import custom_openai_provider_number
from tldw_Server_API.app.core.Evaluations.scoring import geval_scale_max
from tldw_Server_API.app.core.exceptions import (
    LLMPolicyRefusal,
    LLMQuotaExceededError,
    is_missing_credentials_error,
    raise_detached_error,
)
from tldw_Server_API.app.core.LLM_Calls.adapter_utils import (
    ensure_app_config,
    normalize_provider,
    provider_auth_is_resolved,
    resolve_provider_model,
    split_system_message,
)
from tldw_Server_API.app.core.LLM_Calls.gateway import perform_chat_api_call
from tldw_Server_API.app.core.LLM_Calls.provider_metadata import (
    list_registered_providers,
    provider_requires_api_key,
)
from tldw_Server_API.app.core.Provider_Credentials.provider_credential_runtime import (
    PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY,
    ProviderCallCredentials,
    is_runtime_issued_provider_call_credentials,
)

#######################################################################################################################
#
# Start of G-Eval.py

logger = logger

# Use the centralized config loading instead of hardcoded path
config = load_comprehensive_config()


def _validate_provider_credentials(
    provider: str,
    provider_credentials: ProviderCallCredentials | None,
) -> ProviderCallCredentials | None:
    """Reject forged or cross-provider runtime capabilities."""

    if provider_credentials is None:
        return None
    if not is_runtime_issued_provider_call_credentials(
        provider_credentials,
        provider=provider,
    ):
        raise ChatConfigurationError(
            provider=provider,
            message="Provider credential context is invalid.",
        )
    return provider_credentials


def _call_adapter_text(
    *,
    api_endpoint: str,
    messages_payload: list[dict[str, Any]],
    temperature: Optional[float] = None,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    user: Optional[str] = None,
    app_config: Optional[dict[str, Any]] = None,
    credentials_resolved: bool = False,
    provider_credentials: ProviderCallCredentials | None = None,
    timeout: Optional[float] = None,
    **extra_kwargs: Any,
) -> str:
    provider = normalize_provider(api_endpoint)
    if not provider:
        raise ChatConfigurationError(provider=api_endpoint, message="LLM provider is required.")
    provider_credentials = _validate_provider_credentials(
        provider,
        provider_credentials,
    )
    if (
        credentials_resolved
        and provider_credentials is None
        and provider_requires_api_key(provider)
        and not provider_auth_is_resolved(provider, api_key=api_key, app_config=app_config, credentials_resolved=True)
    ):
        # "Resolved" with no handle and no key must not fall back to the server's key (the gateway would resolve one).
        raise ChatConfigurationError(provider=provider, message="API key is required for provider.")
    extra_kwargs.pop("llm_surface", None)  # R10
    system_message, cleaned_messages = split_system_message(messages_payload or [])
    if provider_credentials is not None:
        extra_kwargs[PROVIDER_CALL_CREDENTIALS_CONTEXT_KEY] = provider_credentials
        # The gateway reads an own key's model only from its config section; keep DEFAULT_MODEL_<PROVIDER> (R6).
        model = model or resolve_provider_model(provider, provider_credentials.app_config or {})
    # The judge scores the evaluated output: exempt as ``internal.eval_judge`` (owner 2026-11-26), since moderating
    # the judge's input or output would change the scores.
    response = perform_chat_api_call(
        api_provider=provider,
        messages=cleaned_messages,
        system_message=system_message,
        model=model,
        api_key=api_key,
        temperature=temperature,
        user=user,
        app_config=app_config,
        timeout=timeout,
        **extra_kwargs,
        llm_surface="internal.eval_judge",
    )
    content = extract_response_content(response)
    return content if isinstance(content, str) else ""


def aggregate(
    fluency_list: list[float],
    consistency_list: list[float],
    relevance_list: list[float],
    coherence_list: list[float],
) -> dict[str, float]:
    """
    Takes list of scores for 4 dims and outputs average for them.

    Args:
        fluency_list (List(float)): list of fluency scores
        consistency_list (List(float)): list of consistency scores
        relevance_list (List(float)): list of relevance scores
        coherence_list (List(float)): list of coherence scores

    Returns:
        Dict[str, float]: Returns average scores
    """
    average_fluency = sum(fluency_list) / len(fluency_list)
    average_consistency = sum(consistency_list) / len(consistency_list)
    average_relevance = sum(relevance_list) / len(relevance_list)
    average_coherence = sum(coherence_list) / len(coherence_list)

    log_metric("average_fluency", average_fluency)
    log_metric("average_consistency", average_consistency)
    log_metric("average_relevance", average_relevance)
    log_metric("average_coherence", average_coherence)

    return {
        "average_fluency": average_fluency,
        "average_consistency": average_consistency,
        "average_relevance": average_relevance,
        "average_coherence": average_coherence,
    }

def run_geval(
    transcript: str,
    summary: str,
    api_key: str,
    api_name: Optional[str] = None,
    save: bool = False,
    user_identifier: Optional[str] = None,
    model: Optional[str] = None,
    app_config: Optional[dict[str, Any]] = None,
    credentials_resolved: bool = False,
    provider_credentials: ProviderCallCredentials | None = None,
    *,
    strict: bool = False,
    metrics: list[str] | None = None,
    reference_summary: str | None = None,
) -> dict[str, Any]:
    """Score the requested rubrics, optionally comparing against a labeled reference."""
    provider = normalize_provider(api_name)
    provider_credentials = _validate_provider_credentials(
        provider,
        provider_credentials,
    )
    if provider_credentials is not None:
        api_key = provider_credentials.api_key
        app_config = provider_credentials.app_config
        credentials_resolved = True
    try:
        validate_inputs(
            transcript,
            summary,
            api_name,
            api_key,
            app_config=app_config,
            credentials_resolved=credentials_resolved,
        )
    except ValueError as e:
        if strict:
            raise
        return unavailable_judgment(f"Validation error: {e}")

    prompts = {
        "coherence": """You will be given one summary written for a source document.

        Your task is to rate the summary on one metric.

        Please make sure you read and understand these instructions carefully. Please keep this document open while reviewing, and refer to it as needed.

        Evaluation Criteria:

        Coherence (1-5) - the collective quality of all sentences. We align this dimension with the DUC quality question of structure and coherence whereby "the summary should be well-structured and well-organized. The summary should not just be a heap of related information, but should build from sentence to a coherent body of information about a topic."

        Evaluation Steps:

        1. Read the source document carefully and identify the main topic and key points.
        2. Read the summary and compare it to the source document. Check if the summary covers the main topic and key points of the source document, and if it presents them in a clear and logical order.
        3. Assign a score for coherence on a scale of 1 to 5, where 1 is the lowest and 5 is the highest based on the Evaluation Criteria.


        Example:


        Source Document:

        {{Document}}

        Summary:

        {{Summary}}


        Evaluation Form (scores ONLY):

        - Coherence:""",
        "consistency": """You will be given a source document. You will then be given one summary written for this source document.

        Your task is to rate the summary on one metric.

        Please make sure you read and understand these instructions carefully. Please keep this document open while reviewing, and refer to it as needed.


        Evaluation Criteria:

        Consistency (1-5) - the factual alignment between the summary and the summarized source. A factually consistent summary contains only statements that are entailed by the source document. Annotators were also asked to penalize summaries that contained hallucinated facts.

        Evaluation Steps:

        1. Read the source document carefully and identify the main facts and details it presents.
        2. Read the summary and compare it to the source document. Check if the summary contains any factual errors that are not supported by the source document.
        3. Assign a score for consistency based on the Evaluation Criteria.


        Example:


        Source Document:

        {{Document}}

        Summary:

        {{Summary}}


        Evaluation Form (scores ONLY):

        - Consistency:""",
        "fluency": """You will be given one summary written for a source document.

        Your task is to rate the summary on one metric.

        Please make sure you read and understand these instructions carefully. Please keep this document open while reviewing, and refer to it as needed.


        Evaluation Criteria:

        Fluency (1-3): the quality of the summary in terms of grammar, spelling, punctuation, word choice, and sentence structure.

        - 1: Poor. The summary has many errors that make it hard to understand or sound unnatural.
        - 2: Fair. The summary has some errors that affect the clarity or smoothness of the text, but the main points are still comprehensible.
        - 3: Good. The summary has few or no errors and is easy to read and follow.


        Example:

        Summary:

        {{Summary}}


        Evaluation Form (scores ONLY):

        - Fluency (1-3):""",
        "relevance": """You will be given one summary written for a source document.

        Your task is to rate the summary on one metric.

        Please make sure you read and understand these instructions carefully. Please keep this document open while reviewing, and refer to it as needed.

        Evaluation Criteria:

        Relevance (1-5) - selection of important content from the source. The summary should include only important information from the source document. Annotators were instructed to penalize summaries which contained redundancies and excess information.

        Evaluation Steps:

        1. Read the summary and the source document carefully.
        2. Compare the summary to the source document and identify the main points of the source document.
        3. Assess how well the summary covers the main points of the source document, and how much irrelevant or redundant information it contains.
        4. Assign a relevance score from 1 to 5.


        Example:


        Source Document:

        {{Document}}

        Summary:

        {{Summary}}


        Evaluation Form (scores ONLY):

        - Relevance:"""
    }

    selected = list(prompts) if metrics is None else list(dict.fromkeys(metrics))
    if not selected or any(metric not in prompts for metric in selected):
        raise ValueError("Select at least one supported G-Eval metric")
    reference_material = None
    if reference_summary is not None:
        if not reference_summary.strip():
            if strict:
                raise ValueError("Reference summary cannot be empty")
            return unavailable_judgment("Validation error: the reference cannot be empty.")
        reference_material = json.dumps(
            {"source": transcript, "candidate": summary, "reference": reference_summary}, ensure_ascii=False,
        )

    scores = {}
    explanations = {}
    for metric in selected:
        prompt = prompts[metric]
        if reference_material is None:
            full_prompt = re.sub(
                r"{{(Document|Summary)}}", lambda match: transcript if match[1] == "Document" else summary, prompt,
            )
        else:
            full_prompt = (
                prompt.partition("Example:")[0].strip()
                + "\n\nGrade the candidate against the source and the supplied reference. "
                "Use the reference to check the intended answer and its coverage. Allow equivalent wording.\n\n"
                + reference_material
                + f"\n\nReturn only the {metric} score."
            )
        try:
            max_score = geval_scale_max(metric)
            score = geval_summarization(
                full_prompt,
                max_score,
                api_name if api_name is not None else provider,
                api_key,
                user_identifier=user_identifier,
                model=model,
                app_config=app_config,
                credentials_resolved=credentials_resolved,
                provider_credentials=provider_credentials,
            )
            if strict and not 1 <= score <= max_score:
                raise ValueError("G-Eval provider returned an invalid score")
            scores[metric] = score
            explanations[metric] = "Score based on the evaluation criteria."
        except (ChatAPIError, LLMPolicyRefusal, LLMQuotaExceededError):
            raise
        except Exception as e:
            if strict:
                raise
            logger.warning(
                "G-Eval provider call failed provider={} error_type={}",
                normalize_provider(api_name),
                type(e).__name__,
            )
            return unavailable_judgment("Provider evaluation failed.")

    avg_scores = {f"average_{metric}": score for metric, score in scores.items()}
    for name, value in avg_scores.items():
        log_metric(name, value)
    results = {
        "scores": scores,
        "average_scores": avg_scores
    }
    logging.debug("Results: %s", results)

    if save:
        logging.debug("Saving results to geval_results.json")
        save_eval_results(results)
        logging.debug("Results saved to geval_results.json")

    return {
        "metrics": scores,
        "average_score": sum(scores.values()) / len(scores),
        "assessment": "G-Eval scores: " + ", ".join(f"{key}: {value:.2f}" for key, value in scores.items()),
        "explanations": explanations,
    }


def unavailable_judgment(assessment: str) -> dict[str, Any]:
    """An unsuccessful judgment carries no measured scores."""
    return {"status": "error", "metrics": {}, "average_score": None, "assessment": assessment, "explanations": {}}


def _is_transient_judge_error(error: BaseException) -> bool:
    """Only temporary transport and upstream service errors qualify for a retry."""
    if isinstance(error, (ChatAuthenticationError, ChatConfigurationError, ChatBadRequestError)):
        return False
    return isinstance(error, ChatAPIError) and error.status_code in (408, 425, 429, 500, 502, 503, 504)


def parse_output(output: str, max: float) -> float:
    """Accept one numeric rubric score, optionally prefixed by its label."""
    matched = re.fullmatch(
        r"(?:(?:-\s*)?[A-Za-z][A-Za-z -]*(?:\s*\(1-[35]\))?:\s*)?([+-]?\d+(?:\.\d+)?)\.?",
        output.strip(),
    )
    if matched is None:
        raise ValueError("Expected a single numeric rubric score")
    score = float(matched[1])
    if not 1 <= score <= max:
        raise ValueError("Judge score is outside the rubric scale")
    return score


def geval_summarization(
    prompt_with_src_and_gen: str,
    max_score: float,
    api_endpoint: str,
    api_key: str,
    user_identifier: Optional[str] = None,
    model: Optional[str] = None,
    app_config: Optional[dict[str, Any]] = None,
    credentials_resolved: bool = False,
    provider_credentials: ProviderCallCredentials | None = None,
) -> float:
    provider = normalize_provider(api_endpoint)
    provider_credentials = _validate_provider_credentials(
        provider,
        provider_credentials,
    )
    if provider_credentials is not None:
        api_key = provider_credentials.api_key
        app_config = provider_credentials.app_config
        credentials_resolved = True
    model = model or get_model_from_config(
        api_endpoint,
        app_config,
        allow_global_fallback=not credentials_resolved,
    )
    if credentials_resolved and not model:
        raise ValueError("Model is required for resolved provider credentials")

    deadline_seconds = 30
    deadline = monotonic() + deadline_seconds
    backoff = wait_random_exponential(multiplier=1, min=1, max=4)
    for attempt in Retrying(
        reraise=True,
        before_sleep=before_sleep_log(logger, logging.INFO),
        after=after_log(logger, logging.INFO),
        wait=lambda state: min(backoff(state), max(0.0, deadline - monotonic())),
        stop=stop_after_attempt(3) | stop_after_delay(deadline_seconds),
        retry=retry_if_exception(_is_transient_judge_error),
    ):
        with attempt:
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise ChatAPIError(message="Provider evaluation timed out.", status_code=504, provider=provider)
            try:
                response = _call_adapter_text(
                    api_endpoint=api_endpoint,
                    messages_payload=[
                        {"role": "system", "content": "You are a helpful AI assistant"},
                        {"role": "user", "content": prompt_with_src_and_gen},
                    ],
                    api_key=api_key,
                    temperature=0.7,
                    model=model,
                    user=user_identifier,
                    app_config=app_config,
                    credentials_resolved=credentials_resolved,
                    provider_credentials=provider_credentials,
                    timeout=remaining,
                )
            except ChatAuthenticationError as exc:
                raise_detached_error(ChatAuthenticationError(provider=provider, status_code=exc.status_code))
            except ChatConfigurationError as exc:
                # The rewrap drops the message, so a missing key reported in prose keeps its code here.
                error_code = "missing_provider_credentials" if is_missing_credentials_error(exc) else exc.error_code
                raise_detached_error(ChatConfigurationError(provider=provider, error_code=error_code))
            except ChatBadRequestError:
                raise_detached_error(ChatBadRequestError(provider=provider))
            except ChatAPIError as exc:
                upstream_status = getattr(exc, "status_code", 502)
                if type(upstream_status) is not int or not 100 <= upstream_status <= 599:
                    upstream_status = 502
                raise_detached_error(ChatAPIError(
                    message="Provider evaluation request failed.", status_code=upstream_status, provider=provider,
                ))
            except (LLMPolicyRefusal, LLMQuotaExceededError):
                raise
            except (ConnectionError, TimeoutError):
                raise_detached_error(ChatAPIError(
                    message="Provider evaluation transport failed.", status_code=503, provider=provider,
                ))

    try:
        return parse_output(response, max_score)
    except ValueError:
        raise_detached_error(ChatAPIError(
            message="The evaluation provider returned an invalid score.", status_code=502, provider=provider,
        ))


def get_model_from_config(
    api_name: str,
    app_config: Optional[dict[str, Any]] = None,
    *,
    allow_global_fallback: bool = True,
) -> str:
    cfg = ensure_app_config(app_config)
    resolved = resolve_provider_model(api_name, cfg)
    if resolved:
        return resolved
    if not allow_global_fallback:
        return ""
    try:
        model = config.get('models', api_name)
    except Exception:
        model = None
    if isinstance(model, dict):
        return model.get('name', str(model))
    return str(model) if model is not None else ""

def aggregate_llm_scores(llm_responses: list[str], max_score: float) -> float:
    """Parse and average valid scores from the generated responses of
    the G-Eval LLM call.

    Args:
        llm_responses (List[str]): List of scores from multiple LLMs
        max_score (float): The maximum score allowed.

    Returns:
        float: The average of all the valid scores
    """
    all_scores = []
    error_count = 0
    for generated in llm_responses:
        try:
            parsed = parse_output(generated, max_score)
            all_scores.append(parsed)
        except ValueError as e:
            logger.warning(e)
            error_count += 1
    if error_count:
        logger.warning(f"{error_count} out of 20 scores were discarded due to corrupt g-eval generation")
    score = sum(all_scores) / len(all_scores)
    return score


def validate_inputs(
    document: str,
    summary: str,
    api_name: str | None,
    api_key: str | None,
    *,
    app_config: Optional[dict[str, Any]] = None,
    credentials_resolved: bool = False,
) -> None:
    """
    Validate inputs for the G-Eval function.

    Args:
        document (str): The source document
        summary (str): The summary to evaluate
        api_name (str): The name of the API to use
        api_key (str): The API key

    Raises:
        ValueError: If any of the inputs are invalid
        ChatConfigurationError: ``missing_provider_credentials`` when the provider needs a key and none is given
    """
    if not document.strip():
        raise ValueError("Source document cannot be empty")
    if not summary.strip():
        raise ValueError("Summary cannot be empty")
    if not isinstance(api_name, str) or not api_name.strip():
        raise ValueError(f"Unsupported API: {api_name}")
    api_provider_key = normalize_provider(api_name)
    allowed_apis = set(list_registered_providers())
    if api_provider_key not in allowed_apis and custom_openai_provider_number(api_provider_key) is None:
        raise ValueError(f"Unsupported API: {api_name}")

    if provider_requires_api_key(api_provider_key) and not provider_auth_is_resolved(
        api_provider_key,
        api_key=api_key,
        app_config=app_config,
        credentials_resolved=credentials_resolved,
    ):
        raise ChatConfigurationError(
            provider=api_provider_key,
            message=f"API key is required for {api_name}. Please provide a valid API key.",
            error_code="missing_provider_credentials",
        )


def detailed_api_error(api_name: str, error: Exception) -> str:
    """
    Generate a detailed error message for API failures.

    Args:
        api_name (str): The name of the API that failed
        error (Exception): The exception that was raised

    Returns:
        str: A detailed error message
    """
    return (
        f"API Failure: {normalize_provider(api_name)}\n"
        f"Error Type: {type(error).__name__}\n"
        "Please check the provider configuration and try again."
    )


def save_eval_results(results: dict[str, Any], filename: str = "geval_results.json", *, announce: bool = True) -> None:
    """
    Save evaluation results to a JSON file.

    Args:
        results (Dict[str, Any]): The evaluation results
        filename (str): The name of the file to save results to
        announce (bool): Print a confirmation for standalone callers.
    """
    with open(filename, "w") as f:
        json.dump(results, f, indent=2)
    if announce:
        print(f"Results saved to {filename}")




#
#
#######################################################################################################################
#
# Taken from: https://github.com/microsoft/promptflow/blob/b5a68f45e4c3818a29e2f79a76f2e73b8ea6be44/src/promptflow-core/promptflow/_core/metric_logger.py

class MetricLoggerManager:
    _instance = None

    def __init__(self):
        self._metric_loggers = []

    @staticmethod
    def get_instance() -> "MetricLoggerManager":
        if MetricLoggerManager._instance is None:
            MetricLoggerManager._instance = MetricLoggerManager()
        return MetricLoggerManager._instance

    def log_metric(self, key, value, variant_id=None):
        for logger in self._metric_loggers:
            if len(inspect.signature(logger).parameters) == 2:
                logger(key, value)  # If the logger only accepts two parameters, we don't pass variant_id
            else:
                logger(key, value, variant_id)

    def add_metric_logger(self, logger_func: Callable):
        existing_logger = next((logger for logger in self._metric_loggers if logger is logger_func), None)
        if existing_logger:
            return
        if not callable(logger_func):
            return
        sign = inspect.signature(logger_func)
        # We accept two kinds of metric loggers:
        # def log_metric(k, v)
        # def log_metric(k, v, variant_id)
        if len(sign.parameters) not in [2, 3]:
            return
        self._metric_loggers.append(logger_func)

    def remove_metric_logger(self, logger_func: Callable):
        self._metric_loggers.remove(logger_func)


def log_metric(key, value, variant_id=None):
    """Log a metric for current promptflow run.

    :param key: Metric name.
    :type key: str
    :param value: Metric value.
    :type value: float
    :param variant_id: Variant id for the metric.
    :type variant_id: str
    """
    MetricLoggerManager.get_instance().log_metric(key, value, variant_id)


def add_metric_logger(logger_func: Callable):
    MetricLoggerManager.get_instance().add_metric_logger(logger_func)


def remove_metric_logger(logger_func: Callable):
    MetricLoggerManager.get_instance().remove_metric_logger(logger_func)
#
# End of G-Eval.py
#######################################################################################################################
