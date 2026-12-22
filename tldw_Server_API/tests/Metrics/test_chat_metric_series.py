"""Exercise chat metric cardinality and snapshot semantics past the retention limit."""

from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from tldw_Server_API.app.api.v1.endpoints import metrics as endpoint
from tldw_Server_API.app.core.Chat import chat_metrics

pytestmark = [pytest.mark.asyncio, pytest.mark.integration]


@pytest.fixture(autouse=True)
def reset_samples():
    chat_metrics.reset_endpoint_metrics_snapshot()
    yield
    chat_metrics.reset_endpoint_metrics_snapshot()


async def test_exported_series_exclude_identifiers_while_traces_keep_correlation(monkeypatch):
    pytest.importorskip("opentelemetry.sdk.metrics")
    from opentelemetry.sdk.metrics import MeterProvider
    from opentelemetry.sdk.metrics.export import InMemoryMetricReader
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    monkeypatch.setenv("OTEL_SDK_DISABLED", "false")
    reader = InMemoryMetricReader()
    meters = MeterProvider(metric_readers=[reader])
    spans = InMemorySpanExporter()
    traces = TracerProvider()
    traces.add_span_processor(SimpleSpanProcessor(spans))
    telemetry = SimpleNamespace(get_meter=meters.get_meter, get_tracer=traces.get_tracer)
    monkeypatch.setattr(chat_metrics, "get_telemetry_manager", lambda: telemetry)
    monkeypatch.setattr(chat_metrics, "logger", MagicMock())
    collector = chat_metrics.ChatMetricsCollector()
    try:
        for i in range(300):
            detail = f"private-detail-{i}"
            async with collector.track_request(detail, detail, True, client_id=f"client-{i}"):
                async with collector.track_streaming(f"conversation-{i}") as stream:
                    stream.add_heartbeat()
                    stream.add_chunk()
                    stream.timeout()
            async with collector.track_database_operation(detail):
                pass
            collector.track_conversation(f"conversation-{i}", is_new=True)
            collector.track_conversation(f"conversation-{i}", is_new=False)
            collector.track_character_access(f"character-{i}", cache_hit=bool(i % 2))
            collector.track_message_saved(f"conversation-{i}", detail)
            collector.metrics.response_size_bytes.record(
                12, {"provider": detail, "model": detail, "streaming": "false"}
            )
            collector.track_moderation_input(f"user-{i}", detail, detail)
            collector.track_moderation_output(f"user-{i}", "block", category=detail)
            collector.track_moderation_stream_block(f"user-{i}", detail)
            collector.track_validation_failure(detail, f"invalid input {i}")
            collector.track_rate_limit(f"client-{i}")
            collector.track_auth_failure(detail)
            collector.track_transaction(False, retries=i + 1)
            collector.track_tokens(1, 2, detail, detail)
            collector.track_llm_call(detail, detail, 1.0, False, error_type=detail)
            collector.track_provider_fallback_success(detail, detail, streaming=True, queued=True)
            collector.track_run_first_rollout(
                presentation_variant=detail,
                cohort=detail,
                provider=detail,
                model=detail,
                streaming=True,
                eligible=False,
                ineligible_reason=detail,
            )
        scopes = reader.get_metrics_data().resource_metrics[0].scope_metrics
        points = {metric.name: metric.data.data_points for scope in scopes for metric in scope.metrics}
        assert {name: len(data) for name, data in points.items() if len(data) > 1} == {}
        assert points["chat_requests_total"][0].value == 300
        assert points["chat_streaming_heartbeats_total"][0].value == 300
        assert points["chat_streaming_chunks_total"][0].sum == 300
        assert points["chat_streaming_duration_seconds"][0].count == 300
        assert points["chat_messages_saved_total"][0].value == 300
        assert points["chat_validation_failures_total"][0].attributes["validation_type"] == "other"
        assert points["chat_response_size_bytes"][0].count == 300
        for data in points.values():
            labels = data[0].attributes
            assert not {"client_id", "conversation_id", "character", "user_id", "error"}.intersection(labels)
            assert not any(
                "private-detail-" in str(value) or "invalid input " in str(value) for value in labels.values()
            )
        finished = spans.get_finished_spans()
        assert {s.attributes["client_id"] for s in finished if s.name == "chat_request"} == {
            f"client-{i}" for i in range(300)
        }
        assert {s.attributes["conversation_id"] for s in finished if s.name == "streaming_response"} == {
            f"conversation-{i}" for i in range(300)
        }
    finally:
        meters.shutdown()
        traces.shutdown()


async def test_request_errors_group_unknown_exception_types_but_preserve_known_labels():
    collector = chat_metrics.ChatMetricsCollector()
    collector.metrics = MagicMock()
    collector.tracer = MagicMock()
    for i in range(300):
        error = type(f"DynamicError{i}", (Exception,), {})
        with pytest.raises(error):
            async with collector.track_request("OpenAI", "gpt-4", False, client_id=f"client-{i}"):
                raise error("private detail")

    expected = {"provider": "openai", "model": "gpt-4", "streaming": "False", "status": "error", "error_type": "other"}
    calls = collector.metrics.errors_total.add.call_args_list
    assert len(calls) == 300
    assert all(call.args == (1, expected) for call in calls)
    assert chat_metrics.get_endpoint_metrics_snapshot()["chat_errors_total"]["cumulative_total"] == 300

    with pytest.raises(TimeoutError):
        async with collector.track_request("OpenAI", "gpt-4", False):
            raise TimeoutError("ignored detail")
    assert collector.metrics.errors_total.add.call_args.args[1]["error_type"] == "timeouterror"


async def test_chat_endpoint_reports_cumulative_counters_and_rolling_distribution(monkeypatch):
    collector = chat_metrics.ChatMetricsCollector()
    monkeypatch.setattr(chat_metrics, "_chat_metrics_collector", collector)
    now = 0
    monkeypatch.setattr(chat_metrics, "time", SimpleNamespace(time=lambda: now))
    for i in range(1, 301):
        async with collector.track_request("openai", "gpt-4", False):
            now += i
            collector.track_conversation(str(i), is_new=True)
            collector.track_message_saved(str(i), "user")
            collector.track_tokens(i, 1, "gpt-4", "openai")

    metrics = (await endpoint.get_chat_metrics_endpoint())["metrics"]
    for name in ("chat_requests_total", "chat_conversations_created_total", "chat_messages_saved_total"):
        counter = metrics[name]
        assert counter["count"] == counter["sum"] == 300
        assert counter["cumulative_total"] == 300
        assert counter["window_count"] == counter["window_sum"] == 256

    for name in ("chat_request_duration_seconds", "chat_tokens_prompt"):
        distribution = metrics[name]
        assert "cumulative_total" not in distribution
        assert distribution["count"] == distribution["window_count"] == 256
        assert distribution["sum"] == distribution["window_sum"] == sum(range(45, 301))
        assert distribution["min"] == 45
        assert distribution["median"] == 172.5
        assert distribution["window_p95"] == 288
        assert distribution["latest"] == 300
    await endpoint.reset_metrics()
    assert (await endpoint.get_chat_metrics_endpoint())["metrics"] == {}
    with pytest.raises(ValueError):
        async with collector.track_request("openai", "gpt-4", False):
            raise ValueError("ignored detail")
    after = (await endpoint.get_chat_metrics_endpoint())["metrics"]
    assert after["chat_requests_total"]["cumulative_total"] == 1
    assert after["chat_errors_total"]["cumulative_total"] == 1
