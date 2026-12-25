"""Process-local counters for successful llama.cpp operations and failed attempts."""


def new_llamacpp_metrics() -> dict[str, int | float]:
    """Return independent counters with the public metrics endpoint's keys."""
    return {
        "starts": 0,
        "stops": 0,
        "start_errors": 0,
        "readiness_time_sum": 0.0,
        "readiness_count": 0,
        "inference_count": 0,
        "inference_error_count": 0,
        "inference_time_sum": 0.0,
    }
