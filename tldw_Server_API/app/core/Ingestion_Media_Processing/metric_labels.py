"""Bound ingestion dimensions before structured logging and registry recording."""

_DOCUMENT_FORMATS = {
    "docx",
    "rtf",
    "txt",
    "md",
    "markdown",
    "html",
    "htm",
    "xhtml",
    "json",
    "xml",
    "opml",
    "text",
}
# Deliberately independent of user-configured provider aliases and model paths.
_ALLOWED = {
    "api_name": {
        "anthropic",
        "aphrodite",
        "bedrock",
        "cohere",
        "deepseek",
        "google",
        "groq",
        "huggingface",
        "kobold",
        "llama.cpp",
        "local-llm",
        "mistral",
        "mlx",
        "moonshot",
        "novita",
        "ollama",
        "ooba",
        "openai",
        "openrouter",
        "poe",
        "qwen",
        "tabbyapi",
        "together",
        "vllm",
        "zai",
    },
    "parser": {
        parser + suffix
        for parser in ("pymupdf", "pymupdf4llm", "docling")
        for suffix in ("", "+mineru", "+ocr", "+ocr-appended")
    },
    "extractor": {"basic", "filtered", "markdown"},
    "status": {"Pending", "Success", "Warning", "Error", "Cancelled"},
    "model": {
        "tiny",
        "tiny.en",
        "base",
        "base.en",
        "small",
        "small.en",
        "medium",
        "medium.en",
        "large",
        "large-v1",
        "large-v2",
        "large-v3",
        "large-v3-turbo",
        "turbo",
        "distil-small.en",
        "distil-medium.en",
        "distil-large-v2",
        "distil-large-v3",
        "distil-large-v3.5",
        "parakeet",
        "canary",
        "qwen2audio",
        "qwen3-asr",
        "vibevoice",
    },
    "error": {
        "FileNotFoundError",
        "PermissionError",
        "IOError",
        "OSError",
        "ImportError",
        "ValueError",
        "TypeError",
        "RuntimeError",
        "TimeoutError",
        "ConnectionError",
        "UnicodeDecodeError",
        "PasswordError",
        "EmptyFileError",
        "FileDataError",
        "JSONDecodeError",
        "PandocMissing",
        "LLMPolicyRefusal",
        "UnexpectedError",
        "No transcription produced",
    },
}


def metric_format(value: str) -> str:
    """Keep an unknown file extension from creating its own metric family."""
    return value if value in _DOCUMENT_FORMATS else "other"


def ingestion_labels(**dimensions: object) -> dict[str, str]:
    """Accept known dimensions only, including a finite set of exception categories."""
    labels = {}
    for key, value in dimensions.items():
        if key not in _ALLOWED:
            continue
        if key == "error" and isinstance(value, BaseException):
            value = type(value).__name__
        if key in {"api_name", "model"} and isinstance(value, str):
            value = value.strip().lower()
            if key == "model" and value == "deepdml/faster-whisper-large-v3-turbo-ct2":
                value = "large-v3-turbo"
        labels[key] = value if isinstance(value, str) and value in _ALLOWED[key] else "other"
    return labels
