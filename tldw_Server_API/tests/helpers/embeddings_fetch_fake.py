"""Drive a fake ``httpx``-style client through ``http_client.fetch`` (TASK-13950.220).

The Google and Hugging Face embeddings adapters used to open ``create_client(...)`` and ``post``; they now call
``http_client.fetch(method="POST", ...)`` so the egress policy applies. Tests written against a fake client keep it:
``fetch_through(factory)`` returns a ``fetch`` that records each call's keyword arguments, opens ``factory`` with the
options ``create_client`` used to get, and posts through it.
"""

from __future__ import annotations

from typing import Any, Callable


def fetch_through(client_factory: Callable[..., Any], calls: list[dict[str, Any]] | None = None) -> Callable[..., Any]:
    """A fake ``http_client.fetch`` that posts through ``client_factory()`` and records its keyword arguments."""

    def fetch(**kwargs: Any) -> Any:
        if calls is not None:
            calls.append(kwargs)
        assert kwargs["method"] == "POST"
        client = client_factory(timeout=kwargs.get("timeout"), follow_redirects=kwargs.get("allow_redirects", True))
        post_kwargs = {"headers": kwargs.get("headers"), "json": kwargs.get("json")}
        if kwargs.get("params") is not None:  # the old client calls passed params only for the query-key retry
            post_kwargs["params"] = kwargs["params"]
        with client as opened:
            return opened.post(kwargs["url"], **post_kwargs)

    return fetch
