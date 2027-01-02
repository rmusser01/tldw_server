"""Public error descriptions shared by streaming and persisted evaluation evidence."""

PROVIDER_STREAM_ERROR_MESSAGES = {
    "provider_authentication_failed": "The selected provider credentials could not be authenticated.",
    "invalid_provider_credentials": "The selected provider credentials are invalid.",
    "missing_provider_credentials": "The selected provider credentials are not configured.",
    "credential_store_unavailable": "Provider credential storage is temporarily unavailable.",
    "credential_scope_revoked": "The selected provider credential scope is no longer available.",
    "provider_disabled": "The selected provider is disabled by administrator policy.",
    "model_not_allowed": (
        "The selected model is not offered on the server's key for this provider. Your own provider key may serve it."
    ),
    "model_denied": "The selected model is disabled by administrator policy.",
    "provider_configuration_invalid": "The selected provider configuration is invalid.",
    "invalid_provider_request": "The request is not valid for the selected provider.",
    "model_not_available": "The selected model is not available for this provider.",
    "provider_model_inventory_unavailable": (
        "The provider's model list could not be checked right now, so the model could not be confirmed. "
        "Try again shortly."
    ),
    "provider_unavailable": "The chat service provider is currently unavailable.",
    "provider_rate_limited": "The selected provider reached a rate limit or quota.",
    "provider_output_limit": (
        "The model reached its output token limit before producing a final answer. "
        "Increase the output token limit and try again."
    ),
}
