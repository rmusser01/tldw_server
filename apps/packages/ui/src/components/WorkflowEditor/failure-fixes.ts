import type { WorkflowFailureSummary } from "@/types/workflow-editor"

/** A known failure with a one-click fix: what to tell the user and where to go. */
export interface FailureFix { text: string; linkLabel: string; to: string }

export const knownFailureFix = (failure?: WorkflowFailureSummary | null): FailureFix | null =>
  failure?.reason_code_core === "provider_credential_error"
    ? { text: "The model provider's API key is missing or was rejected. Add or update it, then run the workflow again.", linkLabel: "Open provider keys", to: "/settings/provider-keys" }
    : null
