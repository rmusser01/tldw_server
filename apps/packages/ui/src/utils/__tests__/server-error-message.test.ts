import { describe, expect, it } from "vitest"
import { createServicePromptScopeChangedError } from "@/services/tldw/service-prompt-scope-error"
import {
  buildServerLogHint,
  describeConversationSettingsFailure,
  describeChatHistoryLoadError,
  describeChatRequestScopeChange,
  describeNotesAttachmentUploadFailures,
  describeNotesBulkWriteError,
  describeChatMetadataRequestError,
  describeChatRequestError,
  describeChatOrganizationRequestErrors,
  describeChatRestoreRequestErrors,
  describeChatSyncConflictError,
  describeClipPlaybackError,
  extractServerCorrelationId,
  formatServerRequestErrorToast,
  sanitizeServerErrorMessage
} from "../server-error-message"

describe("describeConversationSettingsFailure", () => {
  const translate = (_key: string, { defaultValue }: { defaultValue: string }) => defaultValue
  it.each([
    [new Error("chat_settings_device_save_failed"), "on this device"],
    [new Error("chat_settings_pending_changed"), "changed elsewhere"],
    [new Error("chat_settings_size_exceeded"), "too large"],
    [new Error("chat_settings_server_rejected", { cause: { status: 403 } }), "permission"],
    [{ status: 401, message: "private response" }, "Sign in again"],
    [new Error("private response"), "Couldn't confirm"]
  ] as const)("explains %o without echoing internal details", (error, expected) => {
    const message = describeConversationSettingsFailure(error, "apply", translate)
    expect(message).toContain(expected)
    expect(message).not.toMatch(/chat_settings|private response/)
  })
})

describe("describeNotesBulkWriteError", () => {
  const translate = (_key: string, { defaultValue }: { defaultValue: string }) => defaultValue

  it("gives one specific hint for matching causes and a check-first hint for mixed outcomes", () => {
    const limited = { status: 429, message: "internal request" }
    const warning = (errors: unknown[]) => describeNotesBulkWriteError(errors, "Unconfirmed.", translate, "reviewTrashMoves")
    expect(warning([limited, limited])).toBe("Unconfirmed. Wait a moment and try again.")
    for (const errors of [[limited, undefined], [{ status: 403 }, limited], [new Error("private detail")]]) {
      expect(warning(errors)).toBe("Unconfirmed. Check Notes and Trash before trying again.")
    }
  })
})

describe("describeChatSyncConflictError", () => {
  const translate = (_key: string, { defaultValue }: { defaultValue: string }) => defaultValue

  it.each([
    [{ status: 403, detail: { code: "device_revoked" } }, "This device no longer has permission to sync."],
    [{ status: 409, details: { detail: { code: "sync_consent_revision_stale" } } }, "Sync settings changed."],
    [{ status: 409, detail: { code: "conflict_already_resolved" } }, "This conflict was already resolved."],
    [createServicePromptScopeChangedError(), "The active server or account changed."],
    [{ status: 500 }, "Check both copies before trying again."]
  ] as const)("gives safe recovery for %j", (error, hint) => {
    const copy = describeChatSyncConflictError(Object.assign(new Error("private detail"), error), translate)
    expect(copy).toContain(hint)
    expect(copy).not.toContain("private detail")
  })
})

describe("describeChatHistoryLoadError", () => {
  const translate = (_key: string, { defaultValue }: { defaultValue: string }) => defaultValue

  it.each([
    [{ status: 401, message: "Internal request information" }, "Sign in again or check your API key in Settings."],
    ["server_chat_not_found", "Check whether the chat is still in History."],
    ["server_chat_access_denied", "Your account does not have permission for this action."],
    ["request_config_scope_changed", "The active server or account changed. Reopen the page and try again."],
    [createServicePromptScopeChangedError(), "The active server or account changed. Reopen the page and try again."],
    [{ status: 503 }, "Reopen this chat and try again."]
  ])("uses plain History recovery for %j", (error, description) => {
    expect(describeChatHistoryLoadError(error, translate)).toEqual({ message: "Could not load this chat.", description })
  })
})

describe("describeChatOrganizationRequestErrors", () => {
  const translate = (_key: string, { defaultValue, saved, total }: { defaultValue: string; saved?: number; total?: number }) =>
    defaultValue.replace("{{saved}}", String(saved)).replace("{{total}}", String(total))

  it("keeps confirmed counts and asks the user to check the folders after mixed failures", () => {
    const errors = [new AggregateError([{ status: 403 }, { status: 504 }])]
    expect(describeChatOrganizationRequestErrors(errors, translate, "folders", { saved: 1, total: 3 })).toEqual({
      copy: "Saved 1 of 3 folder changes. Check the selected chats' folders before trying again.",
      checkList: true
    })
  })

  it("prioritizes the account refusal when a tag batch also reports a timeout", () => {
    const errors = [{ status: 504 }, createServicePromptScopeChangedError()]
    expect(describeChatOrganizationRequestErrors(errors, translate, "tags", { saved: 0, total: 2 })).toEqual({
      copy: "Could not confirm the tag updates. The active server or account changed. Reopen the page and try again.",
      checkList: false
    })
  })
})

describe("describeChatMetadataRequestError", () => {
  const translate = (_key: string, { defaultValue }: { defaultValue: string }) => defaultValue

  it.each([
    [{ status: 409 }, "This chat changed on the server. Refresh and try again."],
    [{ status: 409, details: { detail: { error_code: "sync_server_frontend_client_private_disabled" } } }, "This chat cannot be edited with its current synchronization settings."],
    [{ status: 503, details: { detail: { error_code: "sync_server_origin_materialization_failed" } } }, "The server accepted the chat change. Chat history could not be updated. Refresh Chat history and check the saved chat before trying again."],
    [{ status: 409, details: { detail: { error_code: "sync_server_origin_idempotency_conflict" } } }, "Could not confirm the chat title change. Refresh Chat history and check the saved chat before trying again."],
    [{ status: 401 }, "Could not confirm the chat title change. Sign in again or check your API key in Settings."]
  ])("uses the recovery for a chat metadata response (%j)", (error, copy) => {
    expect(describeChatMetadataRequestError(error, translate, "title")).toBe(copy)
  })
})

describe("describeChatRestoreRequestErrors", () => {
  const translate = (_key: string, { defaultValue }: { defaultValue: string }) => defaultValue

  it("keeps the shared sign-in guidance when several restores were refused for the same reason", () => {
    const errors = [{ status: 401, message: "first response" }, { status: 401, message: "second response" }]
    expect(describeChatRestoreRequestErrors(errors, translate, { undo: true })).toBe(
      "Could not confirm the undo. Sign in again or check your API key in Settings."
    )
  })

  it("asks the user to check the outcome when the failures have different recovery steps", () => {
    const errors = [{ status: 401 }, new TypeError("Failed to fetch")]
    expect(describeChatRestoreRequestErrors(errors, translate, { undo: true })).toBe(
      "Could not confirm the undo. Check what was restored before trying again."
    )
  })

  it("uses Restore wording when mixed failures came from Trash", () => {
    const errors = [{ status: 409, message: "private response" }, new TypeError("Failed to fetch")]
    expect(describeChatRestoreRequestErrors(errors, translate)).toBe(
      "Could not confirm the chat restore. Check what was restored before trying again."
    )
  })
})

describe("local audio recovery", () => {
  const translate = (_key: string, { defaultValue }: { defaultValue: string }) => defaultValue

  it("offers another player when the browser can't open a saved clip", () => {
    const error = new DOMException("Private file path", "NotSupportedError")
    expect(describeClipPlaybackError(error, translate)).toBe(
      "Could not play this clip. Download it and open it in another audio player."
    )
  })
})

describe("describeChatRequestError", () => {
  const translate = (_key: string, { defaultValue }: { defaultValue: string }) => defaultValue

  it.each([
    ["chat_creation_unconfirmed", "Server save unconfirmed"],
    ["chat_creation_recovery_unavailable", "Creation recovery could not be read"]
  ])("gives safe recovery for %s without encouraging duplicate sends", (code, expected) => {
    const failure = Object.assign(new Error("private attempted message"), { code })
    const copy = describeChatRequestError(failure, translate)
    expect(copy).toContain(expected)
    expect(copy).not.toContain("private attempted message")
    expect(copy).not.toContain("Try again.")
  })
})

describe("formatServerRequestErrorToast", () => {
  const translate = (_key: string, { defaultValue }: { defaultValue: string }) => defaultValue

  it.each([
    [401, "Sign in again or check your API key in Settings."],
    [403, "Your account does not have permission for this action."],
    [413, "Try again with less content."],
    [429, "Wait a moment and try again."],
    [503, "Try again."]
  ])("provides plain recovery for HTTP %s without including the response message", (status, hint) => {
    const error = Object.assign(new Error("Request failed (GET /api/v1/notes)"), { status })
    expect(formatServerRequestErrorToast(error, "Could not load notes.", translate)).toBe(
      `Could not load notes. ${hint}`
    )
  })

  it("suggests checking the connection when the server cannot be reached", () => {
    expect(formatServerRequestErrorToast(new TypeError("Failed to fetch"), "Could not load notes.", translate)).toBe(
      "Could not load notes. Check the server connection and try again."
    )
  })

  it("uses safe recovery text for unknown failures", () => {
    expect(formatServerRequestErrorToast({ detail: "internal_failure" }, "Could not load notes.", translate)).toBe(
      "Could not load notes. Try again."
    )
  })

  it.each([
    "request_config_scope_changed",
    new Error("request_config_scope_changed"),
    { message: "request_config_scope_changed" },
    { detail: { error_code: "request_config_scope_changed" } },
    { status: 412, detail: { error_code: "request_config_scope_changed" } },
    { code: "request_config_scope_changed" },
    new Error("wrapper", { cause: createServicePromptScopeChangedError() })
  ])("recognizes an exact scope change in a request failure (%#)", error => {
    expect(formatServerRequestErrorToast(error, "Could not load notes.", translate)).toBe(
      "Could not load notes. The active server or account changed. Reopen the page and try again."
    )
  })

  it("keeps HTTP guidance when the status contradicts a legacy code", () => {
    expect(formatServerRequestErrorToast({ status: 413, code: "request_config_scope_changed" }, "Failed.", translate))
      .toBe("Failed. Try again with less content.")
  })

  it("uses the shared hint for Notes uploads without treating a bare code as proof of a refused chat send", () => {
    const code = "request_config_scope_changed"
    expect(describeNotesAttachmentUploadFailures([code], translate)).toContain("The active server or account changed.")
    expect(describeChatRequestScopeChange(code, translate, true)).toBeNull()
  })

  it("does not infer a scope change from arbitrary response text", () => {
    expect(formatServerRequestErrorToast(new Error("details request_config_scope_changed"), "Failed.", translate))
      .toBe("Failed. Try again.")
  })

  it("maps a structured request scope change to clear recovery instructions", () => {
    expect(formatServerRequestErrorToast(
      createServicePromptScopeChangedError(),
      "Could not load notes.",
      translate
    )).toBe(
      "Could not load notes. The active server or account changed. Reopen the page and try again."
    )
  })
})

describe("sanitizeServerErrorMessage", () => {
  it("redacts API endpoints and filesystem paths", () => {
    const message = sanitizeServerErrorMessage(
      "Request failed: 500 GET /api/v1/chatbooks/export (/Users/macbook-dev/secrets/config.yml)",
      "fallback message"
    )

    expect(message).toContain("GET [server-endpoint]")
    expect(message).toContain("[redacted-path]")
    expect(message).not.toContain("/api/v1/chatbooks/export")
    expect(message).not.toContain("/Users/macbook-dev/secrets/config.yml")
  })

  it("redacts standalone API endpoints with query strings", () => {
    const message = sanitizeServerErrorMessage(
      "/api/v1/chats?limit=50&token=sk_chat_secret returned 404",
      "fallback message"
    )

    expect(message).toContain("[server-endpoint]")
    expect(message).not.toContain("/api/v1/chats")
    expect(message).not.toContain("sk_chat_secret")
  })

  it("redacts full server URLs", () => {
    const message = sanitizeServerErrorMessage(
      "POST https://localhost:8000/api/v1/chatbooks/import failed",
      "fallback message"
    )

    expect(message).toContain("[server-url]")
    expect(message).not.toContain("https://localhost:8000")
  })

  it("redacts token-like secrets", () => {
    const message = sanitizeServerErrorMessage(
      "Request failed token=sk_secret_inline Authorization: Bearer sk-secret-inline api_key=api_secret_value",
      "fallback message"
    )

    expect(message).toContain("token=[redacted-secret]")
    expect(message).toContain("api_key=[redacted-secret]")
    expect(message).not.toContain("sk_secret_inline")
    expect(message).not.toContain("sk-secret-inline")
    expect(message).not.toContain("api_secret_value")
  })

  it("redacts prefixed assignment-style secret keys", () => {
    const message = sanitizeServerErrorMessage(
      "access_token=access-secret refresh_token=refresh-secret client_secret=client-secret api-key=api-key-secret",
      "fallback"
    )

    expect(message).toContain("access_token=[redacted-secret]")
    expect(message).toContain("refresh_token=[redacted-secret]")
    expect(message).toContain("client_secret=[redacted-secret]")
    expect(message).toContain("api-key=[redacted-secret]")
    expect(message).not.toContain("access-secret")
    expect(message).not.toContain("refresh-secret")
    expect(message).not.toContain("client-secret")
    expect(message).not.toContain("api-key-secret")
  })

  it("uses fallback when error content is empty", () => {
    expect(sanitizeServerErrorMessage("", "fallback message")).toBe(
      "fallback message"
    )
  })

  it("extracts correlation ID from common backend error formats", () => {
    const correlationId = extractServerCorrelationId(
      "Request failed: 500 request_id=abc123-xyz789"
    )
    expect(correlationId).toBe("abc123-xyz789")
  })

  it("builds log hint with correlation ID when available", () => {
    const hint = buildServerLogHint(
      "error: correlation-id: req-456-789",
      "fallback hint"
    )
    expect(hint).toContain("req-456-789")
  })

  it("falls back to generic hint when no correlation ID exists", () => {
    expect(buildServerLogHint("Request failed: 500", "fallback hint")).toBe(
      "fallback hint"
    )
  })
})
