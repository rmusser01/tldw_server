import { describe, expect, it } from "vitest"
import { createServicePromptScopeChangedError } from "@/services/tldw/service-prompt-scope-error"

import {
  NativeHistoryContextRefusal,
  NativeHistorySettingsReadError,
  isStoppedNativeHistoryAction,
  nativeCharacterPreflightMessage,
  nativeRegenerationFeedback
} from "../native-character-preflight"

const t = (_key: string, fallback: string) => fallback

describe("Chat send-preflight notifications", () => {
  it.each([
    ["legacy error", new Error("request_config_scope_changed")],
    ["wrapped scope error", new Error("Saved chat could not continue", {
      cause: createServicePromptScopeChangedError()
    })]
  ])("explains a request scope change from %s", (_source, error) => {
    expect(nativeCharacterPreflightMessage(error, t)).toBe(
      "The chat or its connection changed. Check your server and sign-in, then open the chat or draft you want to use."
    )
  })

  it("preserves the specific recovery for an unverified conversation setup", () => {
    const error = new NativeHistorySettingsReadError(createServicePromptScopeChangedError(), () => true)
    expect(nativeCharacterPreflightMessage(error, t)).toBe(
      "Conversation settings could not be verified. Your message has not been sent. Reload this saved chat or try again."
    )
  })
})

describe("regeneration recovery guidance", () => {
  it.each([
    "native_history_persistence_unacknowledged",
    "invalid_history_admission",
    "invalid_history_settlement",
    "native_history_stream_interrupted",
    "unknown",
    "secret-token=do-not-display"
  ])("does not claim rollback or expose raw details for %s", (code) => {
    expect(nativeRegenerationFeedback(new Error(code), t)).toBe(
      "We could not confirm the new reply. Your original exchange and draft are kept. Reload this chat and review recovery before regenerating again."
    )
  })
  it.each(["message_changed", "stale_snapshot", "stale_selection", "retry_context_changed"])(
    "explains a retired %s without claiming that a send was rolled back",
    (code) => {
      expect(nativeRegenerationFeedback(new Error(code), t)).toBe(
        "The saved message or conversation changed. Your original exchange and draft are kept. Reload the intended chat before regenerating again."
      )
    }
  )
  it("recognizes an authenticated backend version conflict without showing response content", () => {
    expect(
      nativeRegenerationFeedback(
        {
          status: 409,
          details: {
            detail: { code: "version_conflict", message: "sensitive response" }
          }
        },
        t
      )
    ).toContain("saved message or conversation changed")
  })
  it.each([
    "unsupported_history_regeneration",
    "unsupported_history_model_images",
    "unsupported_history_custom_provider_body",
    "native_history_explicit_context_unsupported",
    "native_history_client_tools_unsupported",
    "native_history_explicit_model_provider_required",
    "native_history_persistence_required",
    "temporary_history_unavailable",
    "retry_prompt_unavailable",
    "native_history_setting_unsupported:numCtx"
  ])("guides unsupported %s setup without discarding the original", (code) => {
    expect(nativeRegenerationFeedback(new Error(code), t)).toBe(
      "This reply or its active setup does not support regeneration yet. Your original exchange and draft are kept. Review conversation and response settings or start a compatible saved chat."
    )
  })
  it("treats aborted native history actions and settings reads as user-stopped cancellations", () => {
    const controller = new AbortController()
    expect(isStoppedNativeHistoryAction(new Error("Aborted"), controller.signal)).toBe(false)
    controller.abort()
    expect(isStoppedNativeHistoryAction(new Error("Aborted"), controller.signal)).toBe(true)
    expect(
      isStoppedNativeHistoryAction(new NativeHistorySettingsReadError(new Error("aborted"), () => true), controller.signal)
    ).toBe(true)
    expect(isStoppedNativeHistoryAction(new Error("network_down"), controller.signal)).toBe(false)
  })
  it("certifies no new request only from the settings preflight boundary", () => {
    expect(
      nativeRegenerationFeedback(
        new NativeHistorySettingsReadError(new Error("private"), () => true),
        t
      )
    ).toBe(
      "Conversation settings could not be verified. No new reply was requested. Reload this saved chat or try again; your original exchange and draft are kept."
    )
  })
  it("recognizes an explicit server context refusal", () => {
    expect(
      nativeRegenerationFeedback(
        new NativeHistoryContextRefusal(new Error("private"), () => true),
        t
      )
    ).toBe(
      "The server refused regeneration because this saved chat uses unsupported context. Review the saved setup or start a compatible chat; your original exchange and draft are kept."
    )
  })
})

it("a raw branch-conflict name cannot certify that input was not added", () => {
  expect(
    nativeCharacterPreflightMessage(new Error("history_branch_changed"), t)
  ).toBeNull()
})

describe("saved-reply Continue guidance (CM-01)", () => {
  it.each([
    ["unsupported_history_continuation", "This reply can't be continued here."],
    ["unsupported_history_action_context", "This reply can't be continued here."],
    ["stale_selection", "Reload the chat before continuing the reply."],
    ["native_history_stream_interrupted", "We could not confirm the continued reply."]
  ])("explains %s in plain words about continuing", (code, expected) => {
    const text = nativeRegenerationFeedback(new Error(code), t, "continue")
    expect(text).toContain(expected)
    expect(text).toContain("original exchange and draft are kept")
    expect(text).not.toMatch(/regenerat/i)
  })
  it("reads a structured server refusal code without showing it", () => {
    const text = nativeRegenerationFeedback(
      { status: 409, details: { detail: { status: "unsupported_history_capability", code: "unsupported_history_continuation" } } },
      t,
      "continue"
    )
    expect(text).toContain("This reply can't be continued here.")
    expect(text).not.toContain("unsupported_history")
  })
})
