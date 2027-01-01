// @vitest-environment jsdom
import React from "react"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import {
  exportSemanticTracesJson,
  getSemanticTraceMode,
  getSemanticTraces,
  purgeSemanticTraces,
  recordSemanticTrace,
  setSemanticTraceMode
} from "@/services/tldw/semantic-trace-store"
import { PlaygroundSemanticTraceControls } from "@/components/Option/Playground/PlaygroundSemanticTraceControls"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, defaultValueOrOptions?: unknown) =>
      typeof defaultValueOrOptions === "string"
        ? defaultValueOrOptions
        : typeof defaultValueOrOptions === "object" &&
            defaultValueOrOptions !== null &&
            "defaultValue" in defaultValueOrOptions
          ? String(
              (defaultValueOrOptions as { defaultValue?: unknown })
                .defaultValue || key
            )
          : key
  })
}))

describe("Horizon 2.6: Safe/Full Semantic Trace Capture (D04-D06)", () => {
  beforeEach(async () => {
    setSemanticTraceMode("off")
    await purgeSemanticTraces()
  })

  afterEach(async () => {
    cleanup()
    setSemanticTraceMode("off")
    await purgeSemanticTraces()
  })

  it("scrubs credentials in BOTH Safe and Full modes, redacts bodies & PII in Safe, and supports export/purge", async () => {
    const samplePayload = {
      model: "gpt-4o",
      authorization: "Bearer super-secret-jwt-token",
      api_key: "sk-live1234567890abcdef",
      headers: {
        "x-api-key": "raw-api-key-value"
      },
      messages: [
        {
          role: "user",
          content: "Email me at alice@example.com with sk-secret1234567890"
        }
      ],
      note: "Contact alice@example.com or 555-123-4567"
    }

    // Off mode records nothing
    expect(
      recordSemanticTrace({
        endpoint: "/api/v1/chat/completions",
        method: "POST",
        requestBody: samplePayload
      })
    ).toBeNull()

    // Safe mode scrubs credentials, bodies, AND PII
    setSemanticTraceMode("safe")
    const safeRow = recordSemanticTrace({
      conversationKey: "conv-1",
      messageId: "msg-1",
      attemptId: "att-1",
      transitionKind: "send",
      endpoint: "/api/v1/chat/completions",
      method: "POST",
      requestBody: samplePayload
    })
    expect(safeRow).not.toBeNull()
    const safeJson = JSON.stringify(safeRow?.requestSummary)
    expect(safeJson).not.toContain("super-secret-jwt-token")
    expect(safeJson).not.toContain("sk-live1234567890abcdef")
    expect(safeJson).not.toContain("raw-api-key-value")
    expect(safeJson).not.toContain("alice@example.com")
    expect(safeJson).not.toContain("555-123-4567")
    expect(safeJson).toContain("[REDACTED_BODY:")
    expect(safeJson).toContain("[REDACTED_CREDENTIAL]")

    // Full mode retains bodies while STILL scrubbing all credentials unconditionally
    setSemanticTraceMode("full")
    const fullRow = recordSemanticTrace({
      conversationKey: "conv-1",
      messageId: "msg-2",
      transitionKind: "regenerate",
      endpoint: "/api/v1/chat/completions",
      method: "POST",
      requestBody: samplePayload
    })
    const fullJson = JSON.stringify(fullRow?.requestSummary)
    expect(fullJson).not.toContain("super-secret-jwt-token")
    expect(fullJson).not.toContain("sk-live1234567890abcdef")
    expect(fullJson).not.toContain("sk-secret1234567890")
    expect(fullJson).not.toContain("raw-api-key-value")
    expect(fullJson).toContain("Email me at alice@example.com")

    // Export & purge
    const exported = JSON.parse(exportSemanticTracesJson())
    expect(exported.count).toBe(2)
    await purgeSemanticTraces()
    expect(getSemanticTraces()).toHaveLength(0)
  })

  it("requires explicit interactive confirmation before enabling Full trace mode and leaves mode unchanged on Cancel", () => {
    render(<PlaygroundSemanticTraceControls />)
    expect(screen.getByTestId("inspector-semantic-traces")).toHaveClass("text-caption")
    expect(screen.getByText("Semantic traces")).toHaveClass("text-body")
    expect(getSemanticTraceMode()).toBe("off")

    fireEvent.click(screen.getByTestId("trace-mode-safe"))
    expect(getSemanticTraceMode()).toBe("safe")

    // Clicking Full opens confirmation dialog without switching mode yet
    fireEvent.click(screen.getByTestId("trace-mode-full"))
    expect(screen.getByRole("alertdialog")).toHaveTextContent(
      "Full mode records prompt and tool payload bodies locally on this device."
    )
    expect(getSemanticTraceMode()).toBe("safe")

    // Cancel keeps Safe active
    fireEvent.click(screen.getByTestId("trace-full-cancel"))
    expect(getSemanticTraceMode()).toBe("safe")

    // Confirm activates Full
    fireEvent.click(screen.getByTestId("trace-mode-full"))
    fireEvent.click(screen.getByTestId("trace-full-confirm"))
    expect(getSemanticTraceMode()).toBe("full")
  })
})
