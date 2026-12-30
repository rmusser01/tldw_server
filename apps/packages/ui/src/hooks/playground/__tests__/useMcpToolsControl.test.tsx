import { renderHook } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"

import { useMcpToolsControl } from "../useMcpToolsControl"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallbackOrOptions?: unknown, maybeOptions?: Record<string, unknown>) => {
      let template = key
      let options: Record<string, unknown> | undefined
      if (typeof fallbackOrOptions === "string") {
        template = fallbackOrOptions
        options = maybeOptions
      } else if (
        fallbackOrOptions &&
        typeof fallbackOrOptions === "object" &&
        "defaultValue" in (fallbackOrOptions as Record<string, unknown>)
      ) {
        template = String(
          (fallbackOrOptions as { defaultValue?: unknown }).defaultValue ?? key
        )
        options = fallbackOrOptions as Record<string, unknown>
      } else {
        options = maybeOptions
      }
      if (!options) return template
      return template.replace(/\{\{(\w+)\}\}/g, (_match, token) => {
        const value = options[token]
        return value == null ? "" : String(value)
      })
    }
  })
}))

describe("useMcpToolsControl", () => {
  it("names the tool choice and reports availability before the first tools load", () => {
    const { result, rerender } = renderHook(
      (toolChoice: string) =>
        useMcpToolsControl({
          hasMcp: true,
          mcpHealthState: "unknown",
          mcpTools: [],
          mcpToolsLoading: false,
          mcpCatalogs: [],
          toolCatalog: "",
          toolCatalogId: null,
          setToolCatalog: vi.fn(),
          setToolCatalogId: vi.fn(),
          toolChoice
        }),
      { initialProps: "auto" }
    )

    expect(result.current.mcpSummaryLabel).toBe("Not checked yet")
    expect(result.current.mcpStatusLabel).toBe(
      "Open this panel to check availability"
    )
    expect(result.current.mcpAriaLabel).toBe("Tools: Auto, Not checked yet")

    rerender("required")
    expect(result.current.mcpAriaLabel).toBe("Tools: Always, Not checked yet")

    rerender("none")
    expect(result.current.mcpAriaLabel).toBe("Tools: Off, Not checked yet")
  })
})
