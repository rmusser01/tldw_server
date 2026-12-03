import { render, screen, waitFor } from "@testing-library/react"
import { describe, expect, it } from "vitest"
import DocumentationPage, {
  type DocumentationDocsBySource
} from "../DocumentationPage"
import { vi } from "vitest"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      defaultValue?: string,
      options?: Record<string, unknown>
    ) => {
      const template = defaultValue ?? key
      if (!options) return template
      return template.replace(/\{\{\s*([^}]+)\s*\}\}/g, (_, rawKey: string) => {
        const token = rawKey.trim()
        const value = options[token]
        return value == null ? `{{${token}}}` : String(value)
      })
    }
  })
}))

vi.mock("@/components/Common/Markdown", () => ({
  default: ({ message }: { message: string }) => <div>{message}</div>
}))

if (!(globalThis as any).ResizeObserver) {
  ;(globalThis as any).ResizeObserver = class ResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
}

describe("DocumentationPage template fallback", () => {
  it("renders resolved fallback copy instead of raw template variables", async () => {
    const { container } = render(<DocumentationPage docsBySource={{ extension: [], server: [] }} />)

    expect(
      screen.getByText(
        "Sources: apps/extension/docs/User_Documentation and Docs/Published"
      )
    ).toBeInTheDocument()

    await waitFor(() => {
      expect(container.textContent || "").toContain(
        "Add markdown files under apps/extension/docs/User_Documentation to populate this section."
      )
    })

    expect(
      screen.getByRole("tab", { name: /tldw browser extension \(1\)/i })
    ).toBeInTheDocument()
    expect(
      screen.getByRole("tab", { name: /tldw_server \(1\)/i })
    ).toBeInTheDocument()

    const text = container.textContent || ""
    expect(text).not.toContain("{{path}}")
    expect(text).not.toContain("{{extensionPath}}")
    expect(text).not.toContain("{{serverPath}}")
  })

  it("opens the real bundled extension guides when the host supplies no manifest", async () => {
    render(<DocumentationPage />)
    const tab = screen.getByRole("tab", { name: /tldw browser extension \(2\)/i })
    expect(tab).toHaveAttribute("aria-selected", "true")
    await waitFor(() => expect(screen.getByRole("button", { name: /Documentation Viewer \(Options\)/i })).toBeVisible())
    expect(screen.getByRole("button", { name: /Markdown Examples/i })).toBeVisible()
  })

  it("prefers discovered server docs over the extension fallback tab", async () => {
    const loadDocContent = vi.fn().mockResolvedValue(`# AuthNZ API Guide

The AuthNZ module provides authentication and authorization for the tldw_server API.`)

    const docsBySource: Partial<DocumentationDocsBySource> = {
      server: [
        {
          id: "server:Docs/Published/API-related/AuthNZ-API-Guide.md",
          title: "AuthNZ API Guide",
          source: "server",
          relativePath: "API-related/AuthNZ-API-Guide.md",
          fullPath: "Docs/Published/API-related/AuthNZ-API-Guide.md",
        }
      ]
    }

    render(
      <DocumentationPage
        docsBySource={docsBySource}
        loadDocContent={loadDocContent}
      />
    )

    const serverTab = screen.getByRole("tab", { name: /tldw_server \(1\)/i })
    expect(serverTab).toHaveAttribute("aria-selected", "true")

    await waitFor(() => {
      expect(loadDocContent).toHaveBeenCalledWith(
        expect.objectContaining({
          source: "server",
          relativePath: "API-related/AuthNZ-API-Guide.md"
        })
      )
    })

    await waitFor(() => {
      expect(
        screen.getByText(
          /The AuthNZ module provides authentication and authorization/
        )
      ).toBeInTheDocument()
    })

    expect(
      screen.queryByText(/Documentation files were not auto-discovered/i)
    ).not.toBeInTheDocument()
  })
})
