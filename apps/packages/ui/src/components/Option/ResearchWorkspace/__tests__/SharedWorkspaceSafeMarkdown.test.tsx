import { readFileSync } from "node:fs"
import { resolve } from "node:path"
import { render, screen } from "@testing-library/react"
import { I18nextProvider } from "react-i18next"
import type { ReactElement } from "react"
import { createSharedWorkspaceTestI18n } from "./shared-research-workspace-test-utils"
import { describe, expect, it } from "vitest"
import { SharedWorkspaceSafeMarkdown } from "../SharedResearchWorkspace/SharedWorkspaceSafeMarkdown"

const renderTable = async (element: ReactElement) => {
  const i18n = await createSharedWorkspaceTestI18n()
  return render(element, {
    wrapper: ({ children }) => <I18nextProvider i18n={i18n}>{children}</I18nextProvider>
  })
}

describe("SharedWorkspaceSafeMarkdown", () => {
  it("keeps its static dependency tree isolated from executable and local mutation paths", () => {
    const rendererSource = readFileSync(
      resolve(
        process.cwd(),
        "src/components/Option/ResearchWorkspace/SharedResearchWorkspace/SharedWorkspaceSafeMarkdown.tsx"
      ),
      "utf8"
    )
    const imports = Array.from(
      rendererSource.matchAll(/from\s+["']([^"']+)["']/g),
      (match) => match[1]
    )

    expect(imports).toEqual([
      "react", "react-markdown", "remark-gfm", "@/components/Common/useTableReflow"
    ])
    const reflowSource = readFileSync(
      resolve(process.cwd(), "src/components/Common/useTableReflow.ts"),
      "utf8"
    )
    expect(Array.from(reflowSource.matchAll(/from\s+["']([^"']+)["']/g), match => match[1]))
      .toEqual(["react", "react-i18next"])
    expect(rendererSource + reflowSource).not.toMatch(/\b(?:require|import)\s*\(/)
    expect(rendererSource + reflowSource).not.toMatch(
      /CodeBlock|ArtifactsStore|useArtifacts|useUiModeStore|zustand|Mermaid|iframe|sandbox|storage|allowExternalImages|dangerouslySetInnerHTML/i
    )
    for (const caller of ["SharedWorkspaceChatPane.tsx", "SharedWorkspacePreview.tsx"]) {
      const callerSource = readFileSync(
        resolve(
          process.cwd(),
          `src/components/Option/ResearchWorkspace/SharedResearchWorkspace/${caller}`
        ),
        "utf8"
      )
      expect(callerSource).toContain(
        'from "./SharedWorkspaceSafeMarkdown"'
      )
      expect(callerSource).not.toMatch(/components\/Common\/Markdown|CodeBlock/)
    }
  })

  it("keeps links active in previews but renders inert text inside citation buttons", () => {
    const content = "[Source](https://example.test/) and https://example.test/quote"
    const { rerender } = render(<SharedWorkspaceSafeMarkdown content={content} />)
    expect(screen.getAllByRole("link")).toHaveLength(2)
    rerender(
      <button type="button">
        <SharedWorkspaceSafeMarkdown compact content={content} />
      </button>
    )
    expect(screen.queryByRole("link")).toBeNull()
    expect(screen.getByRole("button")).toHaveTextContent("Source and https://example.test/quote")
  })

  it("keeps preview headings and omits headings from citation button text", () => {
    const content = "# Summary"
    const { rerender } = render(<SharedWorkspaceSafeMarkdown content={content} />)
    expect(screen.getByRole("heading", { level: 3, name: "Summary" })).toBeVisible()
    rerender(<SharedWorkspaceSafeMarkdown compact content={content} />)
    expect(screen.queryByRole("heading")).toBeNull()
    expect(screen.getByText("Summary")).toBeVisible()
  })

  it("keeps link focus when a transcript rerenders around an unchanged message", () => {
    const content = "[Source](https://example.test/)"
    const { rerender } = render(<SharedWorkspaceSafeMarkdown inChat content={content} />)
    const link = screen.getByRole("link")
    link.focus()
    rerender(<SharedWorkspaceSafeMarkdown inChat content={content} />)
    expect(link).toHaveFocus()
  })

  it("pairs values with column labels for narrow shared messages and previews", async () => {
    const content = "| **Name** | Score |\n|---|---|\n| Ada | 3 |"
    const { rerender } = await renderTable(<SharedWorkspaceSafeMarkdown inChat content={content} />)
    const table = screen.getByRole("table")
    expect(table).toHaveAttribute("data-stackable")
    expect(table.parentElement).toHaveClass("markdown-table-scroll-region")
    expect(table.parentElement).toHaveAccessibleName("Table: Name, Score")
    expect(screen.getByRole("columnheader", { name: "Name" })).toHaveAttribute("scope", "col")
    expect(screen.getByRole("cell", { name: "Ada" })).toHaveAttribute("data-column-label", "Name")
    rerender(<SharedWorkspaceSafeMarkdown content={content.replace("Score", "Points")} />)
    expect(screen.getByRole("cell", { name: "3" })).toHaveAttribute("data-column-label", "Points")
  })

  it("keeps linked headers visible and never adds a tab stop inside a citation", async () => {
    const content = "| [Source](https://example.test/) |\n|---|\n| Evidence |"
    const { rerender } = await renderTable(<SharedWorkspaceSafeMarkdown content={content} />)
    expect(screen.getByRole("table")).not.toHaveAttribute("data-stackable")
    expect(screen.getByRole("region")).toHaveAttribute("tabindex", "0")
    expect(screen.getByRole("link")).toBeVisible()
    rerender(<button type="button"><SharedWorkspaceSafeMarkdown compact content={content} /></button>)
    expect(screen.getByRole("button").querySelector("a, [tabindex]")).toBeNull()
    expect(screen.getByRole("cell")).toHaveAttribute("data-column-label", "Source")
  })

  it("renders fenced code as inert preformatted text without executable controls or external images", () => {
    render(
      <SharedWorkspaceSafeMarkdown
        content={[
          "```html",
          '<script>alert("no")</script>',
          "```",
          "![remote](https://example.test/remote.png)",
          "",
          "[unsafe](javascript:alert(1))",
          "",
          '<iframe src="https://example.test/embed"></iframe>',
        ].join("\n")}
      />
    )

    expect(screen.getByText('<script>alert("no")</script>')).toBeInTheDocument()
    expect(document.querySelector("pre > code")).toBeInTheDocument()
    expect(document.querySelector("button")).not.toBeInTheDocument()
    expect(document.querySelector("iframe")).not.toBeInTheDocument()
    expect(document.querySelector("img")).not.toBeInTheDocument()
    expect(screen.getByText("unsafe").closest("a")).toBeNull()
  })
})
