import { describe, expect, it, vi } from "vitest"
import { PromptsWorkspacePage } from "../PromptsWorkspacePage"

vi.mock("@playwright/test", () => ({
  expect: Object.assign(
    (target: { isVisible?: () => Promise<boolean> }) => ({
      toBeVisible: async () => expect(await target.isVisible?.()).toBe(true),
      toBeHidden: async () => expect(await target.isVisible?.()).toBe(false),
      toHaveURL: async () => {},
      toBeEnabled: async () => {},
    }),
    {
      poll: (read: () => Promise<boolean>) => ({
        toBe: async (expected: boolean) => expect(await read()).toBe(expected),
      }),
    },
  ),
}))

describe("PromptsWorkspacePage", () => {
  it("fills the full editor title even when a segmented radio precedes it", async () => {
    let editorOpen = false
    const radio = { isVisible: async () => false, fill: vi.fn() }
    const title = { isVisible: async () => editorOpen, fill: vi.fn() }
    const systemPrompt = { isVisible: async () => editorOpen, fill: vi.fn() }
    const editor = {
      isVisible: async () => editorOpen,
      locator: (selector: string) => {
        expect(selector).toBe("input")
        return { first: () => radio }
      },
      getByTestId: (id: string) => {
        expect(id).toBe("full-editor-name")
        return title
      },
      getByRole: () => ({ first: () => ({ click: async () => {} }) }),
    }
    const page = {
      getByTestId: (id: string) => {
        switch (id) {
          case "prompts-add":
            return { click: async () => { editorOpen = true } }
          case "prompt-drawer-name":
            return { isVisible: async () => false }
          case "prompt-full-page-editor":
            return editor
          case "full-editor-system-prompt":
            return systemPrompt
          case "full-editor-back":
            return { click: async () => { editorOpen = false } }
          default:
            throw new Error("Unexpected test id: " + id)
        }
      },
    }

    await new PromptsWorkspacePage(page as never).createPrompt({
      name: "Research assistant",
      template: "Cite the source.",
    })
    expect(title.fill).toHaveBeenCalledExactlyOnceWith("Research assistant")
    expect(systemPrompt.fill).toHaveBeenCalledExactlyOnceWith("Cite the source.")
    expect(radio.fill).not.toHaveBeenCalled()
  })
})
