import * as recipeAuthority from "@/services/recipe-persistence-uncertainty"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, waitFor } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import React from "react"
import { beforeAll, beforeEach, describe, expect, it, vi } from "vitest"

import { InstructionsImprove } from "../InstructionsImprove"
import { InstructionsSheet } from "../InstructionsSheet"

const mocks = vi.hoisted(() => ({
  improvePrompt: vi.fn(),
  fetchPromptCapabilities: vi.fn()
}))

vi.mock("wxt/browser", () => ({
  browser: {
    runtime: { id: undefined, sendMessage: vi.fn() },
    storage: { onChanged: { addListener: vi.fn(), removeListener: vi.fn() } }
  }
}))
vi.mock("react-i18next", async () => {
  const { createInstance } = await import("i18next")
  const i18n = createInstance()
  await i18n.init({ lng: "en", resources: {}, interpolation: { escapeValue: false } })
  return { useTranslation: () => ({ t: (...args: Parameters<typeof i18n.t>) => i18n.t(...args) }) }
})
vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, defaultValue: unknown) => React.useState(defaultValue)
}))
vi.mock("@/services/prompt-improvement", async (importActual) => ({
  ...(await importActual<typeof import("@/services/prompt-improvement")>()),
  improvePrompt: (...args: unknown[]) => mocks.improvePrompt(...args)
}))
vi.mock("@/services/prompts-api", async (importActual) => ({
  ...(await importActual<typeof import("@/services/prompts-api")>()),
  fetchPromptCapabilities: () => mocks.fetchPromptCapabilities(),
  revalidatePromptCapabilities: () => mocks.fetchPromptCapabilities()
}))

const renderSheet = () => {
  const onSave = vi.fn()
  const onClose = vi.fn()
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <InstructionsSheet
        onClose={onClose}
        current={{ typedText: "Draft instructions.", templateId: null, libraryId: null }}
        library={null}
        libraryResolving={false}
        libraryPrompts={[]}
        defaultText=""
        formattingGuideOn={false}
        onSave={onSave}
        renderImprove={(draft) => (
          <InstructionsImprove
            {...draft}
            selectedModel="gpt-5-mini"
            currentProvider="openai"
            promptAssistBackendKey="backend"
          />
        )}
      />
    </QueryClientProvider>
  )
  return { onSave, onClose }
}

const box = () => screen.getByRole("textbox", { name: "Instructions text" }) as HTMLTextAreaElement

const improveToDraft = async (user: ReturnType<typeof userEvent.setup>) => {
  await user.click(screen.getByRole("button", { name: "Improve instructions" }))
  await user.click(await screen.findByRole("button", { name: /Review changes/ }))
  await screen.findByRole("textbox", { name: "Improved prompt candidate" })
  await user.click(screen.getByRole("button", { name: "Apply to draft" }))
  await waitFor(() => expect(box().value).toBe("Improved system draft"))
}

describe("InstructionsImprove", () => {
  // The recipe builder is lazy; load it once so the first test's wait does
  // not race a cold module transform.
  beforeAll(async () => {
    await import("@/components/Common/PromptAssist/recipes/PromptRecipeBuilder")
  }, 60_000)

  beforeEach(() => {
    vi.clearAllMocks()
    vi.spyOn(recipeAuthority, "resolveRecipePersistenceOwnerView").mockResolvedValue({
      ownerId: "recipe-owner:sha256:" + "a".repeat(64),
      authorizationRevision: "recipe-authorization:sha256:" + "a".repeat(64)
    })
    mocks.fetchPromptCapabilities.mockResolvedValue({
      availability: "available",
      prompt_improvement_v1: { supported: true, limits: null },
      single_text_recipe_v2: { supported: false }
    })
    mocks.improvePrompt.mockImplementation(async (request: { operation_id: string }) => ({
      schema_version: 1,
      operation_id: request.operation_id,
      status: "improved",
      improved_text: "Improved system draft",
      findings: [],
      review_required: false,
      warnings: [],
      resolved_model: { provider: "openai", model: "gpt-5-mini", display_name: "GPT-5 mini" },
      meta_prompt_version: "prompt-improvement-v1"
    }))
  })

  it("applies an improved candidate to the sheet's text", async () => {
    const user = userEvent.setup()
    const { onSave } = renderSheet()
    await improveToDraft(user)
    expect(mocks.improvePrompt).toHaveBeenCalledWith(
      expect.objectContaining({ target: "system", text: "Draft instructions." })
    )
    expect(screen.getAllByRole("dialog")).toHaveLength(1)
    expect(onSave).not.toHaveBeenCalled()
  })

  it("applies a system recipe to the sheet's text and undoes it", async () => {
    const user = userEvent.setup()
    renderSheet()
    await user.click(screen.getByRole("button", { name: "Improve instructions" }))
    await user.click(await screen.findByRole("button", { name: /Build from recipe/ }))
    await user.type(await screen.findByLabelText("Current value for Task (not saved)"), "Keep local work")
    const preview = (screen.getByLabelText("Compiled prompt preview") as HTMLTextAreaElement).value
    expect(preview).toContain("Keep local work")
    await user.click(screen.getByRole("button", { name: "Apply to system prompt" }))
    await waitFor(() => expect(box().value).toBe(preview))
    await user.click(screen.getByRole("button", { name: "Undo recipe" }))
    expect(box().value).toBe("Draft instructions.")
  })

  it("Cancel after Improve or a recipe writes nothing", async () => {
    const user = userEvent.setup()
    const { onSave, onClose } = renderSheet()
    await improveToDraft(user)
    await user.click(screen.getByRole("button", { name: "Cancel" }))
    expect(onClose).toHaveBeenCalled()
    expect(onSave).not.toHaveBeenCalled()
  })
})
