import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { act, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import React from "react"
import { beforeEach, describe, expect, it, vi } from "vitest"

import { dispatchOpenInstructions } from "@/utils/instructions-events"
import { PlaygroundInstructions } from "../PlaygroundInstructions"

const mocks = vi.hoisted(() => ({
  listAllServerPrompts: vi.fn(),
  getServerPromptDetail: vi.fn(),
  upsertServerLibraryPromptCopy: vi.fn(),
  error: vi.fn()
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, fallback?: string | { defaultValue?: string; [k: string]: unknown }, opts?: Record<string, unknown>) => {
      const template = typeof fallback === "string" ? fallback : fallback?.defaultValue ?? key
      const vars = { ...(typeof fallback === "object" ? fallback : {}), ...(opts ?? {}) }
      return template.replace(/\{\{(\w+)\}\}/g, (_m, name) => String(vars[name] ?? ""))
    }
  })
}))
vi.mock("@/services/server-prompt-library", async (original) => ({
  ...(await original<typeof import("@/services/server-prompt-library")>()),
  listAllServerPrompts: mocks.listAllServerPrompts,
  getServerPromptDetail: mocks.getServerPromptDetail
}))
vi.mock("@/db/dexie/helpers", () => ({
  getPromptById: vi.fn(async () => undefined),
  upsertServerLibraryPromptCopy: mocks.upsertServerLibraryPromptCopy
}))
vi.mock("@/services/tldw-server", () => ({ systemPromptForNonRagOption: vi.fn(async () => "") }))
vi.mock("@/services/prompts-api", () => ({ recordPromptUseServer: vi.fn() }))
vi.mock("@/hooks/usePromptLocalAuthority", () => ({
  usePromptLocalAuthority: () => ({ ownerId: "owner-1", ready: true })
}))
vi.mock("@/hooks/useAntdNotification", () => ({
  useAntdNotification: () => ({ success: vi.fn(), info: vi.fn(), warning: vi.fn(), error: mocks.error })
}))
vi.mock("@/store/model", async () => {
  const { create } = await import("zustand")
  const useStoreChatModelSettings = create<Record<string, unknown>>((set) => ({
    systemPrompt: undefined,
    systemPromptTemplateId: undefined,
    setSystemPrompt: (systemPrompt: unknown) => set({ systemPrompt }),
    updateSettings: (next: Record<string, unknown>) => set(next)
  }))
  return { useStoreChatModelSettings }
})

const brief = (id: number, name: string) => ({ id, uuid: `uuid-${id}`, name })
const detail = (id: number, name: string, system_prompt: string | null, user_prompt: string | null = null) =>
  ({ ...brief(id, name), system_prompt, user_prompt })
const DETAILS: Record<number, ReturnType<typeof detail>> = {
  7: detail(7, "Server rules", "Follow the house style.", "Draft the reply"),
  8: detail(8, "Server ask", null, "List the risks"),
  9: detail(9, "Server tone", "Be warm.")
}

const renderInstructions = (selected?: string) => {
  const setSelectedSystemPrompt = vi.fn()
  render(
    <QueryClientProvider client={new QueryClient({ defaultOptions: { queries: { retry: false } } })}>
      <PlaygroundInstructions
        selectedSystemPrompt={selected}
        setSelectedSystemPrompt={setSelectedSystemPrompt}
        promptLibrary={[]}
        formattingGuideOn={false}
      />
    </QueryClientProvider>
  )
  act(() => dispatchOpenInstructions({ source: "test" }))
  return { setSelectedSystemPrompt }
}

const openServerSection = async (user: ReturnType<typeof userEvent.setup>) => {
  const sheet = await screen.findByRole("dialog")
  await user.click(within(sheet).getByRole("tab", { name: /My library/ }))
  return within(sheet).findByRole("region", { name: "On the server" })
}
const useRow = async (user: ReturnType<typeof userEvent.setup>, section: HTMLElement, name: string) => {
  const row = within(section).getByText(name).closest("li") as HTMLElement
  await user.click(within(row).getByRole("button", { name: "Use" }))
  return row
}
const box = () => screen.getByRole("textbox", { name: "Instructions text" }) as HTMLTextAreaElement

describe("InstructionsServerLibrary", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.listAllServerPrompts.mockResolvedValue({
      prompts: [brief(7, "Server rules"), brief(8, "Server ask"), brief(9, "Server tone")],
      totalItems: 3,
      truncated: false
    })
    mocks.getServerPromptDetail.mockImplementation(async (id: number) => DETAILS[id])
    mocks.upsertServerLibraryPromptCopy.mockResolvedValue({ id: "copy-7", title: "Server rules" })
  })

  it("lists server-only prompts and stages a system one without copying it", async () => {
    const user = userEvent.setup()
    renderInstructions()
    const section = await openServerSection(user)
    expect(await within(section).findByText("Server rules")).toBeInTheDocument()
    expect(within(section).getByText("Server ask")).toBeInTheDocument()

    const askRow = await useRow(user, section, "Server ask")
    expect(await within(askRow).findByText("This prompt has no instructions text")).toBeInTheDocument()

    await useRow(user, section, "Server rules")
    await waitFor(() => expect(box().value).toBe("Follow the house style."))
    expect(screen.getByTestId("instructions-source")).toHaveTextContent("Library · Server rules")
    expect(mocks.upsertServerLibraryPromptCopy).not.toHaveBeenCalled()
  })

  it("copies the server prompt on Save and selects the copy", async () => {
    const user = userEvent.setup()
    const { setSelectedSystemPrompt } = renderInstructions()
    const section = await openServerSection(user)
    await within(section).findByText("Server rules")
    await useRow(user, section, "Server rules")
    await waitFor(() => expect(box().value).toBe("Follow the house style."))

    await user.click(screen.getByRole("button", { name: "Save" }))

    await waitFor(() => expect(setSelectedSystemPrompt).toHaveBeenCalledWith("copy-7"))
    expect(mocks.upsertServerLibraryPromptCopy).toHaveBeenCalledWith(
      expect.objectContaining({ id: 7, system_prompt: "Follow the house style." }),
      "owner-1"
    )
    await waitFor(() => expect(screen.queryByRole("dialog")).toBeNull())
  })

  it("Cancel after Use creates no copy", async () => {
    const user = userEvent.setup()
    const { setSelectedSystemPrompt } = renderInstructions()
    const section = await openServerSection(user)
    await within(section).findByText("Server rules")
    await useRow(user, section, "Server rules")
    await waitFor(() => expect(box().value).toBe("Follow the house style."))

    await user.click(screen.getByRole("button", { name: "Cancel" }))

    expect(mocks.upsertServerLibraryPromptCopy).not.toHaveBeenCalled()
    expect(setSelectedSystemPrompt).not.toHaveBeenCalled()
  })

  it("ignores a slow Use that a later Use replaced", async () => {
    const user = userEvent.setup()
    let releaseSlow!: () => void
    mocks.getServerPromptDetail.mockImplementation(async (id: number) => {
      if (id === 7) await new Promise<void>((resolve) => { releaseSlow = resolve })
      return DETAILS[id]
    })
    renderInstructions()
    const section = await openServerSection(user)
    await within(section).findByText("Server rules")

    await useRow(user, section, "Server rules")
    await useRow(user, section, "Server tone")
    await waitFor(() => expect(box().value).toBe("Be warm."))
    await act(async () => releaseSlow())

    expect(box().value).toBe("Be warm.")
    expect(screen.getByTestId("instructions-source")).toHaveTextContent("Library · Server tone")
  })

  it("ignores a slow Use once a template was chosen", async () => {
    const user = userEvent.setup()
    let releaseSlow!: () => void
    mocks.getServerPromptDetail.mockImplementation(async (id: number) => {
      await new Promise<void>((resolve) => { releaseSlow = resolve })
      return DETAILS[id]
    })
    renderInstructions()
    const section = await openServerSection(user)
    await within(section).findByText("Server rules")
    await useRow(user, section, "Server rules")

    const sheet = screen.getByRole("dialog")
    await user.click(within(sheet).getByRole("tab", { name: /Templates/ }))
    const templateRow = within(sheet).getAllByRole("listitem")[0]
    await user.click(within(templateRow).getByRole("button", { name: "Use" }))
    const templateText = box().value
    await act(async () => releaseSlow())

    expect(box().value).toBe(templateText)
    expect(screen.getByTestId("instructions-source")).toHaveTextContent("Template ·")
  })

  it("keeps the sheet open when the server copy fails", async () => {
    const user = userEvent.setup()
    mocks.upsertServerLibraryPromptCopy.mockRejectedValue(new Error("copy failed"))
    const { setSelectedSystemPrompt } = renderInstructions()
    const section = await openServerSection(user)
    await within(section).findByText("Server rules")
    await useRow(user, section, "Server rules")
    await waitFor(() => expect(box().value).toBe("Follow the house style."))

    await user.click(screen.getByRole("button", { name: "Save" }))

    await waitFor(() => expect(mocks.error).toHaveBeenCalled())
    expect(screen.getByRole("dialog")).toBeInTheDocument()
    expect(setSelectedSystemPrompt).not.toHaveBeenCalled()
  })

  it("says so on the row when a server prompt fails to load", async () => {
    const user = userEvent.setup()
    mocks.getServerPromptDetail.mockRejectedValue(new Error("offline"))
    renderInstructions()
    const section = await openServerSection(user)
    await within(section).findByText("Server rules")

    const row = await useRow(user, section, "Server rules")

    expect(await within(row).findByRole("status")).toHaveTextContent("Couldn't load this prompt from the server.")
    expect(within(row).getByRole("status")).toHaveTextContent(/try again/i)
    expect(box().value).toBe("")
  })

  it("reports a failed list and retries without changing the draft", async () => {
    mocks.listAllServerPrompts.mockRejectedValueOnce({ status: 429, detail: "private failure" })
    const user = userEvent.setup()
    renderInstructions()
    const section = await openServerSection(user)
    const notice = await within(section).findByRole("status")
    expect(notice).toHaveTextContent("Could not load server prompts. Wait a moment and try again.")
    expect(notice).not.toHaveTextContent("private failure")
    await user.type(box(), "Keep my draft")
    await user.click(within(section).getByRole("button", { name: "Retry" }))
    expect(await within(section).findByText("Server rules")).toBeInTheDocument()
    expect(within(section).queryByRole("status")).toBeNull()
    expect(within(section).getByRole("button", { name: "Refresh" })).toHaveFocus()
    expect(box()).toHaveValue("Keep my draft")
  })

  it("ignores a stale failure after another prompt has been chosen", async () => {
    let rejectSlow!: (error: Error) => void
    mocks.getServerPromptDetail.mockImplementationOnce(() =>
      new Promise((_, reject) => { rejectSlow = reject })
    )
    const user = userEvent.setup()
    renderInstructions()
    const section = await openServerSection(user)
    const row = await useRow(user, section, "Server rules")
    await useRow(user, section, "Server tone")
    await waitFor(() => expect(box()).toHaveValue("Be warm."))
    await act(async () => rejectSlow(new Error("internal detail")))
    expect(within(row).queryByRole("status")).toBeNull()
  })

  it("explains an account change on Save and keeps the staged prompt", async () => {
    const user = userEvent.setup()
    const { setSelectedSystemPrompt } = renderInstructions()
    const section = await openServerSection(user)
    await useRow(user, section, "Server rules")
    await waitFor(() => expect(box()).toHaveValue("Follow the house style."))
    mocks.getServerPromptDetail.mockRejectedValueOnce(new Error("request_config_scope_changed"))
    await user.click(screen.getByRole("button", { name: "Save" }))
    expect(mocks.error).toHaveBeenCalledWith({
      message: "Couldn't save the instructions. The active server or account changed. Reopen the page and try again."
    })
    expect(box()).toHaveValue("Follow the house style.")
    expect(setSelectedSystemPrompt).not.toHaveBeenCalled()
    expect(mocks.upsertServerLibraryPromptCopy).not.toHaveBeenCalled()
  })

  it("hides the section when no server is configured", async () => {
    const user = userEvent.setup()
    mocks.listAllServerPrompts.mockRejectedValue(new Error("Server not configured"))
    renderInstructions()
    const sheet = await screen.findByRole("dialog")
    await user.click(within(sheet).getByRole("tab", { name: /My library/ }))
    await waitFor(() => expect(mocks.listAllServerPrompts).toHaveBeenCalled())
    await act(async () => {})
    expect(within(sheet).queryByRole("region", { name: "On the server" })).toBeNull()
    expect(within(sheet).queryByText(/unavailable/i)).toBeNull()
  })

  it("leaves the selected prompt in place after a failed library read", async () => {
    const { getPromptById } = await import("@/db/dexie/helpers")
    vi.mocked(getPromptById).mockRejectedValueOnce(new Error("read unavailable"))
    const user = userEvent.setup()
    const { setSelectedSystemPrompt } = renderInstructions("saved")
    const sheet = await screen.findByRole("dialog")
    await waitFor(() => expect(getPromptById).toHaveBeenCalledWith("saved"))
    const save = within(sheet).getByRole("button", { name: "Save" })
    await waitFor(() => expect(save).toBeEnabled())
    await user.click(save)

    expect(setSelectedSystemPrompt).not.toHaveBeenCalled()
    expect(mocks.error).toHaveBeenCalledWith({ message: expect.stringMatching(/reopen instructions/i) })
    expect(sheet).toBeInTheDocument()
  })

  it.each(["Different from the preview.", null])(
    "leaves the draft open when the server instructions change to %j",
    async (systemText) => {
      const user = userEvent.setup()
      const { setSelectedSystemPrompt } = renderInstructions()
      const section = await openServerSection(user)
      await within(section).findByText("Server rules")
      await useRow(user, section, "Server rules")
      await waitFor(() => expect(box().value).toBe("Follow the house style."))
      mocks.getServerPromptDetail.mockResolvedValue(detail(7, "Server rules", systemText))
      await user.click(screen.getByRole("button", { name: "Save" }))

      expect(mocks.upsertServerLibraryPromptCopy).not.toHaveBeenCalled()
      expect(setSelectedSystemPrompt).not.toHaveBeenCalled()
      expect(mocks.error).toHaveBeenCalledWith({ message: expect.stringMatching(/review/i) })
      expect(box().value).toBe("Follow the house style.")
    }
  )
})
