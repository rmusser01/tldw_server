// @vitest-environment jsdom
import React from "react"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"
import { RuleAssistant } from "../RuleAssistant"

const complete = vi.hoisted(() => vi.fn())
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: { createChatCompletion: complete } }))
vi.mock("@/hooks/useChatModelCatalog", () => ({
  useChatModelCatalog: () => ({ data: [
    { provider: "ollama", id: "reader", configured: true },
    { provider: "openai", id: "absent", configured: false }
  ] })
}))
vi.mock("react-i18next", () => ({ useTranslation: () => ({ t: (_: string, fallback: string) => fallback }) }))
afterEach(() => { cleanup(); complete.mockReset() })

const begin = (content: string) => {
  complete.mockResolvedValue({ json: async () => ({ choices: [{ message: { content } }] }) })
  const onApply = vi.fn()
  render(<RuleAssistant onApply={onApply} />)
  fireEvent.click(screen.getByText("Suggest a phrase with AI"))
  expect(screen.queryByText(/absent/)).toBeNull()
  fireEvent.change(screen.getByLabelText("Provider and model"), { target: { value: "ollama/reader" } })
  fireEvent.change(screen.getByLabelText("What do you want to follow?"), { target: { value: "Cedar updates" } })
  expect(complete).not.toHaveBeenCalled()
  fireEvent.click(screen.getByText("Send question"))
  return onApply
}

it("uses only the selected model and the typed question, then requires review", async () => {
  const apply = begin('{"phrases":["Cedar","Cedar","Release"],"enabled":true,"severity":"critical"}')
  const choice = await screen.findByDisplayValue("Cedar")
  expect(complete.mock.calls[0][0]).toMatchObject({
    api_provider: "ollama", model: "reader", stream: false,
    messages: [expect.objectContaining({role:"system"}), {role:"user",content:"Cedar updates"}]
  })
  expect(apply).not.toHaveBeenCalled()
  fireEvent.change(choice, {target:{value:"Cedar release"}})
  fireEvent.click(screen.getAllByText("Remove")[1])
  expect(screen.queryByDisplayValue("Release")).toBeNull()
  fireEvent.click(screen.getByText("Use phrase"))
  expect(apply).toHaveBeenCalledWith("Cedar release")
})

it("leaves manual entry available on invalid output", async () => {
  const apply = begin('{"pattern":".*","match_mode":"regex"}')
  expect(await screen.findByRole("alert")).toBeVisible()
  expect(apply).not.toHaveBeenCalled()
})

it("ignores a late response after cancellation", async () => {
  const apply = begin('{"phrases":["Cedar"]}')
  const signal = complete.mock.calls[0][1].signal
  fireEvent.click(screen.getByText("Close suggestions"))
  await waitFor(() => expect(signal.aborted).toBe(true))
  expect(apply).not.toHaveBeenCalled()
  expect(screen.queryByDisplayValue("Cedar")).toBeNull()
})

it.each(["Cedar but not pine", "Cedar AND release", "Cedar without sports", "Cedar -football",
  "Cedar except ads", "Cedar or fir", "Cedar && news", "Cedar excluding politics", "Cedar NOT sports"
])("keeps unsupported conditions out of literal suggestions for %s", question => {
  const apply = vi.fn()
  render(<RuleAssistant onApply={apply} />)
  fireEvent.click(screen.getByText("Suggest a phrase with AI"))
  fireEvent.change(screen.getByLabelText("Provider and model"), { target: { value: "ollama/reader" } })
  const input = screen.getByLabelText("What do you want to follow?")
  fireEvent.change(input, { target: { value: question } })
  expect(screen.getByRole("status")).toHaveTextContent(/combined conditions or exclusions/i)
  expect(screen.getByRole("button", { name: "Send question" })).toBeDisabled()
  expect(complete).not.toHaveBeenCalled()
  expect(apply).not.toHaveBeenCalled()
  fireEvent.change(input, { target: { value: "Cedar-wood updates" } })
  expect(screen.getByRole("button", { name: "Send question" })).toBeEnabled()
})
