// @vitest-environment jsdom
import { useLayoutEffect } from "react"
import { cleanup, renderHook } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"
import { useSummarySave } from "../useSummarySave"

const warning = vi.hoisted(() => vi.fn())
vi.mock("@/hooks/useAntdNotification", () => ({ useAntdNotification: () => ({ warning }) }))
vi.mock("react-i18next", async () => {
  const { createInstance } = await import("i18next")
  const { default: playground } = await import("@/assets/locale/en/playground.json")
  const i18n = createInstance()
  await i18n.init({ lng: "en", resources: { en: { playground } } })
  return { useTranslation: () => ({ t: i18n.t.bind(i18n) }) }
})

afterEach(() => { cleanup(); warning.mockClear() })

const summary = { boundaryMessageId: "m1", archivedCount: 2, summaryText: "Private", auxiliaryModel: "model" }

it("warns about unsaved summaries without exposing storage errors", async () => {
  const write = vi.fn().mockRejectedValue(new Error("private_device_path"))
  const { result } = renderHook(() => useSummarySave(write, () => true))
  await result.current(summary)
  expect(write).toHaveBeenCalledWith({ compactionBoundary: summary, auxiliaryCompactionModel: "model" })
  expect(warning).toHaveBeenCalledWith({
    role: "alert", message: "Couldn’t save the chat summary. Try again."
  })
})

it("explains a failed clear without resetting the model", async () => {
  const write = vi.fn().mockRejectedValue(new Error("request_config_scope_changed"))
  const { result } = renderHook(() => useSummarySave(write, () => true))
  await result.current(null)
  expect(write).toHaveBeenCalledWith({ compactionBoundary: null })
  expect(warning).toHaveBeenCalledWith({
    role: "alert", message: expect.stringContaining("Couldn’t clear the saved chat summary. The active server or account changed.")
  })
})

it("ignores failures after a newer write, a chat switch or unmount", async () => {
  let current = true
  const write = vi.fn().mockRejectedValue(new Error("failed")).mockRejectedValueOnce(new Error("older")).mockResolvedValueOnce(null)
  const { result, unmount } = renderHook(() => {
    useLayoutEffect(() => () => { current = false }, [])
    return useSummarySave(write, () => current)
  })
  await Promise.all([result.current(summary), result.current(null)])
  const switched = result.current(summary)
  current = false
  await switched
  current = true
  const closed = result.current(null)
  unmount()
  await closed
  expect(warning).not.toHaveBeenCalled()
})
