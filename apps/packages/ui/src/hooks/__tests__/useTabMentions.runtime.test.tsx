// @vitest-environment jsdom
/**
 * CC-11 (#3112): '@' tab mentions read browser tabs, which only the extension
 * can do. A web user who turned the old setting on got an empty "Select tab"
 * list on every '@'; outside the extension the stored setting is ignored.
 */
import React from "react"
import { act, renderHook } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { useTabMentions } from "../useTabMentions"

vi.mock("react-i18next", () => ({ useTranslation: () => ({ t: (_key: string, fallback: string) => fallback }) }))

const runtime = vi.hoisted(() => ({ extension: false }))

// The stored preference is I/O: the user turned tab mentions on.
vi.mock("@plasmohq/storage/hook", () => ({ useStorage: () => [true] }))
vi.mock("@/utils/browser-runtime", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/utils/browser-runtime")>()),
  isExtensionRuntime: () => runtime.extension
}))

const query = vi.fn(async () => [
  { id: 7, title: "Release notes", url: "https://example.test/notes", status: "complete", active: false }
])

afterEach(() => {
  vi.unstubAllGlobals()
  query.mockClear()
})

const typeMention = async (extension: boolean) => {
  runtime.extension = extension
  vi.stubGlobal("browser", { tabs: { query } })
  const view = renderHook(() => useTabMentions(React.createRef<HTMLTextAreaElement>()))
  await act(async () => {
    await view.result.current.handleTextChange("Compare @rel", 12)
  })
  return view.result.current
}

describe("useTabMentions outside the extension", () => {
  it("offers open tabs for '@' in the extension", async () => {
    const mentions = await typeMention(true)
    expect(mentions.tabMentionsEnabled).toBe(true)
    expect(mentions.showMentions).toBe(true)
    expect(mentions.filteredTabs.map((tab) => tab.title)).toEqual(["Release notes"])
  })

  it("ignores the stored setting in the web app", async () => {
    const mentions = await typeMention(false)
    expect(mentions.tabMentionsEnabled).toBe(false)
    expect(mentions.showMentions).toBe(false)
    expect(query).not.toHaveBeenCalled()
  })
})

const replacement = {
  id: 9, title: "Release plan", url: "https://example.test/plan", status: "complete", active: false
}

describe("refreshing extension tab suggestions", () => {
  const mount = () => {
    runtime.extension = true
    vi.stubGlobal("browser", { tabs: { query } })
    return renderHook(() => useTabMentions(React.createRef<HTMLTextAreaElement>())).result
  }

  it("ignores focus return after dismissal until the caret or query changes", async () => {
    const view = mount()
    const edit = (text: string, cursor: number) =>
      act(async () => { view.current.handleTextChange(text, cursor) })
    await edit("@rel", 4)
    act(() => view.current.closeMentions())
    await edit("@rel", 4)
    expect(view.current.showMentions).toBe(false)
    expect(query).toHaveBeenCalledOnce()
    await edit("@rel", 3)
    expect(view.current.mentionPosition?.query).toBe("re")
    act(() => view.current.closeMentions())
    await edit("@ab", 3)
    expect(view.current.mentionPosition?.query).toBe("ab")
  })

  it("filters the latest tabs against the current query and drops stale choices on failure", async () => {
    const view = mount()
    await act(async () => { await view.current.handleTextChange("@rel", 4) })
    query.mockResolvedValueOnce([replacement, { ...replacement, id: 10, title: "Other" }])
    await act(async () => { await view.current.reloadTabs() })
    expect(view.current.filteredTabs.map(tab => tab.id)).toEqual([9])
    query.mockRejectedValueOnce(new Error("Private browser error"))
    await act(async () => { await view.current.reloadTabs() })
    expect(view.current.filteredTabs).toEqual([])
    expect(view.current.availableTabs).toEqual([])
    expect(view.current.tabNotice?.text).toBe("Could not load browser tabs. Try again.")
    await act(async () => { await view.current.reloadTabs() })
    expect(view.current.tabNotice).toBeUndefined()
    expect(view.current.filteredTabs.map(tab => tab.id)).toEqual([7])
  })

  it("cannot reopen a dismissed picker after a slow first query", async () => {
    const view = mount()
    let finish!: () => void
    query.mockImplementationOnce(() => new Promise(resolve => { finish = () => resolve([replacement]) }))
    act(() => { void view.current.handleTextChange("@", 1) })
    act(() => view.current.closeMentions())
    await act(async () => finish())
    expect(view.current.showMentions).toBe(false)
    expect(view.current.filteredTabs).toEqual([])
  })

  it("keeps the latest refresh and uses the edited query when responses arrive out of order", async () => {
    const view = mount()
    await act(async () => { await view.current.handleTextChange("@rel", 4) })
    let finish!: () => void
    query.mockImplementationOnce(() => new Promise(resolve => { finish = () => resolve([]) }))
    act(() => { void view.current.reloadTabs() })
    expect(view.current.filteredTabs).toEqual([])
    expect(view.current.tabNotice?.loading).toBe(true)
    act(() => { void view.current.handleTextChange("@plan", 5) })
    query.mockResolvedValueOnce([replacement])
    await act(async () => { await view.current.reloadTabs() })
    await act(async () => finish())
    expect(view.current.filteredTabs.map(tab => tab.id)).toEqual([9])
    expect(view.current.availableTabs.map(tab => tab.id)).toEqual([9])
    expect(view.current.tabNotice).toBeUndefined()
  })
})
