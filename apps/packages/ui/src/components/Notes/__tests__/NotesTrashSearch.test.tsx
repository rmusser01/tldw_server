import React from "react"
import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import NotesTrashSearch from "../NotesTrashSearch"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, options?: { defaultValue?: string }) => options?.defaultValue ?? _key
  })
}))

const Harness = () => {
  const [value, setValue] = React.useState("")
  return (
    <>
      <NotesTrashSearch value={value} onSearch={setValue} />
      <span data-testid="applied">{value}</span>
    </>
  )
}

const input = () => screen.getByTestId("notes-trash-search") as HTMLInputElement

describe("NotesTrashSearch (NL-05)", () => {
  beforeEach(() => vi.useFakeTimers())
  afterEach(() => vi.useRealTimers())

  it("keeps intermediate text out of Trash results and leaves candidate keys alone", () => {
    const search = vi.fn()
    render(<NotesTrashSearch value="old" onSearch={search} />)
    fireEvent.compositionStart(input())
    fireEvent.change(input(), { target: { value: "とう" } })
    act(() => vi.advanceTimersByTime(500))
    expect(search).not.toHaveBeenCalled()
    for (const key of ["Enter", "Escape"]) expect(fireEvent.keyDown(input(), { key })).toBe(true)
    expect(input()).toHaveValue("とう")
    expect(search).not.toHaveBeenCalled()
    fireEvent.change(input(), { target: { value: "東京" } })
    fireEvent.compositionEnd(input())
    act(() => vi.advanceTimersByTime(500))
    expect(search).toHaveBeenCalledExactlyOnceWith("東京")
  })

  it("searches for unfinished text when the field loses focus before the composition ends", () => {
    const search = vi.fn()
    render(<NotesTrashSearch value="old" onSearch={search} />)
    fireEvent.compositionStart(input())
    fireEvent.change(input(), { target: { value: "東京" } })
    fireEvent.blur(input())
    expect(input()).toHaveValue("東京")
    fireEvent.compositionEnd(input())
    act(() => vi.advanceTimersByTime(500))
    expect(search).toHaveBeenCalledExactlyOnceWith("東京")
  })

  it("keeps a trailing space typed before a pause, so the next word joins it", async () => {
    render(<Harness />)
    fireEvent.change(input(), { target: { value: "budget " } })
    await act(async () => {
      vi.advanceTimersByTime(400)
    })
    expect(screen.getByTestId("applied")).toHaveTextContent("budget")
    expect(input().value).toBe("budget ")

    fireEvent.change(input(), { target: { value: "budget report" } })
    await act(async () => {
      vi.advanceTimersByTime(400)
    })
    expect(input().value).toBe("budget report")
    expect(screen.getByTestId("applied")).toHaveTextContent("budget report")
  })

  it("clears the box when the search is cleared from outside", async () => {
    const { rerender } = render(<NotesTrashSearch value="draft" onSearch={() => undefined} />)
    expect(input().value).toBe("draft")
    rerender(<NotesTrashSearch value="" onSearch={() => undefined} />)
    expect(input().value).toBe("")
  })

  it("limits the search to the 200 characters the server accepts", () => {
    render(<Harness />)
    expect(input()).toHaveAttribute("maxLength", "200")
  })
})
