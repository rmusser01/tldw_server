// @vitest-environment jsdom
import { act, renderHook } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { useSlashCommandInput } from "../useSlashCommandInput"
import { comboboxOptionId, useComposerCombobox } from "../useComposerCombobox"

// AX-12: one contract for the slash, mention and wikilink menus. The
// textarea keeps its textbox role (a textarea may not be a combobox, and
// the Notes editor must not read as one); it points into the listbox with
// attributes a textbox supports.
describe("useComposerCombobox", () => {
  it("keeps the textbox role and controls nothing while no suggestions show", () => {
    const { result } = renderHook(() =>
      useComposerCombobox({ open: false, count: 3, activeIndex: 0 })
    )
    expect(result.current.inputProps).toEqual({
      "aria-autocomplete": "list",
      "aria-controls": undefined,
      "aria-activedescendant": undefined
    })
  })

  it("controls its listbox and points at the active option while open", () => {
    const { result, rerender } = renderHook(
      ({ activeIndex }) => useComposerCombobox({ open: true, count: 3, activeIndex }),
      { initialProps: { activeIndex: 0 } }
    )
    const { listboxId } = result.current
    expect(listboxId).toMatch(/^[A-Za-z][\w-]*$/)
    expect(result.current.inputProps).toEqual({
      "aria-autocomplete": "list",
      "aria-controls": listboxId,
      "aria-activedescendant": comboboxOptionId(listboxId, 0)
    })
    rerender({ activeIndex: 2 })
    expect(result.current.inputProps["aria-activedescendant"]).toBe(
      comboboxOptionId(listboxId, 2)
    )
  })

  it("controls nothing when an open menu has no suggestions", () => {
    const { result } = renderHook(() =>
      useComposerCombobox({ open: true, count: 0, activeIndex: 0 })
    )
    expect(result.current.inputProps).toMatchObject({
      "aria-controls": undefined,
      "aria-activedescendant": undefined
    })
  })

  it("gives each textarea its own listbox ids", () => {
    const first = renderHook(() => useComposerCombobox({ open: true, count: 1, activeIndex: 0 }))
    const second = renderHook(() => useComposerCombobox({ open: true, count: 1, activeIndex: 0 }))
    expect(first.result.current.listboxId).not.toBe(second.result.current.listboxId)
  })
})

it("keeps the selected command across a refresh and keeps dismissed suggestions closed", () => {
  const web = { id: "web", command: "web", label: "Web search" }
  const model = { id: "model", command: "model", label: "Model" }
  const { result, rerender } = renderHook(
    commands => useSlashCommandInput("/", commands),
    { initialProps: [web, model] }
  )
  act(() => result.current.setSlashActiveIndex(1))
  rerender([model, web])
  expect(result.current.filteredSlashCommands[result.current.slashActiveIndex]).toBe(model)
  act(() => result.current.dismissSlashMenu())
  rerender([web, model])
  expect(result.current.showSlashMenu).toBe(false)
  const write = vi.fn()
  act(() => result.current.openSlashMenu(write))
  expect(write).not.toHaveBeenCalled()
  expect(result.current.showSlashMenu).toBe(true)
})
