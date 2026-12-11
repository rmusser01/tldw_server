import { describe, expect, it } from "vitest"
import {
  normalizeNotebookCollectionFromServer,
  normalizeNotebookKeywords,
  normalizeNotebookOptions
} from "../notes-manager-utils"
import { NOTES_NOTEBOOKS_SETTING } from "@/services/settings/ui-settings"

/**
 * W7-4 (decision 40, #3101): the server takes at most 20 tags in a notes
 * search, so a saved filter keeps at most 20. An older filter with more is
 * trimmed when it loads, and remembers how many tags it lost so the sidebar
 * can say so.
 */
const tags = (count: number) => Array.from({ length: count }, (_value, index) => `tag${index + 1}`)

describe("saved filter tag cap", () => {
  it("saves at most 20 tags", () => {
    expect(normalizeNotebookKeywords(tags(25))).toEqual(tags(20))
  })

  it("trims a server filter with more than 20 tags and counts the dropped ones", () => {
    expect(
      normalizeNotebookCollectionFromServer({ id: 4, name: "Old", keywords: tags(23) })
    ).toEqual({ id: 4, name: "Old", keywords: tags(20), droppedKeywordCount: 3 })
  })

  it("leaves a filter of 20 tags or fewer unmarked", () => {
    expect(
      normalizeNotebookCollectionFromServer({ id: 5, name: "Fits", keywords: tags(20) })
    ).toEqual({ id: 5, name: "Fits", keywords: tags(20) })
  })

  it("keeps the dropped count when the options are normalized again", () => {
    const [option] = normalizeNotebookOptions([
      normalizeNotebookCollectionFromServer({ id: 4, name: "Old", keywords: tags(23) })
    ])

    expect(option).toEqual({ id: 4, name: "Old", keywords: tags(20), droppedKeywordCount: 3 })
  })

  it("trims a locally stored filter on load and counts the dropped tags", () => {
    expect(
      NOTES_NOTEBOOKS_SETTING.coerce?.([{ id: 2, name: "Local", keywords: tags(22) }])
    ).toEqual([{ id: 2, name: "Local", keywords: tags(20), droppedKeywordCount: 2 }])
  })
})
