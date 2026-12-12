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
 * trimmed when it loads, and keeps the names of the tags it left out, so the
 * sidebar can name them and storing the filter again does not lose them.
 */
const tags = (count: number) => Array.from({ length: count }, (_value, index) => `tag${index + 1}`)

describe("saved filter tag cap", () => {
  it("saves at most 20 tags", () => {
    expect(normalizeNotebookKeywords(tags(25))).toEqual(tags(20))
  })

  it("trims a server filter with more than 20 tags and keeps the left-out names", () => {
    expect(
      normalizeNotebookCollectionFromServer({ id: 4, name: "Old", keywords: tags(23) })
    ).toEqual({ id: 4, name: "Old", keywords: tags(20), droppedKeywords: ["tag21", "tag22", "tag23"] })
  })

  it("leaves a filter of 20 tags or fewer unmarked", () => {
    expect(
      normalizeNotebookCollectionFromServer({ id: 5, name: "Fits", keywords: tags(20) })
    ).toEqual({ id: 5, name: "Fits", keywords: tags(20) })
  })

  it("keeps the left-out names when the options are normalized again", () => {
    const [option] = normalizeNotebookOptions([
      normalizeNotebookCollectionFromServer({ id: 4, name: "Old", keywords: tags(23) })
    ])

    expect(option).toEqual({
      id: 4,
      name: "Old",
      keywords: tags(20),
      droppedKeywords: ["tag21", "tag22", "tag23"]
    })
  })

  it("trims a locally stored filter on load and keeps the left-out names", () => {
    expect(
      NOTES_NOTEBOOKS_SETTING.coerce?.([{ id: 2, name: "Local", keywords: tags(22) }])
    ).toEqual([{ id: 2, name: "Local", keywords: tags(20), droppedKeywords: ["tag21", "tag22"] }])
  })

  // The trimmed filter is written back on the next save of the settings, so
  // the left-out names must survive a store-and-read round trip.
  it("loses no tag when a trimmed local filter is stored and read again", () => {
    const once = NOTES_NOTEBOOKS_SETTING.coerce?.([{ id: 2, name: "Local", keywords: tags(22) }])
    const twice = NOTES_NOTEBOOKS_SETTING.coerce?.(JSON.parse(JSON.stringify(once)))

    expect(twice).toEqual(once)
    expect([...(twice?.[0].keywords ?? []), ...(twice?.[0].droppedKeywords ?? [])]).toEqual(tags(22))
  })
})
