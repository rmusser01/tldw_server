import { describe, expect, it } from "vitest"

import watchlistsLocale from "../../../../assets/locale/en/watchlists.json"

const flatten = (value: unknown, prefix = ""): Array<[string, string]> =>
  typeof value === "string"
    ? [[prefix, value]]
    : Object.entries(value as Record<string, unknown>).flatMap(([key, nested]) =>
        flatten(nested, prefix ? `${prefix}.${key}` : key)
      )

const copy = flatten(watchlistsLocale)
const keys = new Set(copy.map(([key]) => key))

describe("Watchlists English vocabulary", () => {
  it("has one pair of words for an update's state: read and unread", () => {
    // Reviewing a delivery destination is not an update's state.
    const updateCopy = copy.filter(([key]) => key !== "overview.latest.delivery.reviewAcknowledgement")
    expect(updateCopy.filter(([, text]) => /\b(un)?reviewed\b/i.test(text))).toEqual([])
  })

  it("says collected, not ingested", () => {
    expect(copy.filter(([, text]) => /\bingest/i.test(text.replace(/\{\{.*?\}\}/g, "")))).toEqual([])
  })

  it("has a singular for every plain count", () => {
    const counts = copy.filter(([key, text]) =>
      /^\{\{(count|total)\}\} (?:updates |feeds|monitors|runs|reports|alerts|items|sources)/.test(text) &&
      !/_(zero|one|two|few|many|other)$/.test(key)
    )
    expect(counts.length).toBeGreaterThan(5)
    expect(counts.map(([key]) => key).filter((key) => !keys.has(`${key}_one`))).toEqual([])
  })
})
