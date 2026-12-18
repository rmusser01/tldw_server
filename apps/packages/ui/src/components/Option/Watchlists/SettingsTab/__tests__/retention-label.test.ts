import { describe, expect, it } from "vitest"
import { formatRetention } from "../retention-label"

const t = (_key: string, fallback: string) => fallback

describe("formatRetention", () => {
  it.each([
    [0, "Until you delete them"],
    [null, "Until you delete them"],
    [undefined, "Until you delete them"]
  ])("says reports with no limit (%s) are kept", (seconds, label) => {
    expect(formatRetention(seconds, t as never)).toBe(label)
  })

  it("spells out a limit", () => {
    expect(formatRetention(86_400, t as never)).toBe("1 day")
    expect(formatRetention(3_600, t as never)).toBe("1 hour")
  })
})
