import { describe, expect, it } from "vitest"
import { formatRelativeHomeTimestamp } from "../utils/time"

describe("formatRelativeHomeTimestamp", () => {
  const now = Date.parse("2026-12-04T12:00:00Z")

  it("formats recent relative intervals cleanly", () => {
    expect(formatRelativeHomeTimestamp("2026-12-04T11:59:40Z", now).label).toBe("Just now")
    expect(formatRelativeHomeTimestamp("2026-12-04T11:45:00Z", now).label).toBe("15m ago")
    expect(formatRelativeHomeTimestamp("2026-12-04T09:00:00Z", now).label).toBe("3h ago")
    expect(formatRelativeHomeTimestamp("2026-12-03T10:00:00Z", now).label).toBe("Yesterday")
    expect(formatRelativeHomeTimestamp("2026-12-01T10:00:00Z", now).label).toBe("3d ago")
  })

  it("falls back to short month/day for older timestamps and includes ISO dateTime", () => {
    const res = formatRelativeHomeTimestamp("2026-11-12T08:00:00Z", now)
    expect(res.label).toBe("Nov 12")
    expect(res.dateTime).toBe("2026-11-12T08:00:00.000Z")
    expect(res.title).toBeTruthy()
  })

  it("handles null or invalid dates safely", () => {
    expect(formatRelativeHomeTimestamp(null, now)).toEqual({ label: "Recently" })
    expect(formatRelativeHomeTimestamp("not-a-date", now)).toEqual({ label: "Recently" })
  })
})
