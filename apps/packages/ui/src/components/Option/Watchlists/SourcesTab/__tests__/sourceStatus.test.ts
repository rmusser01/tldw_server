import { describe, expect, it, vi } from "vitest"
import { getSourceHealthCategory, getSourceStatusVisual } from "../sourceStatus"

describe("getSourceStatusVisual", () => {
  it("returns inactive when source is disabled", () => {
    expect(getSourceStatusVisual("ok", false)).toEqual({
      color: "default",
      label: "Inactive",
      iconToken: "neutral"
    })
  })

  it("returns mapped statuses for known values", () => {
    expect(getSourceStatusVisual("ok", true)).toEqual({
      color: "green",
      label: "Healthy",
      iconToken: "healthy"
    })
    expect(getSourceStatusVisual("deferred", true)).toEqual({
      color: "gold",
      label: "Deferred",
      iconToken: "attention"
    })
    expect(getSourceStatusVisual("failed", true)).toEqual({
      color: "red",
      label: "Failed",
      iconToken: "error"
    })
  })

  it("normalizes unknown statuses into title case", () => {
    expect(getSourceStatusVisual("source_timeout_warning", true)).toEqual({
      color: "default",
      label: "Source Timeout Warning",
      iconToken: "neutral"
    })
  })

  it.each([
    ["error:404", "Not found (404)"],
    ["error:403", "Access denied (403)"],
    ["error:503", "Server error (503)"],
    ["error:400", "Error (400)"],
    ["error:processing", "Could not read articles"],
    ["error:extraction", "Could not read articles"],
    ["error", "Error"]
  ])("shows %s as an error in plain language", (status, label) => {
    expect(getSourceStatusVisual(status, true)).toEqual({ color: "red", label, iconToken: "error" })
  })

  it.each([
    ["partial:extraction", "Some articles unreadable", "gold", "attention"],
    ["not_modified", "No changes", "green", "healthy"],
    ["not_modified_backoff:3600", "No changes", "green", "healthy"],
    ["forum_disabled", "Forums turned off", "default", "neutral"],
    ["skipped:no_urls", "Skipped", "gold", "attention"]
  ])("maps %s", (status, label, color, iconToken) => {
    expect(getSourceStatusVisual(status, true)).toEqual({ color, label, iconToken })
  })

  it.each([
    ["paused:404", "Paused: Not found (404)"],
    ["paused", "Paused after errors"]
  ])("says why a feed was paused only when inactive: %s", (status, label) => {
    const visual = { color: "gold", label, iconToken: "attention" }
    expect(getSourceStatusVisual(status, false)).toEqual(visual)
    expect(getSourceStatusVisual(status, true)).toEqual({
      color: "blue",
      label: "Pending",
      iconToken: "activity"
    })
  })

  it("translates labels and keeps the code as a variable", () => {
    const t = vi.fn((key: string, _text: string, vars?: Record<string, unknown>) =>
      `${key}${vars ? JSON.stringify(vars) : ""}`
    )
    expect(getSourceStatusVisual("error:404", true, t).label).toBe(
      'watchlists:sources.statusLabels.notFound{"code":"404"}'
    )
    expect(getSourceStatusVisual("ok", false, t).label).toBe("watchlists:sources.statusLabels.inactive")
    getSourceStatusVisual("paused:503", false, t)
    expect(t).toHaveBeenLastCalledWith("watchlists:sources.statusLabels.pausedReason", "Paused: {{reason}}", {
      reason: 'watchlists:sources.statusLabels.serverError{"code":"503"}'
    })
  })

  it("returns unknown when status is empty", () => {
    expect(getSourceStatusVisual(null, true)).toEqual({
      color: "default",
      label: "Unknown",
      iconToken: "neutral"
    })
  })
})

describe("getSourceHealthCategory", () => {
  const futureDefer = new Date(Date.now() + 3600_000).toISOString()

  it("treats quiet 304 adaptive backoff without errors as healthy (ADR-109)", () => {
    expect(
      getSourceHealthCategory({
        active: true,
        status: "not_modified_backoff:3600",
        defer_until: futureDefer,
        consec_errors: 0
      })
    ).toBe("healthy")
  })

  it("treats error-backed deferral as error", () => {
    expect(
      getSourceHealthCategory({
        active: true,
        status: "error:429",
        defer_until: futureDefer,
        consec_errors: 2
      })
    ).toBe("error")
  })
})
