import { describe, expect, it } from "vitest"
import { getSourceStatusVisual } from "../sourceStatus"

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

  it("returns unknown when status is empty", () => {
    expect(getSourceStatusVisual(null, true)).toEqual({
      color: "default",
      label: "Unknown",
      iconToken: "neutral"
    })
  })
})
