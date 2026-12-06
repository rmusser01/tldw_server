import { describe, expect, it } from "vitest"
import { describeNextRun } from "../next-run"

const t = (_key: string, fallback: string | { defaultValue: string }, options?: Record<string, unknown>) =>
  (typeof fallback === "string" ? fallback : fallback.defaultValue).replace(/\{\{(\w+)\}\}/g, (_, token) => String(options?.[token] ?? ""))

const inMinutes = (minutes: number) => new Date(Date.now() + minutes * 60_000).toISOString()

describe("describeNextRun", () => {
  it("says when a run is still ahead", () => {
    expect(describeNextRun(inMinutes(50), t as never)).toMatch(/^Next run /)
  })

  it("does not call a missed run the next run", () => {
    expect(describeNextRun(inMinutes(-50), t as never)).toMatch(/^Overdue, was due .*ago$/)
  })

  it("leaves a run that is starting right now alone", () => {
    expect(describeNextRun(inMinutes(-0.5), t as never)).toMatch(/^Next run /)
  })
})
