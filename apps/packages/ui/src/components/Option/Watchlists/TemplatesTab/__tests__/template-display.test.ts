import { describe, expect, it } from "vitest"
import { getTemplateDisplay } from "../template-display"

const t = (_key: string, fallback: string) => fallback

describe("getTemplateDisplay", () => {
  it("names and describes the templates that ship with the server", () => {
    expect(getTemplateDisplay({ name: "briefing_markdown", description: null }, t as never)).toEqual({
      name: "Briefing",
      description: "Numbered list of updates with short summaries."
    })
  })

  it("leaves the names people chose alone", () => {
    expect(getTemplateDisplay({ name: "team_weekly-notes", description: "For Mondays" }, t as never)).toEqual({
      name: "team_weekly-notes",
      description: "For Mondays"
    })
  })

  it("lets a saved description replace the built-in one", () => {
    expect(getTemplateDisplay({ name: "mece_markdown", description: "Ours" }, t as never).description).toBe("Ours")
  })

  it("leaves a missing description empty", () => {
    expect(getTemplateDisplay({ name: "custom", description: "" }, t as never).description).toBe("")
  })
})
