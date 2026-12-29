import { describe, expect, it } from "vitest"
import {
  SLASH_COMMANDS,
  applySlashCommand,
  filterSlashCommands,
  getActiveSlashQuery
} from "../slash-commands"

const byId = (id: string) => SLASH_COMMANDS.find((c) => c.id === id)!

describe("slash commands", () => {
  it("finds a slash that starts its line", () => {
    expect(getActiveSlashQuery("Intro\n/he", 9)).toEqual({ start: 6, end: 9, query: "he" })
    expect(getActiveSlashQuery("  /he", 5)).toEqual({ start: 2, end: 5, query: "he" })
  })
  it("ignores slashes inside words, paths and phrases", () => {
    expect(getActiveSlashQuery("and/or", 6)).toBeNull()
    expect(getActiveSlashQuery("/usr/bin", 8)).toBeNull()
    expect(getActiveSlashQuery("/two words", 10)).toBeNull()
  })
  it("filters by label word or id prefix", () => {
    expect(filterSlashCommands("he").map((c) => c.id)).toEqual(["h1", "h2", "h3"])
    expect(filterSlashCommands("").length).toBe(SLASH_COMMANDS.length)
    expect(filterSlashCommands("CHE").map((c) => c.id)).toEqual(["todo"])
  })
  it("applies a command and places the caret", () => {
    expect(applySlashCommand("Intro\n/he", { start: 6, end: 9 }, byId("h2"))).toEqual({
      content: "Intro\n## ",
      cursor: 9
    })
    expect(applySlashCommand("/co", { start: 0, end: 3 }, byId("code"))).toEqual({
      content: "```\n\n```",
      cursor: 4
    })
    expect(applySlashCommand("/corest", { start: 0, end: 3 }, byId("code"))).toEqual({
      content: "```\n\n```\nrest",
      cursor: 4
    })
  })
  // "Intro\n---" is a setext heading: the divider needs a blank line above text.
  it("puts a blank line before a divider that follows text", () => {
    expect(applySlashCommand("Intro\n/div", { start: 6, end: 10 }, byId("divider"))).toEqual({
      content: "Intro\n\n---\n",
      cursor: 11
    })
    expect(applySlashCommand("Intro\n\n/div", { start: 7, end: 11 }, byId("divider"))).toEqual({
      content: "Intro\n\n---\n",
      cursor: 11
    })
    expect(applySlashCommand("/div", { start: 0, end: 4 }, byId("divider"))).toEqual({
      content: "---\n",
      cursor: 4
    })
  })
})
