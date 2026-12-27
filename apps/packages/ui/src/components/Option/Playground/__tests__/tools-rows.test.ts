import type { TFunction } from "i18next"
import { describe, expect, it } from "vitest"
import {
  characterValueLine,
  interactiveRowState,
  sourcesValueLine,
  thisChatHint,
  webSearchRowState,
  webSearchSupport
} from "../tools-rows"

const t = ((_key: string, fallback: string, vars?: Record<string, unknown>) =>
  fallback.replace(/\{\{(\w+)\}\}/g, (_m, name: string) => String(vars?.[name]))) as unknown as TFunction
const BLOCKED = "A saved role-play chat can't send this. Start a new chat to use it."

describe("Tools value lines", () => {
  it("lists pinned results, tabs and files", () => {
    expect(sourcesValueLine({ pinned: 2, tabs: 3, files: 0, sourcesOnly: false, savedRoleplay: false }, t)).toEqual({
      value: "2 pinned · 3 tabs",
      reason: null
    })
  })

  it("says Nothing pinned", () => {
    expect(sourcesValueLine({ pinned: 0, tabs: 0, files: 0, sourcesOnly: false, savedRoleplay: false }, t).value).toBe("Nothing pinned")
  })

  it("adds answers only from sources", () => {
    expect(sourcesValueLine({ pinned: 0, tabs: 0, files: 0, sourcesOnly: true, savedRoleplay: false }, t).value).toBe(
      "Nothing pinned · answers only from sources"
    )
  })

  it("warns about pinned sources in a saved role-play chat", () => {
    expect(sourcesValueLine({ pinned: 1, tabs: 0, files: 0, sourcesOnly: false, savedRoleplay: true }, t).reason).toBe(BLOCKED)
    expect(sourcesValueLine({ pinned: 0, tabs: 0, files: 0, sourcesOnly: false, savedRoleplay: true }, t).reason).toBeNull()
  })

  it("won't turn Web search on while answers come only from sources", () => {
    expect(webSearchRowState({ on: false, sourcesOnly: true, savedRoleplay: false }, t)).toEqual({
      value: "Off",
      canTurnOn: false,
      reason: "Can't search the web while answers come only from your sources"
    })
  })

  it("won't turn Web search on in a saved role-play chat, but turns it off", () => {
    expect(webSearchRowState({ on: false, sourcesOnly: false, savedRoleplay: true }, t)).toEqual({ value: "Off", canTurnOn: false, reason: BLOCKED })
    expect(webSearchRowState({ on: true, sourcesOnly: false, savedRoleplay: true }, t)).toEqual({
      value: "Searches the web before each answer",
      canTurnOn: true,
      reason: BLOCKED
    })
  })

  it("lets Web search turn on in an ordinary chat", () => {
    expect(webSearchRowState({ on: false, sourcesOnly: false, savedRoleplay: false }, t)).toEqual({ value: "Off", canTurnOn: true, reason: null })
  })

  it("reads the character and whether the scene is on", () => {
    expect(characterValueLine({ name: "Ada Lovelace", sceneOn: true }, t)).toBe("Ada Lovelace · scene on")
    expect(characterValueLine({ name: "Ada Lovelace", sceneOn: false }, t)).toBe("Ada Lovelace")
    expect(characterValueLine({ name: null, sceneOn: false }, t)).toBe("None")
  })

  it("disables turning on Interactive answer in a saved role-play chat", () => {
    expect(interactiveRowState({ on: false, savedRoleplay: true, sending: false }, t)).toMatchObject({ canTurnOn: false, reason: BLOCKED })
    expect(interactiveRowState({ on: true, savedRoleplay: true, sending: false }, t)).toMatchObject({ canTurnOn: true })
    expect(interactiveRowState({ on: false, savedRoleplay: false, sending: false }, t)).toEqual({
      value: "Reply with buttons and forms where useful",
      canTurnOn: true,
      reason: null
    })
  })

  it("says a temporary chat's values last while it is open", () => {
    expect(thisChatHint(true, t)).toBe("Kept while this temporary chat is open")
    expect(thisChatHint(false, t)).toBe("Saved with this conversation")
  })
})

describe("webSearchSupport", () => {
  it("is unknown only while capabilities load", () => {
    expect(webSearchSupport(true, null)).toBeNull()
  })

  it("counts a failed capabilities load as no web search", () => {
    expect(webSearchSupport(false, null)).toBe(false)
  })

  it("follows the server once capabilities arrive", () => {
    expect(webSearchSupport(false, { hasWebSearch: true })).toBe(true)
  })
})
