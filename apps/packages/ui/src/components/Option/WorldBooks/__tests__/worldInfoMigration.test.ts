import { describe, expect, it } from "vitest"
import { convertWorldBookImport } from "../worldBookInteropUtils"

const standalone = (fields: Record<string, unknown>) => ({
  entries: { "17": { uid: 17, comment: "The ferryman", key: ["ferry"], content: "One coin", ...fields } }
})

describe("World Info migration", () => {
  it("recognizes a standalone book, including nullable matching overrides and source state", () => {
    const result = convertWorldBookImport(standalone({
      disable: true, caseSensitive: true, matchWholeWords: false, order: 18
    }))
    expect(result.format).toBe("sillytavern")
    expect(result.payload?.entries[0]).toMatchObject({
      enabled: false, case_sensitive: true, whole_word_match: false, priority: 18
    })
    const inherited = convertWorldBookImport(standalone({ caseSensitive: null, matchWholeWords: null }))
    expect(inherited.payload?.entries[0]).toMatchObject({ case_sensitive: true, whole_word_match: true })
    expect(inherited.warnings.join(" ")).toMatch(/ferryman.*inherit/i)
  })

  it("keeps the source flags and order on an embedded card", () => {
    const result = convertWorldBookImport({
      data: { character_book: { name: "Quay", recursive_scanning: true, entries: [
        { name: "Tides", keys: ["tide"], enabled: false, insertion_order: 172, content: "Wait",
          extensions: { case_sensitive: true, match_whole_words: false } }
      ] } }
    })
    expect(result.payload?.world_book.recursive_scanning).toBe(true)
    expect(result.payload?.entries[0]).toMatchObject({
      enabled: false, case_sensitive: true, whole_word_match: false, priority: 100
    })
    expect(result.warnings.join(" ")).toMatch(/Tides.*172.*100/)
  })

  it.each([
    ["secondary keys", { selective: true, keysecondary: ["night"], selectiveLogic: 2 }, /secondary.*night/i],
    ["probability", { probability: 15, useProbability: true }, /probability/i],
    ["inclusion group", { group: "boats" }, /group/i],
    ["character restriction", { characterFilter: { names: ["Pilot"], isExclude: true } }, /character/i],
    ["embedded tag restriction", { extensions: { character_filter: { tags: ["voyage"] } } }, /character/i],
    ["generation restriction", { extensions: { triggers: ["swipe"] } }, /triggers/i],
    ["recursion", { extensions: { delay_until_recursion: 1 } }, /recursion/i],
    ["timing", { cooldown: 1 }, /cooldown/i],
    ["scan range", { scanDepth: 0 }, /scan.?depth/i],
    ["vector matching", { vectorized: true }, /vector/i],
    ["constant activation", { constant: true }, /constant/i],
    ["unknown restriction", { extensions: { moon_phase: "waxing" } }, /moon_phase/i],
    ["regex keyword", { key: ["/ferry/i"] }, /regex/i],
    ["activation decorator", { content: "@@dont_activate\nThe river waits." }, /decorator/i]
  ])("retains %s rules inactive and names the reason", (_label, fields, reason) => {
    const result = convertWorldBookImport(standalone(fields as Record<string, unknown>))
    expect(result.payload?.entries[0]?.enabled).toBe(false)
    expect(result.payload?.entries[0]?.keywords).not.toContain("night")
    const review = result.warnings.find((line) => line.includes("The ferryman"))
    expect(review).toMatch(/disabled|inactive/i)
    expect(review).toMatch(reason as RegExp)
  })

  it("keeps ordinary source defaults active, including empty optional filters", () => {
    const result = convertWorldBookImport(standalone({
      caseSensitive: false, matchWholeWords: false, keysecondary: [], selective: true,
      useProbability: false, probability: 0, scanDepth: null, position: 0, depth: 4,
      triggers: [], delayUntilRecursion: 0, cooldown: null, sticky: null,
      characterFilter: { isExclude: false, tags: [], names: [] }, group: "", groupWeight: 100
    }))
    expect(result.payload?.entries[0]).toMatchObject({ keywords: ["ferry"], enabled: true })
    expect(result.warnings.join(" ")).toMatch(/ferryman.*position/i)
  })

  it("lists each skipped source rule even when none can be imported", () => {
    const result = convertWorldBookImport({
      character_book: { entries: [
        { name: "Always here", keys: [], constant: true, content: "Keeper" },
        { comment: "Unwritten", keys: ["gate"], content: "" },
        null
      ] }
    })
    expect(result.payload?.entries).toEqual([])
    expect(result.warnings.join(" ")).toMatch(/Skipped.*Always here.*constant/i)
    expect(result.warnings.join(" ")).toMatch(/Skipped.*Unwritten/i)
    expect(result.warnings.join(" ")).toMatch(/Skipped.*entry 3/i)
  })

  it("distinguishes an explicit Kobold wrapper and an ambiguous legacy export", () => {
    const entries = { "1": { key: ["ferry"], content: "One coin", constant: true } }
    expect(convertWorldBookImport({ world_info: { entries } }).format).toBe("kobold")
    const ambiguous = convertWorldBookImport({ entries })
    expect(ambiguous.warnings.join(" ")).toMatch(/ambiguous|inferred|cannot identify/i)
    expect(ambiguous.payload?.entries[0]?.enabled).toBe(false)
  })
})

describe("review fidelity", () => {
  it("preserves native recursive source settings and metadata without converting them as foreign fields", () => {
    const entry = { keywords: ["port"], content: "Harbor", priority: 0, enabled: true,
      group: "coasts", recursive_scanning: false, metadata: { region: "north" } }
    const native = convertWorldBookImport({ world_book: { name: "Coast" }, entries: [entry] })
    expect(native.warnings).toEqual([])
    expect(native.payload?.entries[0]).toMatchObject(entry)
  })

  it("retains an unnamed standalone book's filename and the source rule name", () => {
    const result = convertWorldBookImport(standalone({}), "Port cities.json")
    expect(result.payload?.world_book.name).toBe("Port cities")
    expect(result.payload?.entries[0]).toMatchObject({ metadata: { source_name: "The ferryman" } })
  })

  it("names the secondary condition and its mode in the review", () => {
    const result = convertWorldBookImport({
      character_book: { entries: [{ keys: ["harbor"], secondary_keys: ["fog", "snow"],
        name: "Visibility", selective: true, content: "Dark", extensions: { selectiveLogic: 2 } }] }
    })
    expect(result.warnings.join(" ")).toMatch(/Visibility.*NOT ANY.*fog, snow/i)
    expect(result.payload?.entries[0]).toMatchObject({ enabled: false, keywords: ["harbor"] })
  })

  it("never interprets malformed secondary restrictions as empty or extension-level switches as inert", () => {
    for (const fields of [{ keysecondary: { key: "fog" } }, { extensions: { enabled: false } }]) {
      expect(convertWorldBookImport(standalone(fields)).payload?.entries[0]?.enabled).toBe(false)
    }
  })

  it("keeps source-wide constraints inactive even if the entries are later merged", () => {
    const result = convertWorldBookImport({
      ...standalone({}), scan_depth: 4, extensions: { moon: { only: "night" } }
    })
    expect(result.payload?.entries[0]?.enabled).toBe(false)
    expect(result.warnings.join(" ")).toMatch(/ferryman.*book scan depth.*moon/i)
  })
})

it("converts an embedded position override into a placement warning without disabling ordinary keywords", () => {
  const raw = {
    data: { character_book: { entries: [{
      name: "Ordinary rule", keys: ["harbor"], content: "Ships", position: "before_char",
      case_sensitive: true, extensions: { position: 0, case_sensitive: true }
    }] } }
  }
  const result = convertWorldBookImport(raw)
  expect(result.payload?.entries[0]?.enabled).toBe(true)
  expect(result.warnings.join(" ")).toMatch(/Ordinary rule.*position/i)
})

it("keeps imported rules inactive for unsupported book restrictions and a disabled source book", () => {
  for (const outer of [{ enabled: false }, { characterFilter: { names: ["Pilot"] } }]) {
    const result = convertWorldBookImport({ ...standalone({}), ...outer })
    expect(result.payload?.entries[0]?.enabled).toBe(false)
    expect(result.warnings.join(" ")).toMatch(/The ferryman.*disabled/i)
  }
})

it("lists disabled and skipped rule counts in the review", () => {
  const result = convertWorldBookImport({
    character_book: { entries: [
      { keys: ["harbor"], content: "Ships" },
      { keys: ["storm"], content: "Stay ashore", constant: true },
      { keys: [], content: "" }
    ] }
  })
  expect(result.summary).toEqual({ enabled: 1, disabled: 1, skipped: 1 })
})

it("keeps secondary conditions from either source spelling when both are present", () => {
  const result = convertWorldBookImport(standalone({
    keysecondary: [], secondary_keys: ["fog"], selective: true
  }))
  expect(result.payload?.entries[0]).toMatchObject({ keywords: ["ferry"], enabled: false })
  expect(result.warnings.join(" ")).toMatch(/secondary.*fog/i)
})

it("reports both source ordering fields when an embedded rule defines a separate budget priority", () => {
  const result = convertWorldBookImport({
    character_book: { entries: [
      { name: "Lantern", keys: ["wick"], content: "Light", insertion_order: 10, priority: 95 }
    ] }
  })
  expect(result.warnings.join(" ")).toMatch(/Lantern.*10.*95/i)
})
