import { readdirSync, readFileSync } from "node:fs"
import path from "node:path"
import { describe, expect, it } from "vitest"
import { watchlistsTutorials } from "@/tutorials/definitions/watchlists"

const root = path.join(process.cwd(), "src/assets/locale")

const flatten = (value: unknown, prefix = ""): Array<[string, string]> =>
  typeof value === "string"
    ? [[prefix, value]]
    : Object.entries(value as Record<string, unknown>).flatMap(([key, nested]) =>
        flatten(nested, prefix ? `${prefix}.${key}` : key)
      )

const read = (language: string, namespace = "watchlists"): Map<string, string> =>
  new Map(flatten(JSON.parse(readFileSync(path.join(root, language, `${namespace}.json`), "utf8"))))

const english = read("en")
const languages = readdirSync(root).filter((language) => language !== "en")

const sourceFiles = (dir: string): string[] =>
  readdirSync(dir, { withFileTypes: true }).flatMap((entry) => {
    const full = path.join(dir, entry.name)
    if (entry.isDirectory()) return entry.name === "__tests__" ? [] : sourceFiles(full)
    return /\.tsx?$/.test(entry.name) ? [full] : []
  })

const withoutPlural = (key: string): string => key.replace(/_(zero|one|two|few|many|other)$/, "")

it("has English copy for every Watchlists key the page uses", () => {
  const families = new Set([...english.keys()].map(withoutPlural))
  const used = sourceFiles(path.join(process.cwd(), "src/components/Option/Watchlists")).flatMap((file) =>
    [...readFileSync(file, "utf8").matchAll(/"watchlists:([\w.-]+[\w-])"/g)].map((match) => match[1])
  )
  expect(used.length).toBeGreaterThan(1000)
  expect([...new Set(used)].filter((key) => !english.has(key) && !families.has(key))).toEqual([])
})

it("shows the text written in the code for each tooltip with a literal title", () => {
  // The locale file wins over the text in the code, so a reused key or outdated copy shows the wrong tooltip.
  const tooltips = sourceFiles(path.join(process.cwd(), "src/components/Option/Watchlists")).flatMap((file) =>
    [
      ...readFileSync(file, "utf8").matchAll(
        /<Tooltip\s+title=\{\s*t\(\s*"watchlists:([\w.-]+)",\s*("(?:[^"\\]|\\.)*")/g
      )
    ].map((match) => ({ key: match[1], written: JSON.parse(match[2]) as string }))
  )
  expect(tooltips.length).toBeGreaterThan(10)
  expect(tooltips.filter(({ key, written }) => english.get(key) !== written)).toEqual([])
})

it("shows the text written in the code in the visual template editor", () => {
  const file = path.join(process.cwd(), "src/components/Option/Watchlists/TemplatesTab/VisualComposerPane.tsx")
  const texts = [
    ...readFileSync(file, "utf8").matchAll(/\bt\(\s*"watchlists:([\w.-]+)",\s*("(?:[^"\\]|\\.)*")/g)
  ].map((match) => ({ key: match[1], written: JSON.parse(match[2]) as string }))
  expect(texts.length).toBeGreaterThan(10)
  expect(texts.filter(({ key, written }) => english.get(key) !== written)).toEqual([])
})

const tourTexts = watchlistsTutorials
  .flatMap((tour) => [
    { key: tour.labelKey, written: tour.labelFallback },
    { key: tour.descriptionKey, written: tour.descriptionFallback },
    ...tour.steps.flatMap((step) => [
      { key: step.titleKey, written: step.titleFallback },
      { key: step.contentKey, written: step.contentFallback }
    ])
  ])
  .map(({ key, written }) => ({ key: key.replace("tutorials:", ""), written }))

it("shows the text written in the code in the Watchlists tour", () => {
  const copy = read("en", "tutorials")
  expect(tourTexts.filter(({ key, written }) => copy.get(key) !== written)).toEqual([])
})

it.each(["en", ...languages])("names the Setup & Health tab the same everywhere in %s", (language) => {
  const copy = read(language)
  const name = copy.get("subViews.collect")
  expect(name).toBeTruthy()
  expect(copy.get("mobileNav.collectGroup")).toBe(name)
  expect(read(language, "tutorials").get("watchlists.basics.setupHealthTitle")).toBe(name)
})

const resolveNested = (tree: Record<string, unknown>, dottedKey: string): unknown => {
  let cursor: unknown = tree
  for (const segment of dottedKey.split(".")) {
    if (cursor == null || typeof cursor !== "object" || !(segment in (cursor as Record<string, unknown>))) {
      return undefined
    }
    cursor = (cursor as Record<string, unknown>)[segment]
  }
  return cursor
}

it("never resolves a Watchlists translation key in any namespace to a non-string object", () => {
  const localeCache = new Map<string, Record<string, unknown>>()
  const readNamespaceTree = (namespace: string): Record<string, unknown> | null => {
    if (localeCache.has(namespace)) return localeCache.get(namespace) ?? null
    const filePath = path.join(root, "en", `${namespace}.json`)
    try {
      const parsed = JSON.parse(readFileSync(filePath, "utf8")) as Record<string, unknown>
      localeCache.set(namespace, parsed)
      return parsed
    } catch {
      return null
    }
  }

  const objectCollisions: string[] = []
  for (const file of sourceFiles(path.join(process.cwd(), "src/components/Option/Watchlists"))) {
    const content = readFileSync(file, "utf8")
    for (const match of content.matchAll(/\bt\(\s*["']([a-zA-Z0-9_-]+):([\w.-]+[\w-])["']([^)]*)\)/g)) {
      const [, namespace, key, trailingArgs] = match
      if (/returnObjects\s*:\s*true/.test(trailingArgs)) continue
      const tree = readNamespaceTree(namespace)
      if (!tree) continue
      const resolved = resolveNested(tree, key)
      if (resolved !== undefined && typeof resolved !== "string") {
        objectCollisions.push(`${namespace}:${key} (${path.relative(process.cwd(), file)})`)
      }
    }
  }

  expect([...new Set(objectCollisions)]).toEqual([])
})
const placeholders = (text: string): string[] =>
  [...new Set([...text.matchAll(/{{\s*(\w+)\s*}}/g)].map((match) => match[1]))].sort()

// Names, addresses, code samples and technical terms that read the same in all or most languages.
const sameAsEnglish = new Set([
  "alerts.matchModes.regex",
  "alerts.ruleKinds.cve",
  "alerts.ruleKinds.ioc",
  "alerts.ruleKinds.regex",
  "discoveryChat.sourceType.rss",
  "jobs.form.audioBackgroundTrackPlaceholder",
  "jobs.form.audioVoiceMapPlaceholder",
  "jobs.form.emailBodyHtml",
  "outputs.chatbookPath",
  "overview.latest.delivery.chatbookDestination",
  "overview.onboarding.quickSetup.placeholders.sourceUrl",
  "overview.pipelineSetup.fields.chatbookDelivery",
  "overview.pipelineSetup.receipt.destinations.chatbook",
  "settings.diagnostics.adminCrossUser",
  "sources.columns.url",
  "sources.form.contentSelectorPlaceholder",
  "sources.form.dateSelectorPlaceholder",
  "sources.form.guidSelectorPlaceholder",
  "sources.form.itemSelectorPlaceholder",
  "sources.form.linkSelectorPlaceholder",
  "sources.form.summarySelectorPlaceholder",
  "sources.form.titleSelectorPlaceholder",
  "sources.form.url",
  "starterLists.timezonePlaceholder",
  "templates.namePlaceholder"
])

const wordCount = (text: string): number =>
  (text.replace(/{{.*?}}/g, " ").match(/\p{L}{2,}/gu) ?? []).length

const leftInEnglish = (copy: Map<string, string>, minimumWords: number): string[] =>
  [...copy]
    .filter(
      ([key, text]) =>
        text === english.get(key) && wordCount(text) >= minimumWords && !sameAsEnglish.has(key)
    )
    .map(([key]) => key)

it("does not leave a label in English in most languages", () => {
  // A short label can be the same word in a few languages ("Status", "Format"), but not in most of them.
  const counts = new Map<string, number>()
  for (const key of languages.flatMap((language) => leftInEnglish(read(language), 1))) {
    counts.set(key, (counts.get(key) ?? 0) + 1)
  }
  expect([...counts].filter(([, count]) => count > languages.length / 2).map(([key]) => key)).toEqual([])
})

describe.each(languages)("Watchlists copy in %s", (language) => {
  const copy = read(language)

  it("does not leave a phrase in English", () => {
    expect(leftInEnglish(copy, 3)).toEqual([])
  })

  it("translates every text of the tour", () => {
    const tour = read(language, "tutorials")
    expect(tourTexts.filter(({ key, written }) => [undefined, written].includes(tour.get(key)))).toEqual([])
  })

  it("has every English string", () => {
    expect([...english.keys()].filter((key) => !copy.has(key))).toEqual([])
  })

  it("uses the placeholders English uses", () => {
    const problems = [...copy].filter(([key, text]) => {
      const source = english.get(key) ?? english.get(withoutPlural(key)) ?? english.get(`${withoutPlural(key)}_one`)
      if (source === undefined) return false
      const wanted = placeholders(source)
      const found = placeholders(text)
      // A form for zero, one or two may say the number in words.
      const optional = /_(zero|one|two)$/.test(key) ? wanted.filter((name) => name !== "count") : wanted
      return String(found) !== String(wanted) && String(found) !== String(optional)
    })
    expect(problems).toEqual([])
  })

  it("does not build plurals by adding a letter", () => {
    expect([...copy].filter(([, text]) => /{{\w*plural}}/i.test(text))).toEqual([])
  })
})
