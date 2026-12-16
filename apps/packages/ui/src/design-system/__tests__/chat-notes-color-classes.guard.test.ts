/**
 * CC-12 (#3101): the improve-prompt menu used `bg-popover` and
 * `text-popover-foreground`, which neither Tailwind config defines, so the
 * menu rendered with a transparent background over the composer. Tailwind
 * silently drops unknown classes, so this guard asks Tailwind itself which
 * colour utilities in Chat and Notes produce no CSS.
 */
import { readdirSync, readFileSync } from "node:fs"
import { createRequire } from "node:module"
import path from "node:path"
import { fileURLToPath } from "node:url"
import postcss from "postcss"
import tailwindcss from "tailwindcss"
import { beforeAll, describe, expect, it } from "vitest"

import { analyzeDriftSource } from "../../../scripts/design-system-drift-rules.mjs"
import { buildTokenAuthority, TOKEN_SOURCE_PATHS } from "../../../scripts/design-system-drift-tokens.mjs"

const require = createRequire(import.meta.url)
const testDir = path.dirname(fileURLToPath(import.meta.url))
const srcRoot = path.resolve(testDir, "../..")
const appsRoot = path.resolve(srcRoot, "../../..")

const roots = [
  "components/Chat", "components/Notes", "components/Sidepanel/Chat",
  "components/Option/Playground", "components/Option/ChatWorkspace",
  "components/Common/Playground", "components/Common/ChatSidebar",
  "components/Common/NotesDock", "components/Common/PromptAssist",
  "components/Common/PersonaBuddy", "components/Layouts"
]

const sourceFiles = [
  ...roots.flatMap(root => readdirSync(path.join(srcRoot, root), { recursive: true, encoding: "utf8" })
    .filter(file => /\.tsx?$/.test(file) && !/(?:__tests__|\.(?:test|spec|stories)\.)/.test(file))
    .map(file => path.join(root, file))),
  ...readdirSync(path.join(srcRoot, "components/Common"))
    .filter(file => /^(?:Chat|CharacterSelect|AssistantSelect|ModelSelect|McpToolSelector|Markdown|CodeBlock|TableBlock|PromptSelect).*\.tsx$/.test(file))
    .map(file => "components/Common/" + file),
  "routes/option-notes.tsx", "routes/option-chat.tsx", "routes/option-chat-workspace.tsx", "routes/sidepanel-chat.tsx"
]

const authority = buildTokenAuthority({
  sources: TOKEN_SOURCE_PATHS.map(file => ({
    path: file, source: readFileSync(path.resolve(appsRoot, "..", file), "utf8")
  }))
})

// Tailwind resolves overloaded prefixes like text-sm and border-solid too.
// Check complete named utilities, leaving arbitrary values to the advisory report.
const COLOR_UTILITY =
  /^(?:bg|text|border|ring|outline|fill|stroke|divide|placeholder|from|via|to|accent|caret|decoration|shadow)-[a-zA-Z][\w-]*(?:\/[\d.]+)?$/

const collectCandidates = (source: string, file = "fixture.tsx") => {
  const candidates = new Map<string, Set<number>>()
  const { diagnostics } = analyzeDriftSource({
    path: "apps/packages/ui/src/" + file, source, authority,
    onUtility(base: string, line: number) {
      if (!COLOR_UTILITY.test(base)) return
      const lines = candidates.get(base) ?? new Set<number>()
      lines.add(line)
      candidates.set(base, lines)
    }
  })
  const failure = diagnostics.find(item => item.code === "parse-error")
  if (failure) throw new Error(file + ": " + failure.message)
  return candidates
}

const generatedSelectors = async (client: string, classes: string[]) => {
  const config = require(path.resolve(appsRoot, client, "tailwind.config.js"))
  const result = await postcss([
    tailwindcss({
      ...config,
      content: [{ raw: `<div class="${classes.join(" ")}"></div>` }]
    })
  ]).process("@tailwind utilities;", { from: undefined })
  const selectors = new Set<string>()
  result.root.walkRules((rule) => {
    for (const selector of rule.selectors) {
      selectors.add(selector.replace(/^\./, "").replace(/\\/g, "").split(/[:\s>]/)[0])
    }
  })
  return selectors
}

describe("Chat and Notes colour classes", () => {
  const locations = new Map<string, string[]>()
  beforeAll(() => {
    for (const file of sourceFiles.sort()) {
      const source = readFileSync(path.join(srcRoot, file), "utf8")
      for (const [name, lines] of collectCandidates(source, file)) {
        const matches = locations.get(name) ?? []
        for (const line of lines) matches.push(file + ":" + line + " " + name)
        locations.set(name, matches)
      }
    }
  }, 60_000)

  it.each(["tldw-frontend", "extension"])(
    "uses only colour utilities that the %s theme defines",
    async (client) => {
      const candidates = [...locations.keys()]
      expect(candidates.length).toBeGreaterThan(10)
      const selectors = await generatedSelectors(client, [...candidates, "bg-missing-cc12", "bg-primary/10"])
      expect(selectors.has("bg-missing-cc12")).toBe(false)
      expect(selectors.has("bg-primary/10")).toBe(true)
      const missing = candidates.filter(name => !selectors.has(name))
      expect(missing.flatMap(name => locations.get(name))).toEqual([])
    },
    30_000
  )
})

it("collects static class tokens without treating prose or imports as utilities", () => {
  const source = [
    'import helper from "./text-helper"',
    'const hint = "Go to-the-point"',
    'const tone = pending ? "bg-popover" : "text-text-muted"',
    'const view = <div className={cn(tone, "sm:hover:!text-primaryStrong ring-offset-missing/50", { "border-surface": active })} />'
  ].join("\n")
  expect([...collectCandidates(source).keys()].sort()).toEqual([
    "bg-popover", "border-surface", "ring-offset-missing/50", "text-primaryStrong", "text-text-muted"
  ])
})
