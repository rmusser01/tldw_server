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
import ts from "typescript"
import { beforeAll, describe, expect, it } from "vitest"

import { analyzeDriftSource, controlHeightPx } from "../../../scripts/design-system-drift-rules.mjs"
import { buildTokenAuthority, TOKEN_SOURCE_PATHS } from "../../../scripts/design-system-drift-tokens.mjs"
import { toolbar } from "../../styles/tokens/toolbar"
import { fontSize } from "../../styles/tokens/typography"

const require = createRequire(import.meta.url)
const testDir = path.dirname(fileURLToPath(import.meta.url))
const srcRoot = path.resolve(testDir, "../..")
const appsRoot = path.resolve(srcRoot, "../../..")

const sharedRoots = [
  "components/Chat", "components/Timeline", "components/Notes", "components/Sidepanel/Chat",
  "components/Option/Playground", "components/Option/ChatWorkspace",
  "components/Option/ResearchWorkspace/ChatPane",
  "components/Option/ResearchWorkspace/SharedResearchWorkspace",
  "components/Common/Playground", "components/Common/ChatSidebar",
  "components/Common/NotesDock", "components/Common/PromptAssist", "components/Common/RecipeCard",
  "components/Common/PersonaBuddy", "components/Layouts", "components/Sidepanel/Notes",
  "components/Common/QuickChatHelper", "components/Folders", "components/a11y"
]

const filesUnder = (root: string) =>
  readdirSync(path.join(appsRoot, root), { recursive: true, encoding: "utf8" })
    .filter(file => /\.(?:tsx?|html)$/.test(file) && !/(?:__tests__|\.(?:test|spec|stories)\.)/.test(file))
    .map(file => root + "/" + file)

const commonPrefixes = [
  "IconButton", "Chat", "CharacterSelect", "AssistantSelect", "ModelSelect", "McpToolSelector", "Markdown",
  "CodeBlock", "TableBlock", "PromptSelect", "PromptSearch", "PageHelpModal", "HighlightedCode",
  "ManagedMarkdownImage", "MyChatIdentityMenu", "CodeCopyButton", "Workspace"
]

const knowledgeFiles = filesUnder("packages/ui/src/components/Knowledge")

// Include shared controls used by these surfaces, even behind a lazy host.
// Stay within Common's top level so unrelated feature directories keep their own scope.
const commonRoot = "packages/ui/src/components/Common"
const commonNames = readdirSync(path.join(appsRoot, commonRoot)).filter(name => name.endsWith(".tsx"))
const commonComponents = new Set(commonNames.map(name => commonRoot + "/" + name))

function withCommonComponents(entries: string[]) {
  const files = new Set(entries)
  for (const file of files) {
    const source = readFileSync(path.join(appsRoot, file), "utf8")
    for (const { fileName } of ts.preProcessFile(source, true, true).importedFiles) {
      const target = fileName.startsWith(".")
        ? path.posix.join(path.posix.dirname(file), fileName)
        : fileName.replace(/^@\//, "packages/ui/src/")
      const component = target.endsWith(".tsx") ? target : target + ".tsx"
      if (commonComponents.has(component)) files.add(component)
    }
  }
  return [...files]
}

const sharedFiles = withCommonComponents([
  ...knowledgeFiles,
  ...sharedRoots.flatMap(root => filesUnder("packages/ui/src/" + root)),
  ...commonNames.filter(file => commonPrefixes.some(prefix => file.startsWith(prefix)))
    .map(file => commonRoot + "/" + file),
  ...filesUnder("packages/ui/src/components/Common/Settings/tabs"),
  ...[
    "CurrentChatModelSettings", "ActorEditor", "ActorTokens", "DictionaryDebugPanel",
    "LorebookDebugPanel", "PromptAssemblyPreview", "LlamaCppAdvancedControls", "LlamaGrammarLibraryModal"
  ].map(name => "packages/ui/src/components/Common/Settings/" + name + ".tsx"),
  "packages/ui/src/components/Option/Sidebar.tsx",
  "packages/ui/src/components/ui/feedback/EmptyState.tsx",
  "packages/ui/src/components/Option/ResearchWorkspace/SourcesPane/WorkspaceSourcePreview.tsx",
  "packages/ui/src/entries/shared/AppShell.tsx",
  ...["option-notes", "option-chat", "option-chat-workspace", "option-quick-chat-popout", "sidepanel-chat"]
    .map(route => "packages/ui/src/routes/" + route + ".tsx")
])

const clientFiles = {
  "tldw-frontend": [
    ...filesUnder("tldw-frontend/pages/chat"),
    ...filesUnder("tldw-frontend/components/chat"),
    "tldw-frontend/pages/notes.tsx",
    "tldw-frontend/pages/chat-workspace.tsx",
    "tldw-frontend/pages/quick-chat-popout.tsx",
    "tldw-frontend/components/ChatPageContent.tsx",
    "tldw-frontend/components/layout/WebLayout.tsx",
    "tldw-frontend/components/ui/ChatComposer.tsx",
    "tldw-frontend/components/ui/ChatMessageList.tsx"
  ],
  extension: [
    ...["options", "sidepanel"].flatMap(entry => [
      ...filesUnder("extension/entrypoints/" + entry),
      ...filesUnder("packages/ui/src/entries/" + entry),
      "packages/ui/src/entries/shared/" + entry + "-app.tsx"
    ])
  ]
}

const authority = buildTokenAuthority({
  sources: TOKEN_SOURCE_PATHS.map(file => ({
    path: file, source: readFileSync(path.resolve(appsRoot, "..", file), "utf8")
  }))
})

// Tailwind resolves overloaded prefixes like text-sm and border-solid too.
// Check complete named utilities, leaving arbitrary values to the advisory report.
const COLOR_UTILITY =
  /^(?:bg|text|border|ring|outline|fill|stroke|divide|placeholder|from|via|to|accent|caret|decoration|shadow)-[a-zA-Z][\w-]*(?:\/(?:[\d.]+|\[[\d.]+%?\]))?$/

// Tailwind also ships 18px and 24px+ steps outside the workspace heading scale.
const OFF_SCALE_HEADING = /^text-(?:lg|[2-9]xl)(?:\/|$)/

// Joined controls can flatten an edge. Status chips use the explicit pill token.
const CONTROL_RADIUS = /^rounded-(?:lg|pill|(?:t|b|l|r|s|e|tl|tr|bl|br|ss|se|es|ee)-(?:lg|none))$/

const collectCandidates = (source: string, file = "packages/ui/src/fixture.tsx") => {
  const candidates = new Map<string, Set<number>>()
  const controlAndTypeViolations = new Set<string>()
  const { diagnostics, findings } = analyzeDriftSource({
    path: "apps/" + file, source, authority,
    onUtility(base, line, control, parts, prefix) {
      // A conditional uppercase utility only covers a label with the same variants.
      const mixedCaseLabel = /^text-label(?:\/|$)/.test(base) && !parts.some(({ value }) =>
        value === "uppercase" || value === "!uppercase" ||
        value === prefix + "uppercase" || value === prefix + "!uppercase"
      )
      const invalidCorner = control && /^rounded(?:-|$)/.test(base) && !CONTROL_RADIUS.test(base)
      if (OFF_SCALE_HEADING.test(base) || mixedCaseLabel || invalidCorner) {
        controlAndTypeViolations.add(file + ":" + line + " " + base)
      }
      if (!COLOR_UTILITY.test(base)) return
      const lines = candidates.get(base) ?? new Set<number>()
      lines.add(line)
      candidates.set(base, lines)
    }
  })
  const failure = diagnostics.find(item => item.code === "parse-error")
  if (failure) throw new Error(file + ": " + failure.message)
  const scaleViolations = findings
    .filter(item => {
      if (item.rule === "arbitrary-font-size" || item.rule === "control-radius") return true
      // Larger targets include avatar previews and artwork. Keep those in the advisory report.
      if (item.rule !== "control-height") return false
      const height = controlHeightPx(item.value)
      return height !== undefined && height < 44
    })
    .map(item => file + ":" + item.line + " " + item.value)
  return { candidates, scaleViolations: [...scaleViolations, ...controlAndTypeViolations] }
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

const scan = (files: string[]) => {
  const scaleViolations: string[] = []
  const locations = new Map<string, string[]>()
  for (const file of [...files].sort()) {
    const source = readFileSync(path.join(appsRoot, file), "utf8")
    const result = collectCandidates(source, file)
    scaleViolations.push(...result.scaleViolations)
    for (const [name, lines] of result.candidates) {
      const matches = locations.get(name) ?? []
      for (const line of lines) matches.push(file + ":" + line + " " + name)
      locations.set(name, matches)
    }
  }
  return { locations, scaleViolations }
}

// Components read token classes by name, so the scan only sees them as rendered here.
const scanTokens = (tokens: Record<string, string>) => collectCandidates(
  "const view = <>" + Object.values(tokens).map(classes => `<button className="${classes}" />`).join("\n") + "</>"
)

describe("Chat and Notes typography and colour classes", () => {
  let shared: ReturnType<typeof scan>
  beforeAll(() => {
    expect(knowledgeFiles.length).toBeGreaterThan(0)
    shared = scan(sharedFiles)
    for (const [name, tokens] of Object.entries({ toolbar, typography: fontSize })) {
      const file = "packages/ui/src/styles/tokens/" + name + ".ts"
      for (const candidate of scanTokens(tokens).candidates.keys()) {
        shared.locations.set(candidate, [...(shared.locations.get(candidate) ?? []), file + " " + candidate])
      }
    }
  }, 60_000)

  it("applies the same scale to the shared toolbar tokens", () => {
    expect(scanTokens(toolbar).scaleViolations).toEqual([])
    expect(scanTokens({ field: "h-9 rounded-md text-lg" }).scaleViolations).toHaveLength(3)
    expect(shared.locations.get("text-control")).toContain("packages/ui/src/styles/tokens/toolbar.ts text-control")
  })

  it("uses shared type and control sizes in Chat and Notes", () => {
    expect(shared.scaleViolations).toEqual([])
  })

  it.each(["tldw-frontend", "extension"] as const)(
    "checks type and control sizes and defined colour utilities for %s",
    async (client) => {
      const local = scan(clientFiles[client])
      expect(local.scaleViolations).toEqual([])
      expect(local.locations.size).toBeGreaterThan(0)
      const candidates = [...new Set([...shared.locations.keys(), ...local.locations.keys()])]
      expect(candidates.length).toBeGreaterThan(10)
      const selectors = await generatedSelectors(client, [
        ...candidates, "rounded-lg", "rounded-pill", "bg-missing-cc12", "bg-primary/10", "bg-missing-cc12/[0.06]", "bg-primary/[0.06]"
      ])
      expect(selectors.has("rounded-lg")).toBe(true)
      expect(selectors.has("rounded-pill")).toBe(true)
      expect(selectors.has("bg-missing-cc12")).toBe(false)
      expect(selectors.has("bg-primary/10")).toBe(true)
      expect(selectors.has("bg-missing-cc12/[0.06]")).toBe(false)
      expect(selectors.has("bg-primary/[0.06]")).toBe(true)
      const missing = candidates.filter(name => !selectors.has(name))
      expect(missing.flatMap(name => [...(shared.locations.get(name) ?? []), ...(local.locations.get(name) ?? [])])).toEqual([])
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
  expect([...collectCandidates(source).candidates.keys()].sort()).toEqual([
    "bg-popover", "border-surface", "ring-offset-missing/50", "text-primaryStrong", "text-text-muted"
  ])
})

it("checks selectable class fields at their definitions in the consuming control context", () => {
  const source = [
    'const sizes = {',
    '  sm: { title: "text-caption", label: "text-fake" },',
    '  lg: { title: "text-lg text-missing", label: "bg-fake" }',
    '} as const',
    'const style = sizes[size]',
    'const heights = { sm: "h-7", md: "h-9" }',
    'const view = <><h2 className={cn(style.title)} /><button className={heights[size]} /></>'
  ].join("\n")
  const { candidates, scaleViolations } = collectCandidates(source)
  expect(scaleViolations.sort()).toEqual(["packages/ui/src/fixture.tsx:3 text-lg", "packages/ui/src/fixture.tsx:6 h-9"])
  expect([...candidates.keys()].sort()).toEqual(["text-caption", "text-lg", "text-missing"])
})

it("respects constant keys, shadowing, mutation and overrides in selectable styles", () => {
  const source = [
    'const sizes = { sm: "text-sm", lg: "text-lg" }',
    'const key = "sm"',
    'const changed = { sm: "text-lg" }',
    'changed.sm = incoming',
    'const other = { ...sizes, lg: "text-xl" }',
    'const shadow = sizes => <div className={sizes[size]} />',
    'const view = <div className={cn(sizes[key], changed[size], other[size])} />'
  ].join("\n")
  expect([...collectCandidates(source).candidates.keys()].sort()).toEqual(["text-sm", "text-xl"])
})

it("checks nested styling props and named colors with bracketed opacity", () => {
  const source = [
    'const props = { panelClassName: "hover:bg-missing-panel/[0.06]", label: "bg-title" }',
    'const view = <Panel {...props} iconClassName="text-missing-icon" className="bg-primary/[0.06] text-[13px]" />',
    'const other = <Panel {...props} panelClassName="bg-surface" />'
  ].join("\n")
  const { candidates, scaleViolations } = collectCandidates(source)
  expect(scaleViolations).toEqual(["packages/ui/src/fixture.tsx:2 text-[13px]"])
  expect([...candidates.entries()]).toEqual([
    ["bg-missing-panel/[0.06]", new Set([1])],
    ["text-missing-icon", new Set([2])],
    ["bg-primary/[0.06]", new Set([2])],
    ["bg-surface", new Set([3])]
  ])
})

it("reads extension HTML classes without scanning script strings", () => {
  const html = '<!doctype html>\n<body class="bg-bg dark:text-missing"><script>const label = "text-ignore"</script></body>'
  expect([...collectCandidates(html, "extension/entrypoints/sidepanel/index.html").candidates]).toEqual([
    ["bg-bg", new Set([2])], ["text-missing", new Set([2])]
  ])
})

it("checks Ant Design slot values and skips slot names and overridden classes", () => {
  const source = [
    'const slots = { root: "bg-old", body: "text-body" }',
    'const view = <Drawer classNames={{ ...slots, root: "bg-missing", "border-slot": active ? "text-danger" : "text-text" }} />'
  ].join("\n")
  expect([...collectCandidates(source).candidates.keys()].sort()).toEqual([
    "bg-missing", "text-body", "text-danger", "text-text"
  ])
})

it("flags compact native control drift while preserving larger touch and artwork targets", () => {
  const source = [
    '<button className="size-6" />',
    '<input className="sm:!min-h-9" />',
    '<select className="h-7 md:h-8 lg:h-10" />',
    '<button className="size-11 md:h-16"><svg className="size-4" /></button>'
  ].join("\n")
  expect(collectCandidates("<>" + source + "</>").scaleViolations).toEqual([
    "packages/ui/src/fixture.tsx:1 size-6",
    "packages/ui/src/fixture.tsx:2 sm:!min-h-9"
  ])
})

it("checks native control corners without changing status pills or joined edges", () => {
  const source = [
    'const action = "rounded-md"',
    'const view = <>',
    '<button className={action}><span className="rounded-full">Ready</span></button>',
    '<input type="search" className="sm:!rounded" />',
    '<select className="rounded-[5px]" />',
    '<button className="rounded-lg rounded-r-none [&>svg]:rounded-full" />',
    '<button className="rounded-full" />',
    '<button className="rounded-pill">Saved</button>',
    '<button className="rounded-none" />',
    '<input type="radio" className="rounded-full" />',
    '</>'
  ].join("\n")
  expect(collectCandidates(source).scaleViolations).toEqual([
    "packages/ui/src/fixture.tsx:1 rounded-md",
    "packages/ui/src/fixture.tsx:4 rounded",
    "packages/ui/src/fixture.tsx:5 rounded-[5px]",
    "packages/ui/src/fixture.tsx:7 rounded-full",
    "packages/ui/src/fixture.tsx:9 rounded-none"
  ])
})

it("checks arbitrary rem type utilities while preserving relative and token-based sizes", () => {
  const source = [
    '<pre className="text-[0.9rem] md:!text-[length:.875rem]/5" />',
    '<span className="sm:[font-size:1.125rem] text-[0.9em] text-body text-[length:var(--size)]" />'
  ].join("\n")
  expect(collectCandidates("<>" + source + "</>").scaleViolations).toEqual([
    "packages/ui/src/fixture.tsx:1 text-[0.9rem]",
    "packages/ui/src/fixture.tsx:1 md:!text-[length:.875rem]/5",
    "packages/ui/src/fixture.tsx:2 sm:[font-size:1.125rem]"
  ])
})

it("checks inline rem sizes without flagging relative, themed or overridden styles", () => {
  const source = [
    'const label = { fontSize: ".6875rem" }',
    'const unused = { fontSize: "2rem" }',
    'const view = <>',
    '<span style={label} />',
    '<span style={{ fontSize: small ? " 0.9rem " : "1em" }} />',
    '<span style={{ ...unused, fontSize: "var(--font-size-body, 1rem)" }} />',
    '</>'
  ].join("\n")
  expect(collectCandidates(source).scaleViolations).toEqual([
    "packages/ui/src/fixture.tsx:1 .6875rem",
    "packages/ui/src/fixture.tsx:5 0.9rem"
  ])
})

it("checks fixed React heights on controls after resolving spreads and overrides", () => {
  const source = [
    'import { Button as Action } from "antd"',
    'const compact = { minHeight: 26 }',
    'const field = { type: "search", style: compact }',
    'const view = <>',
    '<span style={compact} />',
    '<input {...field} />',
    '<Action style={{ height: dense ? " 2.25rem " : 40 }} />',
    '<button style={{ ...compact, minHeight: 32, height: "30px" }} />',
    '<select style={{ height: 28, minHeight: "2.5rem" }} />',
    '<button style={{ height: 44, minHeight: 48, maxHeight: 24 }} />',
    '<button style={{ height: "var(--size)", minHeight: "80%" }} />',
    '<input type="checkbox" style={{ height: 16 }} />',
    '<div style={{ height: 22 }}><svg style={{ height: 14 }} /></div>',
    '</>'
  ].join("\n")
  expect(collectCandidates(source).scaleViolations).toEqual([
    "packages/ui/src/fixture.tsx:2 26px",
    "packages/ui/src/fixture.tsx:7 2.25rem",
    "packages/ui/src/fixture.tsx:8 30px"
  ])
})

it("checks shorthand style properties without confusing CSS values and utility classes", () => {
  const source = [
    'const height = 30',
    'const minHeight = "1.5rem"',
    'const view = <>',
    '<button style={{ height, minHeight: 32 }} />',
    '<select style={{ minHeight }} />',
    '<button className="24px" style={{ height: "h-9" }} />',
    '</>'
  ].join("\n")
  expect(collectCandidates(source).scaleViolations).toEqual([
    "packages/ui/src/fixture.tsx:1 30px",
    "packages/ui/src/fixture.tsx:2 1.5rem"
  ])
})

it("checks conditional control styles without applying the scale to nested icons", () => {
  const source = [
    'const view = <>',
    '<button className="[@media(pointer:coarse)]:min-h-9 [@media(pointer:coarse)]:[&_svg]:size-4" />',
    '<input className="md:[@supports(display:grid)]:!h-[30px] [@media(hover:hover)]:rounded-md" />',
    '<textarea className="[@container(min-width:24rem)]:[border-radius:6px] min-h-9" />',
    '<button className="[@media(pointer:coarse)]:min-h-11 [@media(hover:hover)]:rounded-lg" />',
    '<button className="[@media(hover:hover){&>svg}]:size-4 [@media(hover:hover)]:before:rounded-full" />',
    '</>'
  ].join("\n")
  const file = "packages/ui/src/fixture.tsx"
  expect(collectCandidates(source, file).scaleViolations.sort()).toEqual([
    file + ":2 [@media(pointer:coarse)]:min-h-9",
    file + ":3 md:[@supports(display:grid)]:!h-[30px]",
    file + ":3 rounded-md",
    file + ":4 [@container(min-width:24rem)]:[border-radius:6px]"
  ])
})

it("checks explicit compact heights against the same scale as spacing utilities", () => {
  const source = [
    'const action = "min-h-[26px]"',
    'const view = <>',
    '<button className={action} />',
    '<select className="sm:!h-[2.25rem] lg:min-h-[40px]" />',
    '<input className="focus:[min-height:30px] [height:2rem]" />',
    '<button className="size-[36px] md:size-[44px] xl:size-[80px]" />',
    '<button className="h-[28px] min-h-[1.75rem] h-[2.5rem] [&>svg]:size-[16px]" />',
    '<button className="h-[var(--height)] min-h-[50%] max-h-[24px] h-[0px]" />',
    '<span className="min-h-[24px]"><svg className="size-[14px]" /></span>',
    '<input type="checkbox" className="size-[16px]" />',
    '</>'
  ].join("\n")
  expect(collectCandidates(source).scaleViolations).toEqual([
    "packages/ui/src/fixture.tsx:1 min-h-[26px]",
    "packages/ui/src/fixture.tsx:4 sm:!h-[2.25rem]",
    "packages/ui/src/fixture.tsx:5 focus:[min-height:30px]",
    "packages/ui/src/fixture.tsx:6 size-[36px]"
  ])
})

it("rejects named heading sizes outside the Chat and Notes scale with variants and line heights", () => {
  const source = [
    'const title = "md:!text-lg/7"',
    'const view = <>',
    '<h1 className={title} />',
    '<h2 className="text-2xl sm:text-3xl/[2rem] xl:text-9xl" />',
    '<p className="text-xs text-control text-sm text-base/6 text-xl text-caption text-body text-message" />',
    '<span className="text-lg-muted text-text/50 bg-lg rounded-lg" />',
    '</>'
  ].join("\n")
  expect(collectCandidates(source).scaleViolations).toEqual([
    "packages/ui/src/fixture.tsx:1 text-lg/7",
    "packages/ui/src/fixture.tsx:4 text-2xl",
    "packages/ui/src/fixture.tsx:4 text-3xl/[2rem]",
    "packages/ui/src/fixture.tsx:4 text-9xl"
  ])
})

it("reserves 11px labels for uppercase text in the same class list", () => {
  const source = [
    'const heading = "text-label font-semibold uppercase"',
    'const view = <>',
    '<h3 className={heading} />',
    '<p className="text-label" title="uppercase" />',
    '<p className="uppercase" /><p className="sm:!text-label/4" />',
    '<h3 className="sm:text-label sm:uppercase" />',
    '<h3 className="!uppercase md:text-label" />',
    '<p className="text-label hover:uppercase" />',
    '<p className="text-caption" />',
    '</>'
  ].join("\n")
  expect(collectCandidates(source).scaleViolations).toEqual([
    "packages/ui/src/fixture.tsx:4 text-label",
    "packages/ui/src/fixture.tsx:5 text-label/4",
    "packages/ui/src/fixture.tsx:8 text-label"
  ])
})

it("checks navigation and disclosure controls without treating unrelated links as router controls", () => {
  const source = [
    'import { Link as Route } from "react-router-dom"',
    'import * as Router from "react-router-dom"',
    'import NextLink from "next/link"',
    'import { Link } from "./custom"',
    'const view = <>',
    '<a href="/notes" className="rounded-sm" />',
    '<summary className="h-9" />',
    '<Route to="/chat" className="rounded" />',
    '<Router.NavLink to="/chat" className="min-h-9" />',
    '<NextLink href="/notes" className="rounded-md" />',
    '<Link className="rounded-md" />',
    '<summary className="min-h-10 rounded-lg" />',
    '<a href="/chat" className="underline"><svg className="size-4" /></a>',
    '</>',
    'const custom = (Route, Router) => <><Route className="h-9" /><Router.Link className="rounded" /></>'
  ].join("\n")
  const file = "packages/ui/src/fixture.tsx"
  expect(collectCandidates(source, file).scaleViolations.sort()).toEqual([
    file + ":6 rounded-sm", file + ":7 h-9", file + ":8 rounded",
    file + ":9 min-h-9", file + ":10 rounded-md"
  ].sort())
})

it("checks imported Ant and shared icon controls without matching similarly named components", () => {
  const source = [
    'import { Button as Action, Input, Select, type InputNumber } from "antd"',
    'import * as Ant from "antd"',
    'import Icon from "@/components/Common/IconButton"',
    'import { IconButton as Tool } from "../IconButton"',
    'import { Button } from "./custom"',
    'const field = { className: "min-h-9" }',
    'const view = <>',
    '<Action type="primary" className="rounded-md" />',
    '<Input {...field} />',
    '<Select className="sm:!h-[26px]" />',
    '<Ant.Button className="rounded-full" />',
    '<Icon className="size-6" />',
    '<Tool className="rounded-sm" />',
    '<Input.TextArea className="min-h-9" />',
    '<Button className="h-9" />',
    '<InputNumber className="h-6" />',
    '<Action className="h-8 rounded-lg [&>svg]:size-4" icon={<span className="size-3" />} />',
    '</>',
    'const custom = (Action, Ant) => <><Action className="h-9" /><Ant.Button className="size-4" /></>',
    'function renderCustom() { function Select() {} return <Select className="size-6" /> }',
    'function render() { const Input = Other; return <Input className="rounded-full" /> }'
  ].join("\n")
  const file = "packages/ui/src/components/Common/Playground/Action.tsx"
  expect(collectCandidates(source, file).scaleViolations.sort()).toEqual([
    file + ":6 min-h-9",
    file + ":8 rounded-md",
    file + ":10 sm:!h-[26px]",
    file + ":11 rounded-full",
    file + ":12 size-6",
    file + ":13 rounded-sm"
  ].sort())
})

it("checks single-line compound Ant controls and segmented choices at their imported roots", () => {
  const source = [
    'import { Input as Field, Radio, Segmented as Choices } from "antd"',
    'import * as Ant from "antd"',
    'import { Input } from "./custom"',
    'const view = <>',
    '<Radio.Button className="!rounded-md" />',
    '<Field.Password className="h-9" />',
    '<Ant.Input.Search style={{ minHeight: 26 }} />',
    '<Choices<string> className="rounded-full" />',
    '<Ant.Radio.Button className="h-6" />',
    '<Ant.Segmented className="rounded-sm" />',
    '<Radio.Group className="rounded-md" />',
    '<Field.TextArea className="h-6" />',
    '<Input.Password className="rounded-md" />',
    '<Ant.Input.TextArea className="h-9" />',
    '<Radio className="size-4" />',
    '</>',
    'const custom = (Radio, Field, Ant) => <><Radio.Button className="h-9" /><Field.Search className="h-9" /><Ant.Radio.Button className="h-9" /></>'
  ].join("\n")
  const file = "packages/ui/src/fixture.tsx"
  expect(collectCandidates(source, file).scaleViolations.sort()).toEqual([
    file + ":5 rounded-md",
    file + ":6 h-9",
    file + ":7 26px",
    file + ":8 rounded-full",
    file + ":9 h-6",
    file + ":10 rounded-sm"
  ].sort())
})

it("follows shared controls from Chat and Notes through lazy and relative imports", () => {
  for (const name of ["CommandPaletteHost", "CommandPalette", "Button", "MermaidDiagramBlock", "ScrollToLatestButton", "SelectedModelSaveFeedback"]) {
    expect(sharedFiles).toContain("packages/ui/src/components/Common/" + name + ".tsx")
  }
})

it("checks the shared Button through default, named and relative imports", () => {
  const file = "packages/ui/src/components/Common/Playground/Action.tsx"
  const source = [
    'import Primary from "@/components/Common/Button"',
    'import { Button as Action } from "../Button"',
    'import { Button } from "./other/Button"',
    'const view = <>',
    '<Primary className="min-h-9" />',
    '<Action className="rounded-md" />',
    '<Button className="h-6" />',
    '</>'
  ].join("\n")
  expect(collectCandidates(source, file).scaleViolations).toEqual([
    file + ":5 min-h-9", file + ":6 rounded-md"
  ])
})

it("keeps fixed corner styles from overriding the theme on workspace controls", () => {
  const source = [
    'import { Button } from "antd"',
    'const borderRadius = 8',
    'const flat = { borderRadius: "0px" }',
    'const view = <>',
    '<Button style={{ borderRadius }} />',
    '<button style={flat} />',
    '<select style={{ borderStartEndRadius: compact ? ".375rem" : 0 }} />',
    '<input type="search" className="sm:![border-radius:0_4px_4px_0]" />',
    '<button style={{ ...flat, borderRadius: "var(--radius)" }} />',
    '<button style={{ borderRadius: "var(--radius) 0 0 var(--radius)", borderTopRightRadius: 0 }} />',
    '<button className="rounded-lg [border-left-color:red] [&>svg]:[border-radius:4px]" />',
    '<button style={{ borderRadius: "50%" }}><span style={flat} /></button>',
    '<input type="radio" style={flat} />',
    '</>'
  ].join("\n")
  const file = "packages/ui/src/fixture.tsx"
  expect(collectCandidates(source, file).scaleViolations).toEqual([
    file + ":2 8px", file + ":3 0px", file + ":7 .375rem", file + ":8 sm:![border-radius:0_4px_4px_0]"
  ])
})

it("checks multiline control corners while allowing flexible heights", () => {
  const source = [
    'import { Input as Field } from "antd"',
    'import * as Ant from "antd"',
    'const view = <>',
    '<textarea className="rounded-md min-h-[26px]" />',
    '<Field.TextArea style={{ borderRadius: 6, height: 36 }} />',
    '<Ant.Input.TextArea className="h-9 rounded-full" />',
    '<TextArea className="rounded-sm" />',
    '</>',
    'const custom = Field => <Field.TextArea className="rounded-md" />'
  ].join("\n")
  const file = "packages/ui/src/fixture.tsx"
  expect(collectCandidates(source, file).scaleViolations.sort()).toEqual([
    file + ":4 rounded-md", file + ":5 6px", file + ":6 rounded-full"
  ])
  const html = '<textarea class="rounded-sm h-6"></textarea>'
  expect(collectCandidates(html, "fixture.html").scaleViolations).toEqual(["fixture.html:1 rounded-sm"])
})
