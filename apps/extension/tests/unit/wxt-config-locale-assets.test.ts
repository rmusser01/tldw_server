import fs from "node:fs"
import path from "node:path"
import { fileURLToPath } from "node:url"

import { describe, expect, it } from "vitest"

import config from "../../wxt.config.ts"
import {
  isShippedLocaleAsset,
  removeUnshippedLocaleAssets
} from "../../scripts/locale-assets.mjs"

type PublicFile = { relativeDest: string }

const testDir = path.dirname(fileURLToPath(import.meta.url))
const extensionRoot = path.resolve(testDir, "../..")
const publicDir = path.resolve(extensionRoot, "../packages/ui/src/public")

const filesUnder = (dir: string, prefix = ""): string[] =>
  fs
    .readdirSync(dir, { withFileTypes: true })
    .flatMap((entry) => {
      const relative = `${prefix}${entry.name}`
      return entry.isDirectory()
        ? filesUnder(path.join(dir, entry.name), `${relative}/`)
        : [relative]
    })

describe("which _locales files the extension package ships", () => {
  it("ships the one file per language that Chrome reads", () => {
    expect(isShippedLocaleAsset("_locales/en/messages.json")).toBe(true)
    // WXT hands the hook native separators.
    expect(isShippedLocaleAsset("_locales\\en\\messages.json")).toBe(true)
  })

  it("does not ship anything else under _locales", () => {
    for (const relativeDest of [
      "_locales/en/option.json",
      "_locales/en/messages.json.bak",
      "_locales/en/nested/messages.json",
      "_locales/messages.json",
      "_locales/./messages.json",
      "_locales/../messages.json",
      "_locales/README.md"
    ]) {
      expect(isShippedLocaleAsset(relativeDest)).toBe(false)
    }
  })

  it("is not a statement about files outside _locales", () => {
    for (const relativeDest of [
      "manifest.json",
      "fonts/Arimo.ttf",
      "icon/128.png"
    ]) {
      expect(isShippedLocaleAsset(relativeDest)).toBe(false)
    }
  })
})

describe("wxt config build:publicAssets hook", () => {
  const hook = config.hooks?.["build:publicAssets"]

  it("is registered", () => {
    expect(hook).toBeTypeOf("function")
  })

  it("removes the files Chrome cannot read, in place, and leaves the rest in order", () => {
    const files: PublicFile[] = [
      { relativeDest: "icon/128.png" },
      { relativeDest: "_locales/de/messages.json" },
      { relativeDest: "_locales/de/option.json" },
      { relativeDest: "fonts/Arimo.ttf" },
      { relativeDest: "_locales/en/option.json" },
      { relativeDest: "_locales/en/messages.json" },
      { relativeDest: "pdf.worker.min.mjs" }
    ]

    removeUnshippedLocaleAssets(files)

    expect(files.map((file) => file.relativeDest)).toEqual([
      "icon/128.png",
      "_locales/de/messages.json",
      "fonts/Arimo.ttf",
      "_locales/en/messages.json",
      "pdf.worker.min.mjs"
    ])
  })

  it("leaves the list alone when no file is under _locales", () => {
    const files: PublicFile[] = [
      { relativeDest: "manifest.json" },
      { relativeDest: "fonts/Arimo.ttf" }
    ]

    removeUnshippedLocaleAssets(files)

    expect(files).toHaveLength(2)
  })

  it("keeps exactly one messages.json per language directory of the real public directory", () => {
    const localesDir = path.join(publicDir, "_locales")
    const languages = fs
      .readdirSync(localesDir, { withFileTypes: true })
      .filter((entry) => entry.isDirectory())
      .map((entry) => entry.name)
    const files = filesUnder(publicDir)
      .filter((relative) => relative.startsWith("_locales/"))
      .map((relativeDest) => ({ relativeDest }))

    removeUnshippedLocaleAssets(files)

    expect(files.map((file) => file.relativeDest).sort()).toEqual(
      languages.map((language) => `_locales/${language}/messages.json`).sort()
    )
  })

  it("runs the same rule when WXT calls it", () => {
    const files: PublicFile[] = [
      { relativeDest: "_locales/en/messages.json" },
      { relativeDest: "_locales/en/option.json" },
      { relativeDest: "manifest.json" }
    ]

    void hook?.({ config: { publicDir } } as never, files as never)

    expect(files.map((file) => file.relativeDest)).toEqual([
      "_locales/en/messages.json",
      "manifest.json"
    ])
  })
})
