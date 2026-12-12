import { readFileSync } from "node:fs"
import { createRequire } from "node:module"
import postcss from "postcss"
import tailwindcss from "tailwindcss"
import { afterEach, describe, expect, it } from "vitest"
import { applyThemeTokens, clearThemeTokens } from "../apply-theme"
import { contrastRatio, mixRgb } from "../contrast"
import { getBuiltinPresets, getDefaultTheme } from "../presets"
import { textOnTintTokens } from "../text-on-tint"

const require = createRequire(import.meta.url)

// #3124 follow-up: status chips put coloured text on a 10% tint of the same
// colour (`text-success bg-success/10`), and primary does the same. In the
// light theme those pairs were 4.24-4.41:1 (status) and 3.60:1 (primary),
// below WCAG AA's 4.5:1, and nothing scanned the light theme to catch it.
// W5-7: about 60 class strings use the stronger /15 and /20 tints, where the
// same text fell to 3.7-4.4:1 in most built-in themes.
const KINDS = ["primary", "success", "warn", "danger"] as const
/** Every tint strength (percent) a `bg-<kind>/N` chip puts behind `text-<kind>`. */
const TINTS = [10, 15, 20] as const
/**
 * WCAG AA plus a margin: the browser composites the tint in 8-bit channels and
 * rounds differently from mixRgb, and the old derivation sat at 4.50-4.55:1.
 */
const MINIMUM = 4.5 + 0.1
/** The page, card and panel surfaces tinted chips sit on. */
const SURFACES = ["--color-bg", "--color-surface", "--color-surface-2"] as const

type Tokens = Map<string, string>

/** The stylesheet's default palette: `:root` (light) and `.dark` over it. */
const stylesheetThemes = (): Record<"light" | "dark", Tokens> => {
  const css = postcss.parse(
    readFileSync(require.resolve("../../assets/tailwind-shared.css"), "utf8")
  )
  const read = (selector: string) => {
    const tokens: Tokens = new Map()
    css.walkRules(selector, (rule) => {
      rule.walkDecls((decl) => {
        if (decl.prop.startsWith("--")) tokens.set(decl.prop, decl.value.trim())
      })
    })
    return tokens
  }
  const light = read(":root")
  return { light, dark: new Map([...light, ...read(".dark")]) }
}

/** The variable each `text-<kind>` and `bg-<kind>/<tint>` utility paints with. */
const utilityVariables = async (client: string) => {
  const config = require(`../../../../../${client}/tailwind.config.js`)
  const classes = KINDS.flatMap((kind) => [
    `text-${kind}`,
    ...TINTS.map((tint) => `bg-${kind}/${tint}`)
  ])
  const result = await postcss([
    tailwindcss({ ...config, content: [{ raw: classes.join(" ") }] })
  ]).process("@tailwind utilities;", { from: undefined })
  const variables = new Map<string, string>()
  result.root.walkRules((rule) => {
    rule.walkDecls(/^(color|background-color)$/, (decl) => {
      const variable = decl.value.match(/var\((--[a-z0-9-]+)/)?.[1]
      if (variable) variables.set(rule.selector.replace(/\\/g, ""), variable)
    })
  })
  return Object.fromEntries(
    KINDS.map((kind) => [
      kind,
      {
        text: variables.get(`.text-${kind}`),
        fills: Object.fromEntries(
          TINTS.map((tint) => [tint, variables.get(`.bg-${kind}/${tint}`)])
        ) as Record<(typeof TINTS)[number], string | undefined>
      }
    ])
  )
}

const tintFailures = (
  label: string,
  textColor: (kind: (typeof KINDS)[number]) => string | undefined,
  fillColor: (kind: (typeof KINDS)[number], tint: (typeof TINTS)[number]) => string | undefined,
  surfaces: string[]
) =>
  KINDS.flatMap((kind) =>
    TINTS.flatMap((tint) => {
      const text = textColor(kind)
      const fill = fillColor(kind, tint)
      if (!text || !fill) {
        return [`${label} ${kind}/${tint}: no colour (text ${text}, fill ${fill})`]
      }
      return surfaces.flatMap((surface) => {
        const ratio = contrastRatio(text, mixRgb(surface, fill, tint / 100))
        return ratio >= MINIMUM
          ? []
          : [`${label} ${kind} on ${kind}/${tint} over ${surface}: ${ratio.toFixed(2)}`]
      })
    })
  )

afterEach(clearThemeTokens)

describe("text on its own /10, /15 and /20 tints", () => {
  it.each(["tldw-frontend", "extension"])(
    "reaches 4.5:1 with a margin in both default themes (%s)",
    async (client) => {
      const variables = await utilityVariables(client)
      const failures = Object.entries(stylesheetThemes()).flatMap(([mode, tokens]) =>
        tintFailures(
          mode,
          (kind) => tokens.get(variables[kind].text ?? ""),
          (kind, tint) => tokens.get(variables[kind].fills[tint] ?? ""),
          SURFACES.map((surface) => tokens.get(surface)!)
        )
      )
      expect(failures).toEqual([])
    },
    30_000
  )

  it("reaches 4.5:1 with a margin for every built-in theme applied at runtime", async () => {
    const variables = await utilityVariables("tldw-frontend")
    const failures: string[] = []
    for (const theme of getBuiltinPresets()) {
      for (const [mode, tokens] of Object.entries(theme.palette)) {
        applyThemeTokens(tokens, theme)
        const style = document.documentElement.style
        const value = (variable: string | undefined) =>
          variable ? style.getPropertyValue(variable).trim() || undefined : undefined
        failures.push(
          ...tintFailures(
            `${theme.id}/${mode}`,
            (kind) => value(variables[kind].text),
            (kind, tint) => value(variables[kind].fills[tint]),
            [tokens.bg, tokens.surface, tokens.surface2]
          )
        )
      }
    }
    expect(failures).toEqual([])
  }, 30_000)

  it("keeps the stylesheet's default shades equal to the derived ones", () => {
    const stylesheet = stylesheetThemes()
    const { palette } = getDefaultTheme()
    for (const mode of ["light", "dark"] as const) {
      const derived = textOnTintTokens(palette[mode])
      expect(
        Object.fromEntries(derived.map(([variable]) => [variable, stylesheet[mode].get(variable)])),
        mode
      ).toEqual(Object.fromEntries(derived))
    }
  })

  it("removes the runtime text colours with the rest of a theme", async () => {
    const variables = await utilityVariables("tldw-frontend")
    const [theme] = getBuiltinPresets()
    applyThemeTokens(theme.palette.light, theme)
    clearThemeTokens()
    for (const kind of KINDS) {
      expect(document.documentElement.style.getPropertyValue(variables[kind].text!)).toBe("")
    }
  }, 30_000)
})
