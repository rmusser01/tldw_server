import { mixRgb, readableForegroundOnAll, readableShade } from "./contrast"
import type { RGBTriple, ThemeColorTokens } from "./types"

/**
 * Opacities of the tints a chip puts behind its own colour: `bg-success/10`,
 * `/15` and `/20` (W5-7). The strongest, /20, is the one that decides the shade.
 */
export const TEXT_TINT_ALPHAS = [0.1, 0.15, 0.2] as const

/**
 * The contrast each text shade must reach: WCAG AA's 4.5:1 plus a margin, since
 * the browser composites the tint in 8-bit channels and rounds differently from
 * mixRgb (decision 41).
 */
export const TEXT_ON_TINT_MINIMUM = 4.6

/**
 * The CSS variable each `text-<kind>` Tailwind utility paints with. Fills,
 * borders and rings (`bg-success`, `border-primary`) keep the base colour.
 */
export const TEXT_ON_TINT_VARS = {
  primary: "--color-primary-text",
  success: "--color-success-text",
  warn: "--color-warn-text",
  danger: "--color-danger-text",
} as const

export type TextOnTintKind = keyof typeof TEXT_ON_TINT_VARS

/**
 * The text shade of `kind`: its colour moved towards the theme's text colour
 * until it reaches TEXT_ON_TINT_MINIMUM on the page, card and panel surfaces
 * and on its own /10, /15 and /20 tints over each of them (#3124, W5-7). A
 * colour that already does is kept. When even the text colour falls short
 * (Rosé Pine Dawn's primary is its text colour), the shade goes on towards
 * black or white.
 */
export const textOnTintShade = (
  tokens: ThemeColorTokens,
  kind: TextOnTintKind
): RGBTriple => {
  const color = tokens[kind]
  const surfaces = [tokens.bg, tokens.surface, tokens.surface2]
  const tints = surfaces.flatMap((surface) =>
    TEXT_TINT_ALPHAS.map((alpha) => mixRgb(surface, color, alpha))
  )
  const backgrounds = [...surfaces, ...tints]
  const shade = readableShade(color, tokens.text, backgrounds, TEXT_ON_TINT_MINIMUM)
  return readableShade(
    shade,
    readableForegroundOnAll(backgrounds),
    backgrounds,
    TEXT_ON_TINT_MINIMUM
  )
}

/** Every text-on-tint variable and its value for one palette mode. */
export const textOnTintTokens = (
  tokens: ThemeColorTokens
): Array<[cssVar: string, value: RGBTriple]> =>
  (Object.keys(TEXT_ON_TINT_VARS) as TextOnTintKind[]).map((kind) => [
    TEXT_ON_TINT_VARS[kind],
    textOnTintShade(tokens, kind),
  ])
