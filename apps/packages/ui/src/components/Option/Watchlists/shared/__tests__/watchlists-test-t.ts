import watchlistsEn from "@/assets/locale/en/watchlists.json"

type Values = Record<string, unknown>

const lookup = (path: string): unknown =>
  path.split(".").reduce<unknown>((node, part) => (node as Values | undefined)?.[part], watchlistsEn)

const interpolate = (template: string, values?: Values): string =>
  values
    ? template.replace(/\{\{\s*(\w+)\s*\}\}/g, (_match, token) => (values[token] == null ? "" : String(values[token])))
    : template

/**
 * `t` for Watchlists tests: a counted key takes its English `_one`/`_other` form from the locale
 * (the inline default is only the plural); anything else renders its inline default.
 */
export const watchlistsT = (key: string, fallback?: unknown, options?: Values): string => {
  const values = options ?? (fallback && typeof fallback === "object" ? (fallback as Values) : undefined)
  if (typeof values?.count === "number") {
    const form = lookup(`${key.replace(/^watchlists:/, "")}_${values.count === 1 ? "one" : "other"}`)
    if (typeof form === "string") return interpolate(form, values)
  }
  const template = typeof fallback === "string" ? fallback : values?.defaultValue
  return typeof template === "string" ? interpolate(template, values) : key
}
