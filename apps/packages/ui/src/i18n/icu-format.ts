import ICU, { type IcuConfig } from "i18next-icu"

declare module "i18next-icu" {
  // The generic name must match the upstream declaration for interface merging.
  // eslint-disable-next-line @typescript-eslint/no-unused-vars
  interface IcuInstance<TOptions = IcuConfig> {
    addLookupKeys(
      finalKeys: string[],
      key: string,
      code: string,
      ns: string,
      options?: Record<string, unknown>
    ): string[]
    parse(
      res: unknown,
      options: Record<string, unknown>,
      lng: string,
      ns: string,
      key: string,
      info?: { resolved?: { res?: unknown } }
    ): unknown
  }
}

const pluralKey = (key: string, lng: string, options?: Record<string, unknown>): string =>
  typeof options?.count === "number"
    ? `${key}_${new Intl.PluralRules(lng).select(options.count)}`
    : key

const I18NEXT_VARIABLE_PATTERN = /\{\{\s*([A-Za-z_][A-Za-z0-9_]*)\s*\}\}/g

// Convert existing i18next placeholders to ICU arguments before ICU memoizes
// the message template. Interpolating values first would cache the first value.
export default class ICUWithInterpolation extends ICU {
  // i18next-icu expects ICU plural syntax and looks up nothing but the base key,
  // so resources written with i18next `_one`/`_other` keys were never selected.
  // i18next tries the last key first.
  addLookupKeys(
    finalKeys: string[],
    key: string,
    code: string,
    _ns: string,
    options?: Record<string, unknown>
  ): string[] {
    const plural = pluralKey(key, code, options)
    if (plural !== key) finalKeys.push(plural)
    return finalKeys
  }

  parse(
    res: unknown,
    options: Record<string, unknown>,
    lng: string,
    ns: string,
    key: string,
    info?: { resolved?: { res?: unknown } }
  ) {
    // Upstream ICU also accepts syntax trees and handles invalid resources via
    // its configured parse-error handler. Only strings need our conversion.
    const icuMessage =
      typeof res === "string"
        ? res.replace(
            I18NEXT_VARIABLE_PATTERN,
            (placeholder, variable: string) =>
              Object.prototype.hasOwnProperty.call(options, variable)
                ? `{${variable}}`
                : placeholder
          )
        : res
    // ICU caches one template per key; each plural form needs its own entry.
    return super.parse(icuMessage, options, lng, ns, pluralKey(key, lng, options), info)
  }
}
