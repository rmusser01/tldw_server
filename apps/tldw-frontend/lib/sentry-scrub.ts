// Sentry copies request URLs, headers and navigation breadcrumbs into events.
const CREDENTIAL_NAME = /(?:access[_-]?|refresh[_-]?|id[_-]?)?token|(?:new[_-]?|old[_-]?)?password|(?:x[_-]?)?api[_-]?key|authorization|(?:set-)?cookie/i
const CREDENTIAL_KEY = new RegExp('^(?:' + CREDENTIAL_NAME.source + ')$', "i")
const CREDENTIAL_VALUE = new RegExp(
  '(\\b(?:' + CREDENTIAL_NAME.source + ')"?\\s*[=:]\\s*)(?:"(?:\\\\.|[^"\\\\])*"|(?:bearer\\s+|basic\\s+)?[^&#"\\s]*)',
  "gi"
)
const SHARE_PATH = /(\/(?:api\/v1\/(?:sharing\/public|chats?\/shared\/conversations|audio-studio\/media-tickets|websub\/callback\/[^/?#\s]+)|knowledge\/shared)\/)[^/?#\s"']+/gi

const isCredentialKey = (key: unknown): boolean =>
  typeof key === "string" && CREDENTIAL_KEY.test(key)

const scrubString = (text: string): string =>
  text.replace(SHARE_PATH, "$1[redacted]").replace(CREDENTIAL_VALUE, (match, prefix: string) =>
    prefix + (match[prefix.length] === '"' ? '"[redacted]"' : "[redacted]")
  )

const isPlainObject = (value: object): boolean => {
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

/** Scrub nested event fields and query pairs without mutating the original or losing cycles. */
export function scrubTokens<T>(value: T): T {
  const copies = new WeakMap<object, unknown>()
  const scrub = (item: unknown): unknown => {
    if (typeof item === "string") return scrubString(item)
    if (typeof item !== "object" || item === null) return item
    if (!Array.isArray(item) && !isPlainObject(item)) return item
    const known = copies.get(item)
    if (known) return known
    const copy = (Array.isArray(item) ? [] : {}) as Record<string, unknown>
    copies.set(item, copy)
    // A query given as pairs: ["token", value].
    const pair = Array.isArray(item) && item.length === 2 && isCredentialKey(item[0])
    for (const [key, child] of Object.entries(item)) {
      copy[key] = isCredentialKey(key) || (pair && key === "1") ? "[redacted]" : scrub(child)
    }
    return copy
  }
  return scrub(value) as T
}
