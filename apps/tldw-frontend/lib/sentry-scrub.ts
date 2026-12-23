const REDACTED = "[redacted]"
const MAX_DEPTH = 32
const MAX_TEXT_LENGTH = 64 * 1024
// Sentry copies request URLs, headers and navigation breadcrumbs into events.
const CREDENTIAL_NAME = "(?:(?:access|refresh|id|mfa|session)[_-]?)?token|(?:(?:new|old|current)[_-]?)?password|(?:x[_-]?)?api[_-]?key|api[_-]?bearer|authorization|(?:set[_-]?)?cookie"
const CREDENTIAL_FIELD = new RegExp(`(?:^|\\W)(?:${CREDENTIAL_NAME})$`, "i")
// `name=value`, `name: value` and `"name":"value"` in text; an unclosed quote runs to the end.
const CREDENTIAL_VALUE = new RegExp(
  `(\\b(?:${CREDENTIAL_NAME})"?\\s*[=:]\\s*)(?:"(?:\\\\.|[^"\\\\])*"?|'(?:\\\\.|[^'\\\\])*'?|(?:bearer\\s+|basic\\s+)?[^&#"\\s]*)`,
  "gi"
)
// Share links and callbacks carry their credential as a path segment.
const SHARE_PATH = /(\/(?:api\/v1\/(?:sharing\/public|chats?\/shared\/conversations|audio-studio\/media-tickets|websub\/callback\/[^/?#\s]+)|knowledge\/shared)\/)[^/?#\s"']+/gi

// Forms encode spaces before transmission. Free-form diagnostics can also
// contain an explicit credential assignment or a quoted JSON field.
const FORM_BODY = /^[^?&#=\s]+=[^#\s]*$/
const LINK_PARAMETERS = /([?#])([^#\s"'<>\\]+)/g
const INLINE_ASSIGNMENT = /(\b([a-z]\w*)\s*=\s*)("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*'|[^&#"'<>\s\\]+)/gi
const INLINE_JSON_FIELD = /("([a-z]\w*)"\s*:\s*)"(?:\\.|[^"\\])*"/gi

const isCredentialField = (key: unknown): boolean =>
  typeof key === "string" && CREDENTIAL_FIELD.test(key.replaceAll("_", ""))

const scrubLiterals = (text: string): string =>
  text.replace(SHARE_PATH, `$1${REDACTED}`).replace(CREDENTIAL_VALUE, (match, prefix: string) =>
    prefix + (match[prefix.length] === '"' ? JSON.stringify(REDACTED) : REDACTED)
  )

const isPlainObject = (value: object): boolean => {
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

/** Copy Sentry data while redacting credential fields, including JSON and URL parameters. */
export function scrubTokens<T>(value: T): T {
  const copies = new WeakMap<object, unknown>()

  const scrubForm = (form: string, depth: number): string =>
    form.split("&").map(pair => {
      const equals = pair.indexOf("=")
      if (equals < 0) return pair
      const [entry] = new URLSearchParams(pair)
      if (!entry) return pair
      const [key, original] = entry
      const name = pair.slice(0, equals + 1)
      if (isCredentialField(key)) return name + REDACTED
      const sanitized = scrubText(original, depth + 1)
      return sanitized === original ? pair : name + encodeURIComponent(sanitized)
    }).join("&")

  const scrubText = (item: string, depth: number): string => {
    if (depth > MAX_DEPTH || item.length > MAX_TEXT_LENGTH) return REDACTED
    const text = item.trim()
    if (text.startsWith("{") || text.startsWith("[") || text.startsWith('"')) {
      let parsed: unknown
      try {
        parsed = JSON.parse(text)
      } catch {
        // This may be ordinary diagnostic text containing a link.
      }
      if (parsed !== undefined) {
        const sanitized = scrub(parsed, depth + 1)
        return parsed === sanitized ? item : JSON.stringify(sanitized)
      }
    }
    if (FORM_BODY.test(text)) return item.replace(text, () => scrubLiterals(scrubForm(text, depth)))
    if (/%3d/i.test(text)) {
      try {
        const decoded = decodeURIComponent(text)
        if (FORM_BODY.test(decoded)) {
          const sanitized = scrubLiterals(scrubForm(decoded, depth))
          if (sanitized !== decoded) return item.replace(text, () => encodeURIComponent(sanitized))
        }
      } catch {
        // Literal percent characters can occur in diagnostic text.
      }
    }
    return scrubLiterals(item)
      .replace(LINK_PARAMETERS, (_, delimiter: string, parameters: string) =>
        delimiter + scrubForm(parameters, depth))
      .replace(INLINE_ASSIGNMENT, (match, prefix: string, key: string) =>
        isCredentialField(key) ? prefix + REDACTED : match)
      .replace(INLINE_JSON_FIELD, (match, prefix: string, key: string) =>
        isCredentialField(key) ? prefix + JSON.stringify(REDACTED) : match)
  }

  const scrub = (item: unknown, depth: number): unknown => {
    if (typeof item === "string") return scrubText(item, depth)
    if (typeof item !== "object" || item === null) return item
    if (!Array.isArray(item) && !isPlainObject(item)) return item
    const known = copies.get(item)
    if (known) return known
    if (depth > MAX_DEPTH) return REDACTED
    const copy = Array.isArray(item) ? [] : {}
    copies.set(item, copy)
    // A tuple such as ["token", value] represents one query field.
    const pair = Array.isArray(item) && item.length === 2 && isCredentialField(item[0])
    for (const [key, child] of Object.entries(item)) {
      const sanitized = isCredentialField(key) || (pair && key === "1")
        ? REDACTED
        : scrub(child, depth + 1)
      Object.defineProperty(copy, key, {
        value: sanitized, enumerable: true, configurable: true, writable: true
      })
    }
    return copy
  }
  return scrub(value, 0) as T
}
