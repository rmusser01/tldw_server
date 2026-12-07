// Mailed sign-in and reset links carry `?token=`. Sentry events and
// breadcrumbs copy URLs (request.url, query_string, navigation `to`), so
// every string loses its token values before anything is sent.
// `token=abc` in a URL or query, and `"token":"abc"` in a JSON string, in any letter case. The word
// boundary keeps `access_token` and `accessToken` out.
const TOKEN_VALUE = /(\btoken"?\s*[=:]\s*"?)[^&#"\\\s]*/gi
const isTokenKey = (key: unknown): boolean => typeof key === "string" && key.toLowerCase() === "token"

const isPlainObject = (value: object): boolean => {
  const proto = Object.getPrototypeOf(value)
  return proto === Object.prototype || proto === null
}

/**
 * A copy of `value` in which every string, in plain objects and arrays at any
 * depth, has its `token=` values replaced by `token=[redacted]`, and every
 * value stored under the key `token` (a parsed query, as an object or as a
 * `["token", value]` pair) is `[redacted]`. Other keys, `access_token`
 * included, keep their values. Circular data is copied as circular; the input
 * is never changed.
 */
export function scrubTokens<T>(value: T): T {
  const copies = new WeakMap<object, unknown>()
  const scrub = (item: unknown): unknown => {
    if (typeof item === "string") return item.replace(TOKEN_VALUE, "$1[redacted]")
    if (typeof item !== "object" || item === null) return item
    if (!Array.isArray(item) && !isPlainObject(item)) return item
    const known = copies.get(item)
    if (known) return known
    const copy = (Array.isArray(item) ? [] : {}) as Record<string, unknown>
    copies.set(item, copy)
    // A query given as pairs: ["token", value].
    const pair = Array.isArray(item) && item.length === 2 && isTokenKey(item[0])
    for (const [key, child] of Object.entries(item)) {
      copy[key] = isTokenKey(key) || (pair && key === "1") ? "[redacted]" : scrub(child)
    }
    return copy
  }
  return scrub(value) as T
}
