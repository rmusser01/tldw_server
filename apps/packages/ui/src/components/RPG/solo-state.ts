import { record } from "./Roll"

export type World = Record<string, unknown>
export function label(value: unknown) {
  return typeof value === "string" || typeof value === "number"
    ? String(value)
    : ""
}
export function entities(value: unknown) {
  return Object.entries(record(value) ? value : {}).flatMap(([id, item]) =>
    record(item)
      ? [{ id, item, name: label(item.name) || label(item.title) || id }]
      : []
  )
}
export function active(value: unknown) {
  return entities(value).filter(
    ({ item }) =>
      !/^(complete[d]?|closed|resolved|failed|abandoned|inactive|done)$/i.test(
        label(item.status).trim()
      )
  )
}
export function condition(actor: World) {
  const resources = record(actor.sheet)
    ? actor.sheet.resources
    : actor.resources
  return (
    entities(resources)
      .flatMap(({ id, item }) =>
        typeof item.current === "number"
          ? [
              id.replaceAll("_", " ") +
                " " +
                item.current +
                (typeof item.maximum === "number" ? "/" + item.maximum : "")
            ]
          : []
      )
      .join(" · ") || (typeof actor.hp === "number" ? "HP " + actor.hp : "")
  )
}
export function latest(value: unknown) {
  const entry = Array.isArray(value) ? value.at(-1) : undefined
  return record(entry) ? label(entry.text) || label(entry.summary) : ""
}
