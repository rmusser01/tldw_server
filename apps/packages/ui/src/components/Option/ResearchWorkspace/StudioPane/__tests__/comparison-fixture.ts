/** The four-source example from the design. Shared by the component and browser tests, so it imports nothing. */
export const uuid = (n: number) => `10000000-0000-4000-8000-${String(n).padStart(12, "0")}`

export const comparisonId = uuid(1)
export const question = "How did remote work affect output?"
export const titles: Record<string, string> = {
  a: "Report A",
  b: "Report B",
  c: "Report C",
  d: "Report D"
}
const dimensions = [
  "population",
  "setting",
  "period",
  "comparator",
  "measure",
  "unit",
  "denominator",
  "definition",
  "method"
]
const [A, B, C] = [uuid(11), uuid(12), uuid(13)]
export const positionIds = { a: A, b: B, c: C }
export const groupId = uuid(21)

const quote = (source_id: string, snippet: string, start = 40) => ({
  source_id,
  snippet,
  start,
  end: start + Array.from(snippet).length
})

const position = (id: string, source: string, population: string, assertion: string, direction: string, magnitude: string) => ({
  id,
  source_id: source,
  assertion,
  direction,
  magnitude,
  limitations: source === "b" ? "Only 40 trainees took part." : null,
  status: "verified",
  passages: [quote(source, assertion)],
  scope: Object.fromEntries(
    dimensions.map((name) => [
      name,
      name === "definition"
        ? { value: null, unknown_because: "not_stated", passages: [] }
        : {
            value: { population, period: "2025", method: "randomized trial" }[name] ?? "same " + name,
            unknown_because: null,
            passages: [quote(source, name === "population" ? population : "2025", 5)]
          }
    ])
  )
})

const relation = (pair: string[], label: string, explanation: string, tags: string[], unknown: string[], settled: string[] = []) => ({
  position_ids: pair,
  label,
  machine_label: label,
  explanation,
  tags,
  settled,
  unknown
})

export const current = {
  comparison_id: comparisonId,
  revision: 3,
  state: "current",
  question,
  scope: Object.fromEntries(dimensions.map((name) => [name, null])),
  source_ids: ["a", "b", "c", "d"],
  run_id: uuid(2),
  coverage: ["a", "b", "c", "d"].map((source_id) => ({ source_id, state: "usable" })),
  searches: [
    { source_id: "a", state: "found", omitted: 0 },
    { source_id: "b", state: "found", omitted: 0 },
    { source_id: "c", state: "found", omitted: 0 },
    { source_id: "d", state: "no_position", omitted: 0 }
  ],
  positions: [
    position(A, "a", "experienced staff", "Experienced staff completed 13% more tasks per hour remotely.", "increase", "13%"),
    position(B, "b", "trainees", "Trainees completed 8% fewer tasks per hour remotely.", "decrease", "8%"),
    position(C, "c", "experienced staff", "Experienced staff completed 4% fewer tasks per hour remotely.", "decrease", "4%")
  ],
  relations: [
    relation([A, B], "context_difference", "scope_differs", ["population"], ["definition"]),
    relation([A, C], "direct_conflict", "opposite_findings", [], ["definition"], ["setting"]),
    relation([B, C], "context_difference", "scope_differs", ["population"], ["definition"])
  ],
  skipped_pairs: 0,
  groups: [{ id: groupId, position_ids: [A, B, C], dismissed: false }],
  note: null as { text: string; actor: string } | null,
  undo_event_id: null as string | null
}

export const preflight = {
  coverage: ["a", "b", "c", "d"].map((source_id) => ({ source_id, state: "usable", truncated: false })),
  can_run: true,
  model_calls: { reading: 4, checking_at_most: 1200 },
  selection_fingerprint: "f".repeat(64)
}

/** The same comparison with the protected parts withheld, as the server answers after any source change. */
export const outline = (state: string) => {
  const { comparison_id, revision, scope, source_ids } = current
  return { comparison_id, revision, state, question, scope, source_ids }
}
