export function record(value: unknown): value is Record<string, unknown> {
  return Boolean(value && typeof value === "object" && !Array.isArray(value))
}

export function Roll({ result }: { result: Record<string, unknown> }) {
  const dice = record(result.roll) ? result.roll : result
  const oracle = record(result.oracle) ? result.oracle : null
  return (
    <div className="flex flex-wrap items-center gap-3 rounded-lg bg-primary/10 p-3">
      {oracle && typeof result.answer === "string" && (
        <p className="w-full break-words">
          {typeof oracle.prompt === "string"
            ? oracle.prompt
            : oracle.kind === "scene"
              ? "Scene check"
              : "Random table"}{" "}
          · <strong>{result.answer}</strong>
          {typeof result.odds === "number" ? " · " + result.odds + "% yes" : ""}
          {typeof oracle.chaos === "number" ? " · Chaos " + oracle.chaos : ""}
        </p>
      )}
      <strong className="text-2xl tabular-nums">
        {String(dice.total ?? "—")}
      </strong>
      <div className="min-w-0">
        <p className="font-medium">
          {String(result.check_label ?? dice.expression ?? "Roll")}
          {typeof result.success === "boolean" &&
            (result.success ? " · Success" : " · Failure")}
        </p>
        <p className="text-xs text-text-muted">
          {Array.isArray(dice.values) && dice.values.join(" · ")}
          {typeof dice.modifier === "number" &&
            dice.modifier !== 0 &&
            ` (${dice.modifier > 0 ? "+" : ""}${dice.modifier})`}
          {typeof result.target === "number" && ` vs ${result.target}`}
        </p>
      </div>
    </div>
  )
}
