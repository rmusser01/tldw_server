import React from "react"
import { useTranslation } from "react-i18next"
import { Download, ShieldAlert, Trash2 } from "lucide-react"
import {
  exportSemanticTracesJson,
  getSemanticTraceMode,
  getSemanticTraces,
  purgeSemanticTraces,
  setSemanticTraceMode,
  subscribeSemanticTraces,
  type SemanticTraceMode
} from "@/services/tldw/semantic-trace-store"
import type { ChatSemanticTraceRow } from "@/db/dexie/types"

export const PlaygroundSemanticTraceControls: React.FC = () => {
  const { t } = useTranslation(["playground", "common"])
  const [mode, setMode] = React.useState<SemanticTraceMode>(() =>
    getSemanticTraceMode()
  )
  const [traces, setTraces] = React.useState<ChatSemanticTraceRow[]>(() =>
    getSemanticTraces()
  )
  const [confirmFullOpen, setConfirmFullOpen] = React.useState(false)
  const [expandedTraceId, setExpandedTraceId] = React.useState<string | null>(
    null
  )

  React.useEffect(() => {
    const sync = () => {
      setMode(getSemanticTraceMode())
      setTraces(getSemanticTraces())
    }
    sync()
    return subscribeSemanticTraces(sync)
  }, [])

  const handleSelectMode = (next: SemanticTraceMode) => {
    if (next === "full" && mode !== "full") {
      setConfirmFullOpen(true)
      return
    }
    setConfirmFullOpen(false)
    setSemanticTraceMode(next)
  }

  const handleConfirmFull = () => {
    setConfirmFullOpen(false)
    setSemanticTraceMode("full")
  }

  const handleExport = () => {
    const json = exportSemanticTracesJson()
    if (typeof document === "undefined" || typeof URL === "undefined") return
    const blob = new Blob([json], { type: "application/json" })
    const url = URL.createObjectURL(blob)
    const a = document.createElement("a")
    a.href = url
    a.download = `tldw-semantic-traces-${new Date().toISOString().replace(/[:.]/g, "-")}.json`
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
    URL.revokeObjectURL(url)
  }

  return (
    <section
      data-testid="inspector-semantic-traces"
      aria-label={t(
        "playground:inspector.semanticTracesTitle",
        "Semantic trace capture"
      )}
      className="space-y-2 rounded-lg border border-border bg-surface2/40 p-3 text-xs"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <span className="font-medium text-text">
          {t("playground:inspector.semanticTracesTitle", "Semantic traces")}
        </span>
        <div
          role="group"
          aria-label={t(
            "playground:inspector.tracePolicyAria",
            "Trace capture mode"
          )}
          className="inline-flex items-center rounded-md border border-border bg-surface p-0.5 text-[10px]"
        >
          {(["off", "safe", "full"] as const).map((option) => {
            const active = mode === option
            return (
              <button
                key={option}
                type="button"
                data-testid={`trace-mode-${option}`}
                aria-pressed={active}
                onClick={() => handleSelectMode(option)}
                className={`rounded px-2 py-0.5 font-medium capitalize transition-colors focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus ${
                  active
                    ? "bg-primary text-primary-foreground"
                    : "text-text-muted hover:text-text"
                }`}
              >
                {option}
              </button>
            )
          })}
        </div>
      </div>

      <p className="text-[11px] text-text-muted">
        {mode === "off"
          ? t(
              "playground:inspector.traceOffHint",
              "Trace capture is off. Switch to Safe for redacted diagnostics."
            )
          : mode === "safe"
            ? t(
                "playground:inspector.traceSafeHint",
                "Safe mode: credentials, message bodies, and PII are scrubbed before local storage."
              )
            : t(
                "playground:inspector.traceFullHint",
                "Full mode active on this device: bodies retained; credentials remain strictly scrubbed."
              )}
      </p>

      {confirmFullOpen ? (
        <div
          data-testid="trace-full-confirm-modal"
          role="alertdialog"
          aria-modal="false"
          aria-label={t(
            "playground:inspector.confirmFullTitle",
            "Enable Full semantic trace capture?"
          )}
          className="space-y-2 rounded-md border border-warn/40 bg-warn/10 p-2.5 text-xs text-text"
        >
          <div className="flex items-start gap-2">
            <ShieldAlert
              className="mt-0.5 h-4 w-4 shrink-0 text-warn"
              aria-hidden="true"
            />
            <p className="text-[11px] text-text">
              {t(
                "playground:inspector.confirmFullBody",
                "Full mode records prompt and tool payload bodies locally on this device. API keys and authorization credentials are still scrubbed automatically."
              )}
            </p>
          </div>
          <div className="flex justify-end gap-1.5">
            <button
              type="button"
              data-testid="trace-full-cancel"
              onClick={() => setConfirmFullOpen(false)}
              className="rounded border border-border bg-surface px-2.5 py-1 text-[11px] font-medium text-text hover:bg-surface2"
            >
              {t("common:cancel", "Cancel")}
            </button>
            <button
              type="button"
              data-testid="trace-full-confirm"
              onClick={handleConfirmFull}
              className="rounded bg-primary px-2.5 py-1 text-[11px] font-medium text-primary-foreground hover:bg-primaryStrong"
            >
              {t("playground:inspector.confirmFullAction", "Enable Full trace")}
            </button>
          </div>
        </div>
      ) : null}

      <div className="flex items-center justify-between gap-2 pt-0.5">
        <span className="text-[11px] text-text-muted tabular-nums">
          {traces.length} {t("playground:inspector.capturedCount", "captured")}
        </span>
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            data-testid="trace-export-button"
            disabled={traces.length === 0}
            onClick={handleExport}
            className="inline-flex min-h-7 items-center gap-1 rounded border border-border bg-surface px-2 text-[10px] font-medium text-text hover:bg-surface2 disabled:opacity-50"
          >
            <Download className="h-3 w-3" aria-hidden="true" />
            {t("common:export", "Export")}
          </button>
          <button
            type="button"
            data-testid="trace-purge-button"
            disabled={traces.length === 0}
            onClick={() => void purgeSemanticTraces()}
            className="inline-flex min-h-7 items-center gap-1 rounded border border-border bg-surface px-2 text-[10px] font-medium text-text-muted hover:bg-surface2 hover:text-text disabled:opacity-50"
          >
            <Trash2 className="h-3 w-3" aria-hidden="true" />
            {t("playground:inspector.purgeTraces", "Purge")}
          </button>
        </div>
      </div>

      {traces.length > 0 ? (
        <ul className="space-y-1.5" data-testid="semantic-trace-list">
          {traces.slice(0, 10).map((entry) => {
            const expanded = expandedTraceId === entry.id
            return (
              <li
                key={entry.id}
                className="rounded border border-border bg-surface p-2 text-[11px]"
              >
                <button
                  type="button"
                  aria-expanded={expanded}
                  onClick={() =>
                    setExpandedTraceId((curr) =>
                      curr === entry.id ? null : entry.id
                    )
                  }
                  className="flex w-full items-center justify-between gap-2 text-left"
                >
                  <span className="truncate font-mono text-[10px] text-text">
                    {entry.method} {entry.endpoint}
                  </span>
                  <span className="shrink-0 rounded-full border border-border bg-surface2 px-1.5 py-0.5 text-[9px] font-medium uppercase text-text-muted">
                    {entry.mode} · {entry.transitionKind}
                  </span>
                </button>
                {expanded ? (
                  <pre className="mt-1.5 max-h-40 overflow-auto whitespace-pre-wrap break-all rounded bg-surface2/60 p-2 font-mono text-[10px] text-text-muted">
                    {JSON.stringify(entry.requestSummary, null, 2)}
                  </pre>
                ) : null}
              </li>
            )
          })}
        </ul>
      ) : null}
    </section>
  )
}
