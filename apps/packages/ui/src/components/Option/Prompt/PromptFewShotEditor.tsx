import React, { useState } from "react"
import { Input, Segmented } from "antd"
import { ArrowDown, ArrowUp, Plus, Trash2 } from "lucide-react"
import { useTranslation } from "react-i18next"

export type FewShotPair = {
  input: string
  output: string
  explanation?: string
}

export const normalizeFewShotPairs = (raw: unknown): FewShotPair[] => {
  if (!raw) return []
  let parsed = raw
  if (typeof raw === "string") {
    const trimmed = raw.trim()
    if (!trimmed) return []
    try {
      parsed = JSON.parse(trimmed)
    } catch {
      return []
    }
  }
  if (!Array.isArray(parsed)) return []
  return parsed.map((entry: any) => {
    if (!entry || typeof entry !== "object") {
      return { input: "", output: "" }
    }
    const input =
      typeof entry.input === "string"
        ? entry.input
        : entry.inputs !== undefined
          ? typeof entry.inputs === "string"
            ? entry.inputs
            : JSON.stringify(entry.inputs)
          : ""
    const output =
      typeof entry.output === "string"
        ? entry.output
        : entry.outputs !== undefined
          ? typeof entry.outputs === "string"
            ? entry.outputs
            : JSON.stringify(entry.outputs)
          : ""
    const explanation =
      typeof entry.explanation === "string" ? entry.explanation : undefined
    return { input, output, explanation }
  })
}

export const pairsToStudioFewShotExamples = (pairs: FewShotPair[]) =>
  pairs
    .filter((p) => p.input.trim().length > 0 || p.output.trim().length > 0)
    .map((p) => {
      let inputs: Record<string, unknown> = { input: p.input }
      let outputs: Record<string, unknown> = { output: p.output }
      try {
        const parsedIn = JSON.parse(p.input)
        if (parsedIn && typeof parsedIn === "object" && !Array.isArray(parsedIn)) {
          inputs = parsedIn
        }
      } catch {
        // plain string input
      }
      try {
        const parsedOut = JSON.parse(p.output)
        if (parsedOut && typeof parsedOut === "object" && !Array.isArray(parsedOut)) {
          outputs = parsedOut
        }
      } catch {
        // plain string output
      }
      return {
        inputs,
        outputs,
        ...(p.explanation?.trim() ? { explanation: p.explanation.trim() } : {})
      }
    })

type PromptFewShotEditorProps = {
  value: FewShotPair[]
  onChange: (next: FewShotPair[]) => void
  disabled?: boolean
  showExplanation?: boolean
  allowJsonToggle?: boolean
}

export const PromptFewShotEditor: React.FC<PromptFewShotEditorProps> = ({
  value,
  onChange,
  disabled = false,
  showExplanation = false,
  allowJsonToggle = false
}) => {
  const { t } = useTranslation(["settings", "common"])
  const [editMode, setEditMode] = useState<"visual" | "json">("visual")
  const [jsonDraft, setJsonDraft] = useState("")
  const [jsonError, setJsonError] = useState<string | null>(null)

  const handleModeChange = (nextMode: "visual" | "json") => {
    if (nextMode === "json") {
      setJsonDraft(JSON.stringify(value, null, 2))
      setJsonError(null)
    } else if (jsonDraft.trim()) {
      try {
        const parsed = JSON.parse(jsonDraft)
        onChange(normalizeFewShotPairs(parsed))
        setJsonError(null)
      } catch {
        setJsonError(
          t("managePrompts.studio.prompts.invalidJson", {
            defaultValue: "Invalid JSON format"
          })
        )
        return
      }
    }
    setEditMode(nextMode)
  }

  const updatePair = (index: number, patch: Partial<FewShotPair>) => {
    const next = value.map((item, idx) =>
      idx === index ? { ...item, ...patch } : item
    )
    onChange(next)
  }

  const removePair = (index: number) => {
    onChange(value.filter((_, idx) => idx !== index))
  }

  const movePair = (index: number, delta: -1 | 1) => {
    const target = index + delta
    if (target < 0 || target >= value.length) return
    const next = [...value]
    const [item] = next.splice(index, 1)
    next.splice(target, 0, item)
    onChange(next)
  }

  return (
    <div className="space-y-3" data-testid="prompt-few-shot-editor">
      <div className="flex items-center justify-between gap-2">
        <span className="text-xs text-text-muted">
          {t("managePrompts.form.fewShot.helper", {
            defaultValue: "Add input/output examples to guide model tone and structure."
          })}
        </span>
        {allowJsonToggle && (
          <Segmented
            size="small"
            value={editMode}
            onChange={(val) => handleModeChange(val as "visual" | "json")}
            options={[
              { label: "Visual", value: "visual" },
              { label: "JSON", value: "json" }
            ]}
          />
        )}
      </div>

      {editMode === "json" ? (
        <div className="space-y-1">
          <Input.TextArea
            rows={6}
            className="font-mono text-xs"
            disabled={disabled}
            value={jsonDraft}
            onChange={(e) => {
              const raw = e.target.value
              setJsonDraft(raw)
              if (!raw.trim()) {
                setJsonError(null)
                onChange([])
                return
              }
              try {
                const parsed = JSON.parse(raw)
                setJsonError(null)
                onChange(normalizeFewShotPairs(parsed))
              } catch {
                setJsonError("Invalid JSON format")
              }
            }}
            data-testid="prompt-few-shot-json"
          />
          {jsonError && <p className="text-xs text-danger">{jsonError}</p>}
        </div>
      ) : (
        <>
          {value.length === 0 ? (
            <p className="rounded-md border border-dashed border-border p-3 text-xs text-text-muted">
              {t("managePrompts.form.fewShot.empty", {
                defaultValue: "No few-shot examples yet."
              })}
            </p>
          ) : (
            <div className="space-y-2.5">
              {value.map((pair, idx) => (
                <div
                  key={idx}
                  className="rounded-md border border-border bg-surface p-3 space-y-2"
                  data-testid={`few-shot-card-${idx}`}
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-medium text-text-muted">
                      Example {idx + 1}
                    </span>
                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        disabled={disabled || idx === 0}
                        onClick={() => movePair(idx, -1)}
                        aria-label={`Move example ${idx + 1} up`}
                        className="inline-flex min-h-7 min-w-7 items-center justify-center rounded text-text-muted hover:bg-surface2 hover:text-text disabled:opacity-40"
                      >
                        <ArrowUp className="size-3.5" />
                      </button>
                      <button
                        type="button"
                        disabled={disabled || idx === value.length - 1}
                        onClick={() => movePair(idx, 1)}
                        aria-label={`Move example ${idx + 1} down`}
                        className="inline-flex min-h-7 min-w-7 items-center justify-center rounded text-text-muted hover:bg-surface2 hover:text-text disabled:opacity-40"
                      >
                        <ArrowDown className="size-3.5" />
                      </button>
                      <button
                        type="button"
                        disabled={disabled}
                        onClick={() => removePair(idx)}
                        aria-label={`Remove example ${idx + 1}`}
                        className="inline-flex min-h-7 min-w-7 items-center justify-center rounded text-text-muted hover:bg-danger/10 hover:text-danger disabled:opacity-40"
                      >
                        <Trash2 className="size-3.5" />
                      </button>
                    </div>
                  </div>
                  <div className="grid grid-cols-1 gap-2 sm:grid-cols-2">
                    <label className="space-y-1">
                      <span className="text-xs font-medium text-text-muted">
                        Input
                      </span>
                      <Input.TextArea
                        rows={2}
                        disabled={disabled}
                        value={pair.input}
                        onChange={(e) =>
                          updatePair(idx, { input: e.target.value })
                        }
                        placeholder="Sample user input..."
                        data-testid={`few-shot-input-${idx}`}
                      />
                    </label>
                    <label className="space-y-1">
                      <span className="text-xs font-medium text-text-muted">
                        Expected Output
                      </span>
                      <Input.TextArea
                        rows={2}
                        disabled={disabled}
                        value={pair.output}
                        onChange={(e) =>
                          updatePair(idx, { output: e.target.value })
                        }
                        placeholder="Ideal assistant output..."
                        data-testid={`few-shot-output-${idx}`}
                      />
                    </label>
                  </div>
                  {showExplanation && (
                    <label className="block space-y-1">
                      <span className="text-xs font-medium text-text-muted">
                        Explanation (optional)
                      </span>
                      <Input
                        disabled={disabled}
                        value={pair.explanation || ""}
                        onChange={(e) =>
                          updatePair(idx, { explanation: e.target.value })
                        }
                        placeholder="Why this output is ideal..."
                      />
                    </label>
                  )}
                </div>
              ))}
            </div>
          )}

          <button
            type="button"
            disabled={disabled}
            onClick={() => onChange([...value, { input: "", output: "" }])}
            className="inline-flex items-center gap-1.5 rounded-md border border-border bg-surface px-3 py-1.5 text-xs font-medium text-text hover:bg-surface2 disabled:opacity-50"
            data-testid="few-shot-add-btn"
          >
            <Plus className="size-3.5" />
            Add few-shot example
          </button>
        </>
      )}
    </div>
  )
}
