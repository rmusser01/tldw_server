import React, { useEffect, useRef, useState } from "react"
import { Button, Modal } from "antd"
import { useTranslation } from "react-i18next"
import {
  loadWorkspaceArtifactHistory,
  type StudioHistory,
  type StudioSnapshot
} from "@/services/workspace-artifact-history"
import { useWorkspaceStore } from "@/store/workspace"
import { sameWorkspaceArtifactPayload } from "@/store/workspace-artifact-codec"
import type { GeneratedArtifact } from "@/types/workspace"
import { getResponsiveArtifactModalProps } from "./hooks/useArtifactExport"
import { SavedVersionPicker } from "./SavedVersionPicker"

interface StudioHistoryProps {
  workspaceId: string
  artifact: GeneratedArtifact
  isCurrent: () => boolean
  isMobile: boolean
  onClose: () => void
  onSaved: () => void
}

export default function StudioHistoryDialog({
  workspaceId,
  artifact,
  isCurrent,
  isMobile,
  onClose,
  onSaved
}: StudioHistoryProps) {
  const { t } = useTranslation(["playground", "common"])
  const [history, setHistory] = useState<StudioHistory | null>(null)
  const [version, setVersion] = useState(0)
  const [busy, setBusy] = useState(false)
  const [error, setError] = useState<"load" | "restore" | null>(null)
  const [attempt, retry] = React.useReducer((value) => value + 1, 0)
  const request = useRef<AbortController | null>(null)

  useEffect(() => {
    const controller = new AbortController()
    request.current = controller
    if (isCurrent()) {
      setError(null)
      void loadWorkspaceArtifactHistory(workspaceId, artifact, controller.signal).then(
        (saved) => {
          if (controller.signal.aborted || !isCurrent()) return
          setVersion(saved.versions.length)
          setHistory(saved)
        },
        () => {
          if (!controller.signal.aborted && isCurrent()) setError("load")
        }
      )
    }
    return () => controller.abort()
  }, [artifact, attempt, isCurrent, workspaceId])

  // The service checks the visible revision throughout the write, including the receipt.
  useEffect(() => {
    if (busy) return
    const check = () => {
      if (!useWorkspaceStore.getState().generatedArtifacts.includes(artifact)) onClose()
    }
    check()
    return useWorkspaceStore.subscribe(check)
  }, [artifact, busy, onClose])

  const versions = React.useMemo(
    () =>
      history?.versions
        .map((item, index) => ({ title: item.title, number: index + 1 }))
        .reverse() ?? [],
    [history]
  )
  const selected = history?.versions[version - 1]
  const current = history?.versions[versions.length - 1]
  const unchanged = selected === current || sameWorkspaceArtifactPayload(selected, current)
  const canRestore = !!selected && !unchanged && !busy && !error
  const restoreLabel = t("playground:studio.restoreVersion", "Restore version {{version}}", {
    version
  })
  const restore = async () => {
    const signal = request.current?.signal
    if (!canRestore || !signal || signal.aborted || !isCurrent()) return
    setBusy(true)
    try {
      await history.restore(version, signal)
      if (signal.aborted || !isCurrent()) return
      onSaved()
      onClose()
    } catch {
      if (signal.aborted || !isCurrent()) return
      setError("restore")
      setBusy(false)
    }
  }

  return (
    <Modal
      {...getResponsiveArtifactModalProps(isMobile, 760)}
      open
      centered={!isMobile}
      title={t("playground:studio.outputHistory", "Version history")}
      closable={!busy}
      onCancel={() => {
        if (!busy) onClose()
      }}
      footer={
        <div className="flex flex-wrap items-center justify-end gap-2">
          <Button disabled={busy} onClick={onClose}>
            {t("common:close", "Close")}
          </Button>
          {selected && (
            <Button
              type="primary"
              aria-label={restoreLabel}
              aria-busy={busy}
              loading={busy}
              disabled={!canRestore}
              onClick={restore}
            >
              {restoreLabel}
            </Button>
          )}
        </div>
      }
    >
      {!history && !error && (
        <p role="status">{t("playground:studio.loadingHistory", "Loading version history…")}</p>
      )}
      {selected && (
        <div className="min-w-0 space-y-3 break-words p-1 text-sm text-text">
          <SavedVersionPicker
            versions={versions}
            value={version}
            disabled={busy}
            onSelect={setVersion}
          />
          <p className="text-text-muted">
            {versions.length === 1
              ? t("playground:studio.onlyVersion", "This is the first saved version.")
              : unchanged && selected !== current
                ? t("playground:studio.identicalVersion", "This version matches the current one.")
                : t(
                    "playground:studio.restoreOutputScope",
                    "Restoring saves a new draft on this card. All later versions stay available."
                  )}
          </p>
          <SnapshotPreview key={version} item={selected} />
        </div>
      )}
      {error && (
        <div role="alert" className="mt-2 space-y-2 text-error">
          {error === "load" ? (
            <>
              <p>
                {t(
                  "playground:studio.historyLoadFailed",
                  "Couldn’t load version history. Retry or reload the workspace to check for changes."
                )}
              </p>
              <Button onClick={retry}>{t("common:retry", "Retry")}</Button>
            </>
          ) : (
            <p>
              {t(
                "playground:studio.historyRestoreFailed",
                "Couldn’t confirm the restore. Reload the workspace to check the latest version."
              )}
            </p>
          )}
        </div>
      )}
    </Modal>
  )
}

/** A passive preview never follows an embedded URL or opens the current specialist output. */
function SnapshotPreview({ item }: { item: StudioSnapshot }) {
  const { t } = useTranslation("playground")
  const { data, file, metadata } = item
  return (
    <div className="max-h-[50dvh] space-y-3 overflow-y-auto whitespace-pre-wrap rounded border border-border bg-surface p-3">
      <h3 className="font-semibold">{item.title}</h3>
      {file && (
        <div className="space-y-1 rounded bg-surface2 p-2">
          <p className="font-medium">{file.display_name}</p>
          <p className="break-all text-text-muted">
            {file.mime_type} ·{" "}
            {t("playground:studio.fileBytes", "{{size}} bytes", {
              size: file.size_bytes.toLocaleString()
            })}
          </p>
          <p className="break-all font-mono text-xs text-text-muted">SHA-256 {file.sha256}</p>
        </div>
      )}
      {item.summary && item.summary !== item.content && <p>{item.summary}</p>}
      {item.preview_text &&
        item.preview_text !== item.content &&
        item.preview_text !== item.summary && (
          <p className="text-text-muted">{item.preview_text}</p>
        )}
      {data.mermaid && data.mermaid !== item.content && <p>{data.mermaid}</p>}
      {data.table && (
        <p>
          {[data.table.headers, ...data.table.rows].map((cells) => cells.join(" | ")).join("\n")}
        </p>
      )}
      {data.flashcards?.map(({ front, back }, index) => (
        <div className="space-y-1 border-t border-border pt-2" key={index}>
          <p className="font-semibold">{front}</p>
          <p>{back}</p>
        </div>
      ))}
      {data.questions?.map(({ question, answer, explanation, options }, index) => (
        <div className="space-y-1 border-t border-border pt-2" key={index}>
          <p className="font-semibold">{question}</p>
          {options && options.length > 0 && (
            <ul className="list-disc ps-5">
              {options.map((choice, i) => (
                <li key={i}>{choice}</li>
              ))}
            </ul>
          )}
          <p>
            {t("playground:studio.quizAnswer", "Answer")} · {answer}
          </p>
          {explanation && <p className="text-text-muted">{explanation}</p>}
        </div>
      ))}
      {item.content && <p>{item.content}</p>}
      {item.source_ids.length > 0 && (
        <div className="space-y-1 border-t border-border pt-2">
          <h4 className="font-medium">{t("playground:studio.historySources", "Sources")}</h4>
          <ul className="list-disc ps-5">
            {item.source_ids.map((id, index) => {
              const detail = metadata.sourceDetails?.[index]
              return <li key={id}>{detail?.title || detail?.label || id}</li>
            })}
          </ul>
        </div>
      )}
    </div>
  )
}
