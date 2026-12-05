import { useEffect, useMemo, useRef, useState } from "react"
import { Tooltip, message } from "antd"
import {
  Check,
  CornerUpLeft,
  CopyIcon,
  DownloadIcon,
  Edit3,
  GitBranch,
  Pin,
  PinOff,
  X,
  Table2
} from "lucide-react"
import { useTranslation } from "react-i18next"
import { useStorage } from "@plasmohq/storage/hook"
import { Highlight, themes } from "prism-react-renderer"
import { browser } from "wxt/browser"
import { useArtifactsStore } from "@/store/artifacts"
import { useStoreMessageOption } from "@/store/option"
import { MermaidDiagramBlock } from "@/components/Common/MermaidDiagramBlock"
import type { DataTable, DataTableColumn, DataTableSource } from "@/types/data-tables"
import { queueDataTablesPrefill } from "@/utils/data-tables-prefill"
import { isExtensionRuntime } from "@/utils/browser-runtime"
import { smoothScrollBehavior } from "@/utils/reduced-motion"

const normalizeLanguage = (language?: string): string => {
  const lang = (language || "").toLowerCase()
  if (lang === "js" || lang === "jsx") return "javascript"
  if (lang === "ts" || lang === "tsx") return "typescript"
  if (lang === "sh" || lang === "bash") return "bash"
  if (lang === "py") return "python"
  if (lang === "md" || lang === "markdown") return "markdown"
  if (lang === "yml") return "yaml"
  if (!lang) return "plaintext"
  return lang
}

const openExtensionUrl = (
  path: `/options.html${string}` | `/sidepanel.html${string}`
) => {
  try {
    if (browser?.runtime?.getURL) {
      const url = browser.runtime.getURL(path)
      if (browser.tabs?.create) {
        browser.tabs.create({ url })
      } else {
        window.open(url, "_blank")
      }
      return
    }
  } catch (err) {
    console.debug("[ArtifactsPanel] openExtensionUrl browser API unavailable:", err)
  }

  try {
    if (typeof chrome !== "undefined" && chrome.runtime?.getURL) {
      const url = chrome.runtime.getURL(path)
      window.open(url, "_blank")
      return
    }
    if (
      typeof chrome !== "undefined" &&
      chrome.runtime?.openOptionsPage &&
      path.includes("/options.html")
    ) {
      chrome.runtime.openOptionsPage()
      return
    }
  } catch (err) {
    console.debug("[ArtifactsPanel] openExtensionUrl chrome API unavailable:", err)
  }

  window.open(path, "_blank")
}

const buildUniqueColumnNames = (headers: string[]): string[] => {
  const seen = new Set<string>()
  return headers.map((raw, index) => {
    const base = raw?.trim() || `Column ${index + 1}`
    let name = base
    let count = 1
    while (seen.has(name)) {
      count += 1
      name = `${base} (${count})`
    }
    seen.add(name)
    return name
  })
}

const buildDataTableFromArtifact = (
  title: string,
  table: { headers: string[]; rows: string[][] },
  prompt: string,
  source?: DataTableSource
): DataTable => {
  const columnNames = buildUniqueColumnNames(table.headers)
  const columns: DataTableColumn[] = columnNames.map((name, index) => ({
    id: `col-${index + 1}`,
    name,
    type: "text"
  }))
  const rows = table.rows.map((row) => {
    const entry: Record<string, string> = {}
    columnNames.forEach((name, idx) => {
      entry[name] = row?.[idx] ?? ""
    })
    return entry
  })
  const timestamp = new Date().toISOString()
  return {
    id: `artifact-${Date.now()}`,
    name: title || "Imported Table",
    description: undefined,
    prompt,
    columns,
    rows,
    sources: source ? [source] : [],
    created_at: timestamp,
    updated_at: timestamp,
    row_count: rows.length
  }
}

export const ArtifactsPanel = () => {
  const { t } = useTranslation(["common", "dataTables"])
  const [codeTheme] = useStorage("codeTheme", "auto")
  const {
    active,
    history,
    isOpen,
    isPinned,
    documents,
    activeDocumentId,
    openArtifact,
    closeArtifact,
    setPinned,
    createRevision,
    selectRevision,
    setPinMode,
    renameDocument,
    setRevisionPreviewStatus
  } = useArtifactsStore()
  const { serverChatId, serverChatTitle } = useStoreMessageOption((state) => ({
    serverChatId: state.serverChatId,
    serverChatTitle: state.serverChatTitle
  }))
  const [copied, setCopied] = useState(false)
  const [isEditingSource, setIsEditingSource] = useState(false)
  const [draftContent, setDraftContent] = useState("")
  const [editBaseRevisionId, setEditBaseRevisionId] = useState<string | null>(null)
  const [staleParentConflict, setStaleParentConflict] = useState(false)
  const [isRenaming, setIsRenaming] = useState(false)
  const [draftTitle, setDraftTitle] = useState("")
  const copyTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null)
  useEffect(() => {
    return () => {
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current)
    }
  }, [])
  useEffect(() => {
    setCopied(false)
    setIsEditingSource(false)
    setStaleParentConflict(false)
    setIsRenaming(false)
  }, [active?.id, active?.revisionId])

  const normalizedLanguage = useMemo(
    () => normalizeLanguage(active?.language),
    [active?.language]
  )

  const resolveTheme = (key: string) => {
    if (key === "auto") {
      let isDark = false
      try {
        if (typeof document !== "undefined") {
          const root = document.documentElement
          if (root.classList.contains("dark")) {
            isDark = true
          } else if (root.classList.contains("light")) {
            isDark = false
          } else if (typeof window !== "undefined") {
            isDark = window.matchMedia("(prefers-color-scheme: dark)").matches
          }
        }
      } catch {
        isDark = false
      }
      return isDark ? themes.dracula : themes.github
    }
    switch (key) {
      case "github":
        return themes.github
      case "nightOwl":
        return themes.nightOwl
      case "nightOwlLight":
        return themes.nightOwlLight
      case "vsDark":
        return themes.vsDark
      case "dracula":
      default:
        return themes.dracula
    }
  }

  if (!isOpen || !active) {
    return null
  }

  const activeDoc =
    (activeDocumentId ? documents[activeDocumentId] : undefined) ??
    (active?.id ? documents[active.id] : undefined)
  const activeRevision =
    activeDoc?.revisions.find((r) => r.id === activeDoc.activeRevisionId) ??
    activeDoc?.revisions[activeDoc.revisions.length - 1] ??
    null
  const revisions = activeDoc?.revisions ?? []

  const isMermaidDiagramArtifact =
    active.kind === "diagram" && normalizedLanguage === "mermaid"
  const isCodeArtifact =
    active.kind === "code" ||
    active.kind === "openui" ||
    active.kind === "html" ||
    (active.kind === "diagram" && !isMermaidDiagramArtifact)
  const highlightLanguage = normalizedLanguage

  const handleStartEdit = () => {
    setDraftContent(active.content)
    setEditBaseRevisionId(activeRevision?.id ?? null)
    setStaleParentConflict(false)
    setIsEditingSource(true)
  }

  const handleSaveRevision = (asBranch = false) => {
    if (!activeDoc) return
    const result = createRevision(activeDoc.id, {
      content: draftContent,
      expectedParentRevisionId: editBaseRevisionId,
      origin: asBranch ? "branch" : "user_edit",
      allowBranchFromNonLatest: asBranch
    })
    if (result.ok === false && result.reason === "stale_parent") {
      setStaleParentConflict(true)
      return
    }
    setIsEditingSource(false)
    setStaleParentConflict(false)
  }

  const handleCommitRename = () => {
    if (activeDoc && draftTitle.trim()) {
      renameDocument(activeDoc.id, draftTitle.trim())
    }
    setIsRenaming(false)
  }

  const handleCopy = () => {
    void Promise.resolve(navigator.clipboard?.writeText(active.content))
      .then(() => {
        setCopied(true)
        message.success(t("copied", "Copied"))
        if (copyTimerRef.current) clearTimeout(copyTimerRef.current)
        copyTimerRef.current = setTimeout(() => setCopied(false), 1800)
      })
      .catch(() => {
        message.error(t("copyFailed", "Failed to copy"))
      })
  }

  const handleDownload = () => {
    const blob = new Blob([active.content], { type: "text/plain" })
    const url = window.URL.createObjectURL(blob)
    const a = document.createElement("a")
    a.href = url
    a.download = `artifact_${new Date()
      .toISOString()
      .replace(/[:.]/g, "-")}.${normalizedLanguage || "txt"}`
    document.body.appendChild(a)
    a.click()
    document.body.removeChild(a)
    window.URL.revokeObjectURL(url)
  }

  const handleJumpToSource = () => {
    const focusArtifactsTrigger = () => {
      window.setTimeout(() => {
        window.dispatchEvent(new CustomEvent("tldw:focus-artifacts-trigger"))
      }, 0)
    }
    if (typeof document !== "undefined" && active?.id) {
      const origin = document.getElementById(`artifact-origin-${active.id}`)
      if (origin && typeof origin.scrollIntoView === "function") {
        origin.scrollIntoView({ behavior: smoothScrollBehavior(), block: "center" })
        closeArtifact()
        focusArtifactsTrigger()
        return
      }
    }
    closeArtifact()
    window.dispatchEvent(new CustomEvent("tldw:scroll-to-latest"))
    focusArtifactsTrigger()
  }

  const handleSaveToDataTables = async () => {
    if (!active?.table) {
      message.error(t("dataTables:noTableToSave", "No table to save"))
      return
    }
    const promptText = t(
      "dataTables:importedPrompt",
      "Imported from table artifact"
    )
    const source =
      serverChatId != null
        ? {
            type: "chat" as const,
            id: String(serverChatId),
            title: serverChatTitle || active.title || `Chat ${serverChatId}`
          }
        : undefined
    const table = buildDataTableFromArtifact(
      active.title,
      active.table,
      promptText,
      source
    )
    await queueDataTablesPrefill({ kind: "artifact", table, source })
    const isWebUi =
      typeof window !== "undefined" &&
      ("__NEXT_DATA__" in window || !isExtensionRuntime())
    if (isWebUi) {
      window.location.assign("/data-tables")
      return
    }
    openExtensionUrl("/options.html#/data-tables")
  }

  const pinLabel = (
    isPinned ? t("artifactsUnpin", "Unpin") : t("artifactsPin", "Pin")
  ) as string
  const closeLabel = t("artifactsClose", "Close") as string
  const footerActionClass =
    "inline-flex min-h-11 sm:min-h-8 items-center gap-1.5 whitespace-nowrap rounded-md border border-border bg-surface2 px-3 py-1.5 text-xs font-medium text-text transition-colors hover:bg-surface focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"

  return (
    <aside
      data-testid="artifacts-panel"
      className="flex h-full min-w-[280px] flex-col border-l border-border bg-surface">
      <div className="flex items-center justify-between gap-2 border-b border-border px-4 py-2">
        <div className="min-w-0 flex-1">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="text-[10px] font-semibold uppercase tracking-wide text-text-subtle">
              {t("artifactsTitle", "Artifact")}
            </span>
            <span
              data-testid="canvas-local-provenance-chip"
              className="rounded-full border border-border bg-surface2 px-2 py-0.5 text-[10px] font-medium text-text-muted"
            >
              {t("canvasLocalProvenance", "On this device · Not synced")}
            </span>
          </div>
          {isRenaming && activeDoc ? (
            <div className="mt-1 flex items-center gap-1">
              <input
                type="text"
                data-testid="canvas-rename-input"
                value={draftTitle}
                onChange={(event) => setDraftTitle(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter") handleCommitRename()
                  if (event.key === "Escape") setIsRenaming(false)
                }}
                aria-label={t("canvasRenameInput", "Canvas document title") as string}
                className="min-w-0 flex-1 rounded border border-border bg-surface2 px-2 py-0.5 text-xs text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              />
              <button
                type="button"
                onClick={handleCommitRename}
                className="rounded bg-primary px-2 py-0.5 text-[11px] font-medium text-primary-foreground"
              >
                {t("save", "Save")}
              </button>
            </div>
          ) : history.length > 1 ? (
            <select
              aria-label={t("artifactsSwitch", "Switch artifact") as string}
              value={active.id}
              onChange={(event) => {
                const selected = history.find(
                  (item) => item.id === event.target.value
                )
                if (selected) openArtifact(selected)
              }}
              className="mt-0.5 max-w-full truncate rounded-md border border-border bg-surface2 px-2 py-1 text-sm font-medium text-text focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              {history.map((item, idx) => (
                <option key={item.id} value={item.id}>
                  {item.title} ({idx + 1}/{history.length})
                </option>
              ))}
            </select>
          ) : (
            <div className="flex items-center gap-1.5">
              <div className="truncate text-sm font-medium text-text">
                {active.title}
              </div>
              {activeDoc ? (
                <button
                  type="button"
                  data-testid="canvas-rename-trigger"
                  aria-label={t("canvasRename", "Rename artifact") as string}
                  onClick={() => {
                    setDraftTitle(activeDoc.title)
                    setIsRenaming(true)
                  }}
                  className="inline-flex h-6 w-6 shrink-0 items-center justify-center rounded text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                >
                  <Edit3 className="h-3 w-3" aria-hidden="true" />
                </button>
              ) : null}
            </div>
          )}
          {activeDoc && revisions.length > 0 ? (
            <div className="mt-1.5 flex flex-wrap items-center gap-1.5 text-[11px]">
              <select
                data-testid="canvas-revision-select"
                aria-label={t("canvasRevisionSelect", "Select revision") as string}
                value={activeRevision?.id ?? ""}
                onChange={(event) =>
                  selectRevision(activeDoc.id, event.target.value)
                }
                className="rounded border border-border bg-surface2 px-1.5 py-0.5 text-[11px] font-medium text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                {revisions.map((rev) => (
                  <option key={rev.id} value={rev.id}>
                    v{rev.versionNumber} ({rev.origin === "assistant" ? "assistant" : rev.origin === "branch" ? "branch" : "edit"})
                  </option>
                ))}
              </select>
              <button
                type="button"
                data-testid="canvas-pin-mode-toggle"
                onClick={() =>
                  setPinMode(
                    activeDoc.id,
                    activeDoc.pinMode === "pinned_revision"
                      ? "follow_latest"
                      : "pinned_revision"
                  )
                }
                className="rounded border border-border bg-surface2 px-1.5 py-0.5 text-[10px] font-medium text-text-muted hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
              >
                {activeDoc.pinMode === "pinned_revision"
                  ? t("canvasPinnedRevision", "Pinned revision")
                  : t("canvasFollowLatest", "Follow latest")}
              </button>
              {!isEditingSource ? (
                <button
                  type="button"
                  data-testid="canvas-edit-source-trigger"
                  onClick={handleStartEdit}
                  className="inline-flex items-center gap-1 rounded border border-border bg-surface px-1.5 py-0.5 text-[10px] font-medium text-text hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                >
                  <Edit3 className="h-3 w-3" aria-hidden="true" />
                  {t("canvasNewRevision", "Edit")}
                </button>
              ) : null}
            </div>
          ) : null}
        </div>
        <div className="flex shrink-0 items-center gap-1">
          <Tooltip title={pinLabel}>
            <button
              type="button"
              aria-label={pinLabel}
              aria-pressed={isPinned}
              onClick={() => setPinned(!isPinned)}
              className={`inline-flex min-h-11 min-w-11 sm:min-h-9 sm:min-w-9 items-center justify-center rounded-md text-text-subtle transition-colors hover:bg-surface2 hover:text-text focus:outline-none focus-visible:ring-2 focus-visible:ring-focus ${isPinned ? "bg-primary/10 text-primaryStrong" : ""}`}
            >
              {isPinned ? (
                <PinOff className="h-4 w-4" aria-hidden="true" />
              ) : (
                <Pin className="h-4 w-4" aria-hidden="true" />
              )}
            </button>
          </Tooltip>
          <Tooltip title={closeLabel}>
            <button
              type="button"
              data-testid="artifacts-panel-close"
              aria-label={closeLabel}
              onClick={() => {
                closeArtifact()
                window.setTimeout(() => {
                  window.dispatchEvent(
                    new CustomEvent("tldw:focus-artifacts-trigger")
                  )
                }, 0)
              }}
              className="inline-flex min-h-11 min-w-11 sm:min-h-9 sm:min-w-9 items-center justify-center rounded-md text-text-subtle transition-colors hover:bg-surface2 hover:text-text focus:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              <X className="h-4 w-4" aria-hidden="true" />
            </button>
          </Tooltip>
        </div>
      </div>
      <div className="flex-1 overflow-auto px-4 py-3">
        {activeRevision?.previewStatus === "failed" ? (
          <div
            data-testid="canvas-preview-status-banner"
            role="status"
            className="mb-3 rounded-md border border-warn/40 bg-warn/10 px-3 py-2 text-xs text-text"
          >
            <div className="flex flex-wrap items-center gap-2 font-medium">
              <span className="rounded-full border border-success/40 bg-success/10 px-2 py-0.5 text-[10px] text-success">
                {t("canvasSourceSaved", "Source saved")}
              </span>
              <span className="rounded-full border border-warn/40 bg-warn/15 px-2 py-0.5 text-[10px] text-warn">
                {t("canvasPreviewFailed", "Preview failed")}
              </span>
            </div>
            {activeRevision.previewError ? (
              <p className="mt-1 text-[11px] text-text-muted">
                {activeRevision.previewError}
              </p>
            ) : null}
          </div>
        ) : null}

        {isEditingSource ? (
          <div className="space-y-2">
            {staleParentConflict ? (
              <div
                data-testid="canvas-stale-parent-warning"
                role="alert"
                className="rounded-md border border-warn/40 bg-warn/10 px-3 py-2 text-xs text-text"
              >
                <p className="font-medium">
                  {t(
                    "canvasStaleParentTitle",
                    "A newer revision was saved while you were editing."
                  )}
                </p>
                <div className="mt-2 flex flex-wrap gap-2">
                  <button
                    type="button"
                    onClick={() => handleSaveRevision(true)}
                    className="inline-flex items-center gap-1 rounded bg-primary px-2.5 py-1 text-[11px] font-medium text-primary-foreground"
                  >
                    <GitBranch className="h-3 w-3" aria-hidden="true" />
                    {t("canvasSaveAsBranch", "Save as branch revision")}
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setIsEditingSource(false)
                      setStaleParentConflict(false)
                    }}
                    className="rounded border border-border bg-surface px-2.5 py-1 text-[11px] text-text"
                  >
                    {t("cancel", "Cancel")}
                  </button>
                </div>
              </div>
            ) : null}
            <textarea
              data-testid="canvas-edit-textarea"
              rows={14}
              value={draftContent}
              onChange={(event) => setDraftContent(event.target.value)}
              className="w-full rounded-md border border-border bg-surface2 p-3 font-mono text-xs text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            />
            <div className="flex items-center justify-end gap-2">
              <button
                type="button"
                onClick={() => {
                  setIsEditingSource(false)
                  setStaleParentConflict(false)
                }}
                className="rounded-md border border-border bg-surface px-3 py-1.5 text-xs font-medium text-text hover:bg-surface2"
              >
                {t("cancel", "Cancel")}
              </button>
              <button
                type="button"
                data-testid="canvas-save-revision-button"
                onClick={() => handleSaveRevision(false)}
                className="rounded-md bg-primary px-3 py-1.5 text-xs font-medium text-primary-foreground hover:bg-primaryStrong"
              >
                {t("canvasSaveRevision", "Save new revision")}
              </button>
            </div>
          </div>
        ) : isMermaidDiagramArtifact ? (
          <MermaidDiagramBlock
            enableArtifactAction={false}
            source={active.content}
            onRenderErrorChange={(err) => {
              if (!activeDoc || !activeRevision) return
              setRevisionPreviewStatus(
                activeDoc.id,
                activeRevision.id,
                err ? "failed" : "ok",
                err
              )
            }}
          />
        ) : isCodeArtifact ? (
          <Highlight
            code={active.content}
            language={highlightLanguage as any}
            theme={resolveTheme(codeTheme || "dracula")}>
            {({
              className: highlightClassName,
              style,
              tokens,
              getLineProps,
              getTokenProps
            }) => (
              <pre
                className={`${highlightClassName} m-0 overflow-x-auto rounded-xl bg-surface2/80 px-4 py-3 text-[0.85rem]`}
                style={{
                  ...style,
                  fontFamily:
                    "var(--font-family-mono, ui-monospace, SFMono-Regular, Menlo, monospace)"
                }}>
                <div className="table w-full">
                  {tokens.map((line, i) => {
                    const { key: _lineKey, ...lineProps } = getLineProps({
                      line,
                      key: i
                    })
                    return (
                      <div key={i} {...lineProps} className="table-row">
                        <span className="table-cell w-px min-w-[2ch] select-none pr-3 text-right text-xs text-text-subtle">
                          {i + 1}
                        </span>
                        <span className="table-cell whitespace-pre">
                          {line.map((token, key) => {
                            const { key: _tokenKey, ...tokenProps } =
                              getTokenProps({ token, key })
                            return <span key={key} {...tokenProps} />
                          })}
                        </span>
                      </div>
                    )
                  })}
                </div>
              </pre>
            )}
          </Highlight>
        ) : active.kind === "table" && active.table ? (
          <div className="overflow-auto rounded-xl border border-border bg-surface2/60">
            <table className="w-full border-collapse text-xs text-text">
              {active.table.headers.length > 0 && (
                <thead className="bg-surface2">
                  <tr>
                    {active.table.headers.map((header, index) => (
                      <th
                        key={`${header}-${index}`}
                        className="whitespace-nowrap border-b border-border px-3 py-2 text-left text-[10px] font-semibold uppercase tracking-wide text-text-subtle">
                        {header || "-"}
                      </th>
                    ))}
                  </tr>
                </thead>
              )}
              <tbody>
                {active.table.rows.map((row, rowIndex) => (
                  <tr key={`row-${rowIndex}`} className="odd:bg-surface/60">
                    {row.map((cell, cellIndex) => (
                      <td
                        key={`cell-${rowIndex}-${cellIndex}`}
                        className="whitespace-nowrap border-b border-border px-3 py-2 text-xs text-text">
                        {cell || "-"}
                      </td>
                    ))}
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        ) : (
          <pre className="whitespace-pre-wrap rounded-xl bg-surface2/80 px-4 py-3 text-xs text-text">
            {active.content}
          </pre>
        )}
      </div>
      <div
        role="group"
        aria-label={t("artifactsActions", "Artifact actions")}
        className="flex flex-wrap items-center gap-2 border-t border-border px-4 py-2"
      >
        <Tooltip title={t("artifactsJumpToSource", "Jump to source message")}>
          <button
            type="button"
            data-testid="artifacts-jump-source"
            onClick={handleJumpToSource}
            className={footerActionClass}
          >
            <CornerUpLeft className="h-3.5 w-3.5" aria-hidden="true" />
            <span>{t("artifactsJumpToSourceShort", "Jump to source")}</span>
          </button>
        </Tooltip>
        <Tooltip title={copied ? t("copied", "Copied") : t("artifactsCopy", "Copy")}>
          <button
            type="button"
            onClick={handleCopy}
            className={footerActionClass}
          >
            {copied ? (
              <Check className="h-3.5 w-3.5 text-success" aria-hidden="true" />
            ) : (
              <CopyIcon className="h-3.5 w-3.5" aria-hidden="true" />
            )}
            <span>
              {copied ? t("copied", "Copied") : t("artifactsCopy", "Copy")}
            </span>
          </button>
        </Tooltip>
        <Tooltip title={t("artifactsDownload", "Download")}>
          <button
            type="button"
            onClick={handleDownload}
            className={footerActionClass}
          >
            <DownloadIcon className="h-3.5 w-3.5" aria-hidden="true" />
            <span>{t("artifactsDownload", "Download")}</span>
          </button>
        </Tooltip>
        {active.kind === "table" && active.table && (
          <Tooltip title={t("dataTables:saveFromArtifact", "Save to Data Tables")}>
            <button
              type="button"
              onClick={handleSaveToDataTables}
              className={footerActionClass}
            >
              <Table2 className="h-3.5 w-3.5" aria-hidden="true" />
              <span>{t("dataTables:saveFromArtifact", "Save to Data Tables")}</span>
            </button>
          </Tooltip>
        )}
      </div>
    </aside>
  )
}
