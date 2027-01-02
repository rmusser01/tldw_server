import React from "react"
import { SafeRouterLink as Link } from "./SafeRouterLink"
import { useTranslation } from "react-i18next"
import { Button, Drawer, Input, Spin, message } from "antd"
import { BookmarkPlus, ExternalLink, FileText, MapPin } from "lucide-react"
import { resolveServicePromptScope } from "@/services/service-prompts"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import type { WorkspaceSource } from "@/types/workspace"
import { unanswered } from "./StudioPane/hooks/useClaimReview"

export interface EvidenceCitationTarget {
  mediaId?: number | null
  sourceId?: string | null
  title: string
  excerpt?: string | null
  /** Where the excerpt starts in the stored text, in characters. */
  start?: number | null
  chunkIndex?: number | null
  pageNumber?: number | null
  timestamp?: string | null
  url?: string | null
}

interface EvidenceDrawerProps {
  open: boolean
  target: EvidenceCitationTarget | null
  workspaceId: string | null
  workspaceTag: string | null
  matchedSource?: WorkspaceSource | null
  onClose: () => void
  workspaceOnly?: boolean
  expectedScopeKey?: string
  onLocateInSources?: (target: EvidenceCitationTarget) => void
}

// The most that the source preview endpoint returns at once.
const MAX_PREVIEW_CHARS = 12_000
const MAX_PREVIEW_CHUNKS = 10

const ANCHORED_ANNOTATIONS_KEY_PREFIX = "tldw:research-workspace:source-annotations:v1:"

export const EvidenceDrawer: React.FC<EvidenceDrawerProps> = ({
  open,
  target,
  workspaceId,
  workspaceTag,
  matchedSource,
  onClose,
  workspaceOnly = false,
  expectedScopeKey,
  onLocateInSources
}) => {
  const { t } = useTranslation(["playground", "common"])
  const [messageApi, contextHolder] = message.useMessage()
  const [loading, setLoading] = React.useState(false)
  const [contextChunks, setContextChunks] = React.useState<
    Array<{ index?: number; text: string; isCited?: boolean }>
  >([])
  const [chunkWindow, setChunkWindow] = React.useState(3)
  const [attempt, setAttempt] = React.useState(0)
  const [failed, setFailed] = React.useState(false)
  // The document whose text is on screen. Asking for more of it must not take that text away first.
  const shownFor = React.useRef<string | undefined>(undefined)
  const [highlightNote, setHighlightNote] = React.useState("")
  const [savingHighlight, setSavingHighlight] = React.useState(false)

  // Around a known place only the text grows, so it is complete as soon as the text is at its limit.
  const longest = chunkWindow >= 12 ||
    (workspaceOnly && typeof target?.start === "number" && chunkWindow * 1800 >= MAX_PREVIEW_CHARS)
  const resolvedMediaId = target?.mediaId ?? matchedSource?.mediaId ?? null

  React.useEffect(() => {
    setChunkWindow(3)
    setHighlightNote("")
  }, [target?.mediaId, target?.sourceId, target?.chunkIndex, target?.excerpt])

  React.useEffect(() => {
    if (!open || !target) return
    let cancelled = false
    const controller = new AbortController()

    const passage = JSON.stringify([workspaceId, expectedScopeKey, matchedSource?.id, matchedSource?.mediaId,
      matchedSource?.webCapture?.versionNumber, target.excerpt, target.start])
    const loadContext = async () => {
      setLoading(true)
      setFailed(false)
      if (workspaceOnly && shownFor.current !== passage) {
        shownFor.current = undefined
        setContextChunks([])
      }
      try {
        if (
          workspaceId &&
          matchedSource?.id &&
          typeof tldwClient.getWorkspaceSourcePreview === "function"
        ) {
          const scope = workspaceOnly
            ? await resolveServicePromptScope({ signal: controller.signal })
            : undefined
          if (cancelled) return
          if (expectedScopeKey && scope?.scopeKey !== expectedScopeKey) {
            // Another account is signed in now. The text on screen is not theirs.
            shownFor.current = undefined
            setContextChunks([])
            return
          }
          const pin = workspaceOnly ? matchedSource.webCapture?.versionNumber : undefined
          const maxChars = Math.min(MAX_PREVIEW_CHARS, chunkWindow * 1800)
          const place = typeof target.start === "number" ? target.start : undefined
          const preview = await tldwClient.getWorkspaceSourcePreview(
            workspaceId,
            matchedSource.id,
            {
              max_chars: maxChars,
              // Around a known place, the first chunks of the document are no context.
              chunk_limit: place === undefined ? Math.min(MAX_PREVIEW_CHUNKS, chunkWindow) : 0,
              ...(place === undefined ? {} : { start_char: Math.max(0, place - Math.floor(maxChars / 3)) }),
              ...(pin !== undefined ? { version_number: pin } : {})
            },
            scope ? { requestScope: scope, signal: controller.signal } : undefined
          )
          if (cancelled) return
          if (workspaceOnly) {
            // A report may outlive a grant. Only show text returned by this workspace.
            let found: typeof contextChunks = []
            if (preview.workspace_id === workspaceId && preview.source_id === matchedSource.id &&
                preview.media_id === matchedSource.mediaId && preview.content_available &&
                (pin === undefined || preview.document_version_number === pin)) {
              found = preview.snippets.filter(snip =>
                snip.source_id === matchedSource.id && snip.media_id === matchedSource.mediaId
              ).map(snip => ({
                index: snip.chunk_index, text: snip.text,
                isCited: Boolean(target.excerpt && snip.text.includes(target.excerpt))
              }))
            }
            shownFor.current = passage
            setContextChunks(found)
            return
          }
          const snippets = Array.isArray((preview as any)?.snippets)
            ? (preview as any).snippets
            : []
          if (snippets.length > 0) {
            setContextChunks(
              snippets.map((snip: any, idx: number) => {
                const text = String(snip?.text || snip?.content || "")
                const chunkIdx =
                  typeof snip?.chunk_index === "number" ? snip.chunk_index : idx
                const isCited =
                  (typeof target.chunkIndex === "number" &&
                    chunkIdx === target.chunkIndex) ||
                  Boolean(
                    target.excerpt &&
                      text.toLowerCase().includes(target.excerpt.slice(0, 60).toLowerCase())
                  )
                return { index: chunkIdx, text, isCited }
              })
            )
            return
          }
        }

        if (workspaceOnly) return
        if (resolvedMediaId && typeof tldwClient.getMediaDetails === "function") {
          const details = await tldwClient.getMediaDetails(resolvedMediaId, {
            include_content: true,
            include_versions: false,
            include_version_content: false
          })
          if (cancelled) return
          const fullText = String(
            (details as any)?.content?.text ||
              (details as any)?.content ||
              (details as any)?.text ||
              ""
          )
          if (fullText) {
            const snippetNeedle = (target.excerpt || "").trim().slice(0, 80)
            const matchPos = snippetNeedle
              ? fullText.toLowerCase().indexOf(snippetNeedle.toLowerCase())
              : -1
            const radius = chunkWindow * 700
            const start = matchPos >= 0 ? Math.max(0, matchPos - radius) : 0
            const end = Math.min(fullText.length, start + radius * 2)
            setContextChunks([
              {
                index: target.chunkIndex ?? 0,
                text: fullText.slice(start, end),
                isCited: matchPos >= 0
              }
            ])
            return
          }
        }

        if (!cancelled) {
          setContextChunks(
            target.excerpt
              ? [{ index: target.chunkIndex ?? 0, text: target.excerpt, isCited: true }]
              : []
          )
        }
      } catch (error) {
        if (!cancelled && workspaceOnly) {
          if (unanswered(error)) setFailed(shownFor.current !== undefined)
          else {
            shownFor.current = undefined
            setContextChunks([])
          }
        }
        if (!cancelled && !workspaceOnly) {
          setContextChunks(
            target.excerpt
              ? [{ index: target.chunkIndex ?? 0, text: target.excerpt, isCited: true }]
              : []
          )
        }
      } finally {
        if (!cancelled) setLoading(false)
      }
    }

    void loadContext()
    return () => {
      cancelled = true
      controller.abort()
    }
  }, [attempt, chunkWindow, matchedSource?.id, matchedSource?.mediaId, matchedSource?.webCapture?.versionNumber,
      open, resolvedMediaId, target, workspaceId, workspaceOnly, expectedScopeKey])

  const handleSaveAnchoredHighlight = async () => {
    if (!target || (!target.excerpt && !highlightNote.trim())) return
    setSavingHighlight(true)
    const quote = (target.excerpt || contextChunks[0]?.text || "").slice(0, 600).trim()
    const noteBody = highlightNote.trim()
    const anchorMeta = [
      resolvedMediaId ? `media_id=${resolvedMediaId}` : null,
      typeof target.chunkIndex === "number" ? `chunk=${target.chunkIndex}` : null,
      typeof target.pageNumber === "number" ? `page=${target.pageNumber}` : null,
      target.timestamp ? `timestamp=${target.timestamp}` : null
    ]
      .filter(Boolean)
      .join(" | ")

    try {
      // ADR-145: Persist anchored highlights to server Notes API first (offline local fallback).
      if (typeof tldwClient.createNote === "function") {
        const keywords = [
          workspaceTag || (workspaceId ? `workspace:${workspaceId}` : null),
          "evidence-highlight",
          resolvedMediaId ? `media:${resolvedMediaId}` : null
        ].filter((k): k is string => Boolean(k))
        await tldwClient.createNote(
          [
            quote ? `> ${quote}` : "",
            noteBody,
            anchorMeta ? `\n\n_Source anchor: ${anchorMeta}_` : ""
          ]
            .filter(Boolean)
            .join("\n\n"),
          {
            title: `Highlight: ${target.title}`,
            keywords
          }
        )
      }
      // Also mirror into local cache for instant offline inspection
      if (matchedSource?.id && typeof window !== "undefined") {
        const storageKey = `${ANCHORED_ANNOTATIONS_KEY_PREFIX}${workspaceId || "local"}`
        const existing = JSON.parse(window.localStorage.getItem(storageKey) || "{}")
        const prevList = Array.isArray(existing[matchedSource.id])
          ? existing[matchedSource.id]
          : []
        const nowIso = new Date().toISOString()
        existing[matchedSource.id] = [
          {
            id: `hl-${Date.now()}`,
            quote,
            note: noteBody,
            chunkIndex: target.chunkIndex ?? null,
            pageNumber: target.pageNumber ?? null,
            mediaId: resolvedMediaId,
            syncedToServer: true,
            createdAt: nowIso,
            updatedAt: nowIso
          },
          ...prevList
        ]
        window.localStorage.setItem(storageKey, JSON.stringify(existing))
      }
      setHighlightNote("")
      messageApi.success(
        t("playground:evidence.highlightSaved", "Anchored highlight saved to workspace notes.")
      )
    } catch {
      messageApi.warning(
        t(
          "playground:evidence.highlightSavedOffline",
          "Server unavailable; saved highlight locally."
        )
      )
    } finally {
      setSavingHighlight(false)
    }
  }

  return (
    <>
      {contextHolder}
      <Drawer
        open={open}
        onClose={onClose}
        placement="right"
        size="min(480px, 100vw)"
        destroyOnHidden
        title={
          <div className="flex min-w-0 items-center gap-2">
            <FileText className="h-4 w-4 shrink-0 text-primary" aria-hidden="true" />
            <span className="truncate text-sm font-semibold">
              {target?.title || t("playground:evidence.drawerTitle", "Cited Evidence")}
            </span>
          </div>
        }
      >
        {target && (
          <div data-testid="workspace-evidence-drawer" className="space-y-4">
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-border bg-surface2/50 px-3 py-2 text-xs">
              <div className="flex flex-wrap items-center gap-1.5 text-text-muted">
                <MapPin className="h-3.5 w-3.5 text-primary" aria-hidden="true" />
                {typeof target.chunkIndex === "number" && (
                  <span className="rounded bg-surface px-1.5 py-0.5 font-medium text-text">
                    {t("playground:evidence.chunkBadge", "Chunk #{{n}}", {
                      n: target.chunkIndex + 1
                    })}
                  </span>
                )}
                {typeof target.pageNumber === "number" && (
                  <span className="rounded bg-surface px-1.5 py-0.5 font-medium text-text">
                    {t("playground:evidence.pageBadge", "Page {{n}}", {
                      n: target.pageNumber
                    })}
                  </span>
                )}
                {target.timestamp && (
                  <span className="rounded bg-surface px-1.5 py-0.5 font-medium text-text">
                    {target.timestamp}
                  </span>
                )}
                {resolvedMediaId && (
                  <span className="text-text-subtle">Media #{resolvedMediaId}</span>
                )}
              </div>
              <div className="flex items-center gap-2">
                {onLocateInSources && (
                  <button
                    type="button"
                    onClick={() => onLocateInSources(target)}
                    className="text-xs font-medium text-primary hover:underline"
                  >
                    {t("playground:evidence.locateInSources", "Locate in Sources")}
                  </button>
                )}
                {resolvedMediaId && !workspaceOnly && (
                  <Link
                    to={`/document-workspace?media_id=${encodeURIComponent(String(resolvedMediaId))}${workspaceId ? `&workspace_id=${encodeURIComponent(workspaceId)}` : ""}`}
                    data-testid="evidence-drawer-open-document-workspace"
                    className="inline-flex items-center gap-1 text-xs font-medium text-primary hover:underline"
                  >
                    {t("playground:evidence.openFullReader", "Open full reader")}
                    <ExternalLink className="h-3 w-3" aria-hidden="true" />
                  </Link>
                )}
              </div>
            </div>

            {workspaceOnly && (!loading || contextChunks.length > 0) && (
              <p role="status" className="text-xs text-text-muted">
                {!contextChunks.length
                  ? t("playground:ledger.unavailablePreview", "Source preview unavailable")
                  : !contextChunks.some(chunk => chunk.isCited)
                    ? t("playground:ledger.noPassage", "The passage is not in the part of the source shown here.")
                    : t("playground:ledger.match", "Cited passage found in the current preview")}
              </p>
            )}
            {target.excerpt && (!workspaceOnly || contextChunks.some(chunk => chunk.isCited && chunk.text !== target.excerpt)) && (
              <div className="rounded-lg border border-primary/30 bg-primary/5 p-3">
                <p className="mb-1 text-[11px] font-semibold uppercase tracking-wide text-primary">
                  {t("playground:evidence.citedPassage", "Cited passage")}
                </p>
                <blockquote className="whitespace-pre-wrap text-sm leading-relaxed text-text">
                  {target.excerpt}
                </blockquote>
              </div>
            )}

            <div className="space-y-2">
              <div className="flex items-center justify-between">
                <p className="text-xs font-semibold uppercase tracking-wide text-text-muted">
                  {t("playground:evidence.surroundingContext", "Surrounding source context")}
                </p>
                <Button
                  size="small"
                  // Not disabled while it loads: that would take the keyboard focus away.
                  onClick={() => {
                    if (loading) return
                    if (failed) setAttempt((n) => n + 1)
                    else setChunkWindow((w) => Math.min(12, w + 3))
                  }}
                  disabled={!failed && longest}
                >
                  {t("playground:evidence.expandContext", "Expand context")}
                </Button>
              </div>
              {failed && (
                <p role="status" className="text-xs text-warn">
                  {t("playground:evidence.moreFailed", "More of the source could not be loaded. Try again.")}
                </p>
              )}
              {loading && !(workspaceOnly && contextChunks.length) ? (
                <div className="flex items-center justify-center py-8">
                  <Spin />
                </div>
              ) : contextChunks.length === 0 ? (
                <p className="rounded border border-border bg-surface2/40 p-3 text-xs text-text-muted">
                  {t(
                    "playground:evidence.noContextAvailable",
                    "Source text preview is not available yet for this citation."
                  )}
                </p>
              ) : (
                <div className="space-y-2">
                  {contextChunks.map((chunk, idx) => (
                    <div
                      key={`${chunk.index ?? idx}-${idx}`}
                      className={`rounded-md border p-3 text-sm leading-relaxed whitespace-pre-wrap ${
                        chunk.isCited
                          ? "border-primary/40 bg-primary/5 text-text"
                          : "border-border bg-surface text-text-muted"
                      }`}
                    >
                      {typeof chunk.index === "number" && (
                        <div className="mb-1 text-[10px] font-semibold uppercase tracking-wide text-text-subtle">
                          Chunk #{chunk.index + 1}
                          {chunk.isCited ? " · Cited" : ""}
                        </div>
                      )}
                      {chunk.text}
                    </div>
                  ))}
                </div>
              )}
            </div>

            {!workspaceOnly && <div className="space-y-2 rounded-lg border border-border bg-surface2/30 p-3">
              <label
                htmlFor="evidence-drawer-highlight-note"
                className="flex items-center gap-1.5 text-xs font-semibold text-text"
              >
                <BookmarkPlus className="h-3.5 w-3.5 text-primary" aria-hidden="true" />
                {t("playground:evidence.saveAnchoredHighlight", "Save anchored highlight")}
              </label>
              <Input.TextArea
                id="evidence-drawer-highlight-note"
                rows={2}
                value={highlightNote}
                onChange={(event) => setHighlightNote(event.target.value)}
                placeholder={t(
                  "playground:evidence.highlightNotePlaceholder",
                  "Add a research note anchored to this passage..."
                )}
              />
              <Button
                type="primary"
                size="small"
                loading={savingHighlight}
                disabled={!target.excerpt && !highlightNote.trim()}
                onClick={() => void handleSaveAnchoredHighlight()}
              >
                {t("playground:evidence.saveHighlightButton", "Save highlight")}
              </Button>
            </div>}
          </div>
        )}
      </Drawer>
    </>
  )
}

export default EvidenceDrawer
