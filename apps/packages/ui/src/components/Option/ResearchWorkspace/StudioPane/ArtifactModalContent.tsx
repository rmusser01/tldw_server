import React, { useState } from "react"
import type { MessageInstance } from "antd/es/message/interface"
import { useTranslation } from "react-i18next"
import { Button, Input, Table as AntTable, message } from "antd"
import { Plus, Save, Search } from "lucide-react"

import { MermaidDiagramBlock } from "@/components/Common/MermaidDiagramBlock"
import { MarkdownPreview } from "@/components/Common/MarkdownPreview"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import type { GeneratedArtifact } from "@/types/workspace"

import {
  extractMermaidCode,
  isLikelyMermaidDiagram,
  markdownTableToCsv,
  parseMarkdownTable,
} from "./hooks/useArtifactGeneration"
import { downloadBlobFile } from "./hooks/useArtifactExport"
import type {
  FlashcardDraft,
  QuizQuestionDraft,
} from "./hooks/useQuizParsing"
import {
  WORKSPACE_UNDO_WINDOW_MS,
  scheduleWorkspaceUndoAction,
  undoWorkspaceAction,
  finalizeWorkspaceUndoAction,
} from "../undo-manager"
import { buildProposalDeepResearchVerificationSections } from "./proposal-deep-research-verification"
import { renderWorkspaceMessageActionContent } from "../workspace-message-content"

const MAX_DISPLAYED_UNRESOLVED_QUESTIONS = 3

const useEditorRemovalUndo = (messageApi: MessageInstance) => {
  const pending = React.useRef(new Map<string, string>())
  const messages = React.useRef(messageApi)
  messages.current = messageApi
  const finalize = React.useCallback(() => {
    for (const [id, key] of pending.current) {
      finalizeWorkspaceUndoAction(id)
      messages.current.destroy(key)
    }
    pending.current.clear()
  }, [])
  React.useEffect(() => () => finalize(), [finalize])
  return { remember: (id: string, key: string) => pending.current.set(id, key), finalize }
}

export const MindMapArtifactViewer: React.FC<{
  content: string
}> = ({ content }) => {
  const mermaidCode = React.useMemo(() => extractMermaidCode(content), [content])
  const canRenderMermaid = React.useMemo(
    () => isLikelyMermaidDiagram(mermaidCode),
    [mermaidCode]
  )

  if (!canRenderMermaid) {
    return (
      <div className="flex max-h-[70vh] flex-col gap-3">
        <div className="rounded border border-warning/40 bg-warning/10 p-3 text-sm text-text">
          Unable to render this mind map as a diagram. Showing raw output instead.
        </div>
        <div className="max-h-[56vh] overflow-auto whitespace-pre-wrap rounded border border-border bg-surface p-4 text-sm">
          {content}
        </div>
      </div>
    )
  }

  return (
    <div className="max-h-[70vh] overflow-y-auto">
      <MermaidDiagramBlock source={mermaidCode} enableArtifactAction={false} />
    </div>
  )
}

export const DataTableArtifactViewer: React.FC<{
  title: string
  content: string
  renderDetails?: (jump?: (row: number) => void) => React.ReactNode
}> = ({ title, content, renderDetails }) => {
  const [query, setQuery] = useState("")
  const [page, setPage] = useState(1)
  const [location, setLocation] = useState<{ row: number; request: number } | null>(null)
  const table = React.useRef<HTMLDivElement>(null)
  const tableData = React.useMemo(() => parseMarkdownTable(content), [content])
  const jump = (row: number) => {
    setQuery("")
    setPage(Math.ceil(row / 10))
    setLocation(previous => ({ row, request: (previous?.request ?? 0) + 1 }))
  }
  React.useEffect(() => {
    if (!location) return
    const target = table.current?.querySelector<HTMLElement>(`[data-row-key="${location.row}"]`)
    target?.focus()
    target?.scrollIntoView?.({ block: "center" })
  }, [location])

  const columns = React.useMemo(() => {
    if (!tableData) return []
    return tableData.headers.map((header, index) => ({
      title: header || `Column ${index + 1}`,
      dataIndex: `col_${index}`,
      key: `col_${index}`,
      sorter: (a: Record<string, string>, b: Record<string, string>) =>
        String(a[`col_${index}`] || "").localeCompare(
          String(b[`col_${index}`] || ""),
          undefined,
          { sensitivity: "base", numeric: true }
        )
    }))
  }, [tableData])

  const dataSource = React.useMemo(() => {
    const needle = query.trim().toLowerCase()
    return (tableData?.rows ?? []).flatMap((row, index) => {
      if (needle && !row.some(cell => cell.toLowerCase().includes(needle))) return []
      const record: Record<string, string> = { key: String(index + 1) }
      row.forEach((cell, cellIndex) => {
        record[`col_${cellIndex}`] = cell
      })
      return [record]
    })
  }, [query, tableData])

  const handleDownloadCsv = () => {
    if (!tableData) return
    const csv = markdownTableToCsv(tableData)
    const csvBlob = new Blob([csv], { type: "text/csv;charset=utf-8" })
    downloadBlobFile(csvBlob, `${title || "data-table"}.csv`)
  }

  const handleDownloadJson = () => {
    if (!tableData) return
    const jsonBlob = new Blob(
      [
        JSON.stringify(
          {
            title: title || "Data Table",
            table: tableData
          },
          null,
          2
        )
      ],
      { type: "application/json;charset=utf-8" }
    )
    downloadBlobFile(jsonBlob, `${title || "data-table"}.json`)
  }

  if (!tableData) {
    return (<>
      <div className="max-h-[70vh] overflow-y-auto whitespace-pre-wrap rounded border border-border bg-surface p-3 text-sm">
        {content}
      </div>
      {renderDetails?.()}
    </>)
  }

  return (<>
    <div ref={table} className="flex max-h-[70vh] flex-col gap-3">
      <div className="flex flex-wrap items-center gap-2">
        <Input
          aria-label="Filter table rows"
          value={query}
          onChange={(event) => { setQuery(event.target.value); setPage(1) }}
          placeholder="Filter table rows"
          prefix={<Search className="h-4 w-4 text-text-muted" />}
          className="w-72"
        />
        <Button size="small" onClick={handleDownloadCsv}>
          Export CSV
        </Button>
        <Button size="small" onClick={handleDownloadJson}>
          Export JSON
        </Button>
      </div>
      <AntTable
        key={location?.request ?? 0}
        onRow={() => ({ tabIndex: -1 })}
        rowClassName={row => row.key === String(location?.row) ? "bg-primary/10 outline outline-primary" : ""}
        columns={columns}
        dataSource={dataSource}
        pagination={{ current: page, onChange: setPage, pageSize: 10, showSizeChanger: false, size: "small" }}
        size="small"
        scroll={{ x: true, y: 420 }}
      />
    </div>
    {renderDetails?.(jump)}
  </>)
}

const getArtifactPreviewRef = (
  artifact: GeneratedArtifact,
  formats: string[]
) => {
  const normalizedFormats = new Set(
    formats.map((format) => format.trim().toLowerCase()).filter(Boolean)
  )
  const ref = artifact.exportRefs?.find((entry) => {
    const format = String(entry.format || "").trim().toLowerCase()
    const status = String(entry.status || "ready").trim().toLowerCase()
    return normalizedFormats.has(format) && status !== "failed"
  })
  return ref || null
}

const getPreviewOutputId = (
  artifact: GeneratedArtifact,
  ref: ReturnType<typeof getArtifactPreviewRef>
) => {
  const outputId = ref?.fileId ?? ref?.id ?? artifact.serverId
  if (typeof outputId === "number") return String(outputId)
  if (typeof outputId === "string" && outputId.trim()) return outputId.trim()
  return null
}

const useArtifactPreviewObjectUrl = (
  artifact: GeneratedArtifact,
  formats: string[]
) => {
  const [previewUrl, setPreviewUrl] = React.useState<string | null>(null)
  const [isLoading, setIsLoading] = React.useState(false)
  const [hasError, setHasError] = React.useState(false)

  React.useEffect(() => {
    const ref = getArtifactPreviewRef(artifact, formats)
    const outputId = getPreviewOutputId(artifact, ref)
    const format = String(ref?.format || formats[0] || "").trim().toLowerCase()
    if (!outputId) {
      setPreviewUrl(null)
      setIsLoading(false)
      setHasError(false)
      return
    }

    let cancelled = false
    let objectUrl: string | null = null
    setIsLoading(true)
    setHasError(false)
    setPreviewUrl(null)

    tldwClient
      .downloadOutput(outputId, format || undefined)
      .then((blob) => {
        if (cancelled) return
        objectUrl = URL.createObjectURL(blob)
        setPreviewUrl(objectUrl)
      })
      .catch(() => {
        if (!cancelled) {
          setHasError(true)
        }
      })
      .finally(() => {
        if (!cancelled) {
          setIsLoading(false)
        }
      })

    return () => {
      cancelled = true
      if (objectUrl) {
        URL.revokeObjectURL(objectUrl)
      }
    }
  }, [artifact])

  return { previewUrl, isLoading, hasError }
}

export const VideoOverviewArtifactViewer: React.FC<{
  artifact: GeneratedArtifact
}> = ({ artifact }) => {
  const preview = useArtifactPreviewObjectUrl(artifact, ["mp4"])
  if (!preview.previewUrl) {
    if (preview.isLoading) {
      return (
        <div className="rounded border border-border bg-surface p-4 text-sm text-text-muted">
          Loading video preview...
        </div>
      )
    }
    return (
      <MarkdownPreview
        content={
          preview.hasError
            ? artifact.summary || artifact.previewText || "Unable to load video preview."
            : artifact.previewText || artifact.summary || ""
        }
        size="sm"
      />
    )
  }

  return (
    <div className="max-h-[70vh] overflow-y-auto">
      <video
        className="max-h-[62vh] w-full rounded border border-border bg-surface2"
        controls
        preload="metadata"
      >
        <source src={preview.previewUrl} type={artifact.contentType || "video/mp4"} />
        Your browser does not support the video element.
      </video>
    </div>
  )
}

export const InfographicArtifactViewer: React.FC<{
  artifact: GeneratedArtifact
}> = ({ artifact }) => {
  const preview = useArtifactPreviewObjectUrl(artifact, ["png"])
  if (!preview.previewUrl) {
    if (preview.isLoading) {
      return (
        <div className="rounded border border-border bg-surface p-4 text-sm text-text-muted">
          Loading infographic preview...
        </div>
      )
    }
    return (
      <MarkdownPreview
        content={
          preview.hasError
            ? artifact.summary || artifact.previewText || "Unable to load infographic preview."
            : artifact.previewText || artifact.summary || ""
        }
        size="sm"
      />
    )
  }

  return (
    <div className="max-h-[70vh] overflow-auto">
      <img
        src={preview.previewUrl}
        alt={artifact.title || "Infographic"}
        className="mx-auto max-h-[64vh] max-w-full rounded border border-border object-contain"
      />
    </div>
  )
}

export const ProposalDeepResearchVerificationViewer: React.FC<{
  proposalArtifact: GeneratedArtifact
  verificationArtifact: GeneratedArtifact
}> = ({ proposalArtifact, verificationArtifact }) => {
  const sections = React.useMemo(
    () =>
      buildProposalDeepResearchVerificationSections(
        proposalArtifact,
        verificationArtifact
      ),
    [proposalArtifact, verificationArtifact]
  )

  return (
    <div className="flex max-h-[70vh] flex-col gap-3 overflow-y-auto">
      <div className="rounded border border-border bg-surface2/40 p-3 text-xs text-text-muted">
        Deep Research verification is shown beside compatible proposal sections
        as imported run evidence. The original proposal content, source coverage,
        and review checklist are unchanged.
      </div>
      {sections.map((section, index) => {
        const showDetailedVerification =
          section.heading.trim().toLowerCase() === "source audit"

        return (
          <section
            key={`${section.heading}-${index}`}
            className="grid gap-3 rounded border border-border bg-surface p-3 md:grid-cols-[minmax(0,1fr)_minmax(16rem,20rem)]"
          >
            <div className="min-w-0">
              <h3 className="text-sm font-semibold text-text">
                {section.heading}
              </h3>
              {section.body ? (
                <MarkdownPreview
                  className="mt-2 text-text"
                  content={section.body}
                  size="sm"
                />
              ) : (
                <p className="mt-2 text-sm text-text-muted">No section body.</p>
              )}
            </div>
            {section.verification ? (
              <aside
                aria-label={`Deep Research verification for ${section.heading}`}
                className="rounded border border-primary/20 bg-primary/5 p-3 text-xs text-text"
              >
                <p className="font-semibold text-text">
                  Deep Research verification
                </p>
                <p className="mt-1 text-text-muted">
                  Run {section.verification.runId}
                </p>
                <div className="mt-2 flex flex-wrap gap-1.5">
                  <span className="rounded bg-success/10 px-2 py-0.5 text-success">
                    {section.verification.supportedClaimCount} supported
                  </span>
                  <span className="rounded bg-warning/10 px-2 py-0.5 text-warning">
                    {section.verification.unsupportedClaimCount} unsupported
                  </span>
                  <span className="rounded bg-error/10 px-2 py-0.5 text-error">
                    {section.verification.contradictionCount} contradiction
                    {section.verification.contradictionCount === 1 ? "" : "s"}
                  </span>
                </div>
                {showDetailedVerification &&
                  section.verification.sourceTrustCount > 0 && (
                    <p className="mt-2 text-text-muted">
                      Source trust entries:{" "}
                      {section.verification.sourceTrustCount}
                    </p>
                  )}
                {showDetailedVerification &&
                  section.verification.unresolvedQuestions.length > 0 && (
                    <div className="mt-2">
                      <p className="font-medium text-text">
                        Unresolved questions
                      </p>
                      <ul className="mt-1 list-disc space-y-1 pl-4 text-text-muted">
                        {section.verification.unresolvedQuestions
                          .slice(0, MAX_DISPLAYED_UNRESOLVED_QUESTIONS)
                          .map((question, questionIndex) => (
                            <li key={`${question}-${questionIndex}`}>
                              {question}
                            </li>
                          ))}
                      </ul>
                    </div>
                  )}
              </aside>
            ) : (
              <div className="hidden md:block" aria-hidden="true" />
            )}
          </section>
        )
      })}
    </div>
  )
}

export const FlashcardArtifactEditor: React.FC<{
  cards: FlashcardDraft[]
  onSave: (cards: FlashcardDraft[]) => void | Promise<void>
}> = ({ cards, onSave }) => {
  const { t } = useTranslation(["playground", "common"])
  const [messageApi, messageContextHolder] = message.useMessage()
  const [draftCards, setDraftCards] = useState<FlashcardDraft[]>(cards)
  const [saving, setSaving] = useState(false)
  const savingRef = React.useRef(false)
  const removalUndo = useEditorRemovalUndo(messageApi)
  const [saveError, setSaveError] = useState<string | null>(null)

  const updateCard = (
    index: number,
    patch: Partial<FlashcardDraft>
  ) => {
    setDraftCards((previous) =>
      previous.map((card, cardIndex) =>
        cardIndex === index ? { ...card, ...patch } : card
      )
    )
  }

  const removeCard = React.useCallback(
    (index: number) => {
      const removedCard = draftCards[index]
      if (!removedCard) return
      const nextCards = draftCards.filter(
        (_card, cardIndex) => cardIndex !== index
      )
      const undoHandle = scheduleWorkspaceUndoAction({
        apply: () => {
          setDraftCards(nextCards)
        },
        undo: () => {
          setDraftCards((previous) => {
            const restored = [...previous]
            const insertionIndex = Math.max(0, Math.min(index, restored.length))
            restored.splice(insertionIndex, 0, removedCard)
            return restored
          })
        }
      })

      const undoMessageKey = `workspace-flashcard-remove-undo-${undoHandle.id}`
      removalUndo.remember(undoHandle.id, undoMessageKey)
      const maybeOpen = (
        messageApi as { open?: (config: unknown) => void }
      ).open
      const removeContent = t(
        "playground:studio.flashcardRemoved",
        "Flashcard removed."
      )
      const messageConfig = {
        key: undoMessageKey,
        type: "warning",
        duration: WORKSPACE_UNDO_WINDOW_MS / 1000,
        content: renderWorkspaceMessageActionContent(
          removeContent,
          <Button
            size="small"
            type="link"
            onClick={() => {
              if (undoWorkspaceAction(undoHandle.id)) {
                messageApi.success(
                  t(
                    "playground:studio.flashcardRestored",
                    "Flashcard restored"
                  )
                )
              }
              messageApi.destroy(undoMessageKey)
            }}
          >
            {t("common:undo.action", "Undo")}
          </Button>
        )
      }

      if (typeof maybeOpen === "function") {
        maybeOpen(messageConfig)
      } else {
      const maybeWarning = (
        messageApi as { warning?: (content: string) => void }
      ).warning
      if (typeof maybeWarning === "function") {
          maybeWarning(removeContent)
      }
      }
    },
    [draftCards, messageApi, removalUndo, t]
  )

  return (
    <fieldset disabled={saving} className="flex min-w-0 max-h-[70vh] flex-col gap-3 border-0 p-0">
      {messageContextHolder}
      {saveError && <p role="alert" className="text-danger">{saveError}</p>}
      <div className="flex items-center justify-between">
        <p className="text-xs text-text-muted">
          Edit generated flashcards before reusing them.
        </p>
        <Button
          size="small"
          icon={<Plus className="h-3.5 w-3.5" />}
          onClick={() =>
            setDraftCards((previous) => [...previous, { front: "", back: "" }])
          }
        >
          Add card
        </Button>
      </div>

      <div className="max-h-[54vh] space-y-3 overflow-y-auto pr-1">
        {draftCards.map((card, index) => (
          <div key={`flashcard-${index}`} className="rounded border border-border bg-surface2/30 p-3">
            <div className="mb-2 flex items-center justify-between">
              <span className="text-xs font-medium text-text-muted">Card {index + 1}</span>
              <Button danger size="small" onClick={() => removeCard(index)}>
                Remove
              </Button>
            </div>
            <Input.TextArea
              aria-label={`Flashcard front ${index + 1}`}
              value={card.front}
              onChange={(event) => updateCard(index, { front: event.target.value })}
              rows={2}
              placeholder="Front (question or term)"
              className="mb-2"
            />
            <Input.TextArea
              aria-label={`Flashcard back ${index + 1}`}
              value={card.back}
              onChange={(event) => updateCard(index, { back: event.target.value })}
              rows={3}
              placeholder="Back (answer or definition)"
            />
          </div>
        ))}
      </div>

      <div className="flex justify-end">
        <Button
          type="primary"
          icon={<Save className="h-3.5 w-3.5" />}
          loading={saving}
          aria-label="Save changes"
          onClick={async () => {
            if (savingRef.current) return
            savingRef.current = true
            setSaving(true)
            setSaveError(null)
            try {
              removalUndo.finalize()
              await onSave(
              draftCards.filter(
                (card) => card.front.trim().length > 0 && card.back.trim().length > 0
              )
            )
            } catch (error) {
              setSaveError(error instanceof Error ? error.message :
                t("playground:studio.outputEditSaveFailed", "Could not save. Your edits are kept."))
            } finally {
              savingRef.current = false
              setSaving(false)
            }
          }}
        >
          Save changes
        </Button>
      </div>
    </fieldset>
  )
}

export const QuizArtifactEditor: React.FC<{
  questions: QuizQuestionDraft[]
  onSave: (questions: QuizQuestionDraft[]) => void | Promise<void>
}> = ({ questions, onSave }) => {
  const { t } = useTranslation(["playground", "common"])
  const [messageApi, messageContextHolder] = message.useMessage()
  const [draftQuestions, setDraftQuestions] = useState<QuizQuestionDraft[]>(questions)
  const [saving, setSaving] = useState(false)
  const savingRef = React.useRef(false)
  const removalUndo = useEditorRemovalUndo(messageApi)
  const [saveError, setSaveError] = useState<string | null>(null)

  const updateQuestion = (
    index: number,
    patch: Partial<QuizQuestionDraft>
  ) => {
    setDraftQuestions((previous) =>
      previous.map((question, questionIndex) =>
        questionIndex === index ? { ...question, ...patch } : question
      )
    )
  }

  const removeQuestion = React.useCallback(
    (index: number) => {
      const removedQuestion = draftQuestions[index]
      if (!removedQuestion) return
      const nextQuestions = draftQuestions.filter(
        (_question, questionIndex) => questionIndex !== index
      )
      const undoHandle = scheduleWorkspaceUndoAction({
        apply: () => {
          setDraftQuestions(nextQuestions)
        },
        undo: () => {
          setDraftQuestions((previous) => {
            const restored = [...previous]
            const insertionIndex = Math.max(0, Math.min(index, restored.length))
            restored.splice(insertionIndex, 0, removedQuestion)
            return restored
          })
        }
      })

      const undoMessageKey = `workspace-quiz-remove-undo-${undoHandle.id}`
      removalUndo.remember(undoHandle.id, undoMessageKey)
      const maybeOpen = (
        messageApi as { open?: (config: unknown) => void }
      ).open
      const removeContent = t(
        "playground:studio.quizQuestionRemoved",
        "Question removed."
      )
      const messageConfig = {
        key: undoMessageKey,
        type: "warning",
        duration: WORKSPACE_UNDO_WINDOW_MS / 1000,
        content: renderWorkspaceMessageActionContent(
          removeContent,
          <Button
            size="small"
            type="link"
            onClick={() => {
              if (undoWorkspaceAction(undoHandle.id)) {
                messageApi.success(
                  t(
                    "playground:studio.quizQuestionRestored",
                    "Question restored"
                  )
                )
              }
              messageApi.destroy(undoMessageKey)
            }}
          >
            {t("common:undo.action", "Undo")}
          </Button>
        )
      }

      if (typeof maybeOpen === "function") {
        maybeOpen(messageConfig)
      } else {
        const maybeWarning = (
          messageApi as { warning?: (content: string) => void }
        ).warning
        if (typeof maybeWarning === "function") {
          maybeWarning(removeContent)
        }
      }
    },
    [draftQuestions, messageApi, removalUndo, t]
  )

  return (
    <fieldset disabled={saving} className="flex min-w-0 max-h-[70vh] flex-col gap-3 border-0 p-0">
      {messageContextHolder}
      {saveError && <p role="alert" className="text-danger">{saveError}</p>}
      <div className="flex items-center justify-between">
        <p className="text-xs text-text-muted">
          Edit generated quiz questions and answers.
        </p>
        <Button
          size="small"
          icon={<Plus className="h-3.5 w-3.5" />}
          onClick={() =>
            setDraftQuestions((previous) => [
              ...previous,
              { question: "", options: [], answer: "", explanation: "" }
            ])
          }
        >
          Add question
        </Button>
      </div>

      <div className="max-h-[54vh] space-y-3 overflow-y-auto pr-1">
        {draftQuestions.map((question, index) => (
          <div key={`quiz-${index}`} className="rounded border border-border bg-surface2/30 p-3">
            <div className="mb-2 flex items-center justify-between">
              <span className="text-xs font-medium text-text-muted">
                Question {index + 1}
              </span>
              <Button danger size="small" onClick={() => removeQuestion(index)}>
                Remove
              </Button>
            </div>
            <Input.TextArea
              aria-label={`Question prompt ${index + 1}`}
              value={question.question}
              onChange={(event) =>
                updateQuestion(index, { question: event.target.value })
              }
              rows={2}
              placeholder="Question prompt"
              className="mb-2"
            />
            <Input.TextArea
              aria-label={`Question options ${index + 1}`}
              value={question.options.join("\n")}
              onChange={(event) =>
                updateQuestion(index, {
                  options: event.target.value
                    .split("\n")
                    .map((option) => option.trim())
                    .filter(Boolean)
                })
              }
              rows={3}
              placeholder="Options (one per line)"
              className="mb-2"
            />
            <Input
              aria-label={`Correct answer ${index + 1}`}
              value={question.answer}
              onChange={(event) =>
                updateQuestion(index, { answer: event.target.value })
              }
              placeholder="Correct answer"
              className="mb-2"
            />
            <Input.TextArea
              aria-label={`Question explanation ${index + 1}`}
              value={question.explanation || ""}
              onChange={(event) =>
                updateQuestion(index, { explanation: event.target.value })
              }
              rows={2}
              placeholder="Explanation (optional)"
            />
          </div>
        ))}
      </div>

      <div className="flex justify-end">
        <Button
          type="primary"
          icon={<Save className="h-3.5 w-3.5" />}
          loading={saving}
          aria-label="Save changes"
          onClick={async () => {
            if (savingRef.current) return
            savingRef.current = true
            setSaving(true)
            setSaveError(null)
            try {
              removalUndo.finalize()
              await onSave(
              draftQuestions.filter(
                (question) =>
                  question.question.trim().length > 0 &&
                  question.answer.trim().length > 0
              )
            )
            } catch (error) {
              setSaveError(error instanceof Error ? error.message :
                t("playground:studio.outputEditSaveFailed", "Could not save. Your edits are kept."))
            } finally {
              savingRef.current = false
              setSaving(false)
            }
          }}
        >
          Save changes
        </Button>
      </div>
    </fieldset>
  )
}
