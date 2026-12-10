import type { ServicePromptSnapshot } from "@/services/service-prompts"
import { Button, Card, Form, Input, Select, Space, Typography } from "antd"
import { useQueryClient } from "@tanstack/react-query"
import React from "react"
import { useTranslation } from "react-i18next"

import { Alert, type AlertVariant } from "@/components/ui/primitives"
import { useAntdMessage } from "@/hooks/useAntdMessage"
import { useUndoNotification } from "@/hooks/useUndoNotification"
import { UndoOutcomeError } from "@/utils/server-error-message"
import { processInChunks } from "@/utils/chunk-processing"
import {
  deleteFlashcard,
  getFlashcard,
  type DeckReviewPromptSide,
  type Deck,
  type FlashcardCreate
} from "@/services/flashcards"
import { uploadFlashcardAsset } from "@/services/flashcard-assets"
import {
  useCreateDeckMutation,
  useCreateFlashcardsBulkMutation,
  useDecksQuery
} from "../hooks"
import { useDeckSchedulerDraft } from "../hooks/useDeckSchedulerDraft"
import { NewDeckConfigurationFields } from "../components/NewDeckConfigurationFields"
import { formatSchedulerSummary } from "../utils/scheduler-settings"
import {
  generateImageOcclusionAssets,
  type ImageOcclusionMaskMode
} from "../utils/image-occlusion-canvas"
import { ImageOcclusionPanel, type ImageOcclusionRegion } from "./ImageOcclusionPanel"

const { Text } = Typography

const OCCLUSION_UNDO_SECONDS = 30
const OCCLUSION_UNDO_CHUNK_SIZE = 50
const IMAGE_OCCLUSION_SYSTEM_TAG = "image-occlusion"
const MAX_OCCLUSION_REGIONS = 25
const NEW_DECK_OPTION_VALUE = "__new__" as const
type DeckSelectionValue = number | typeof NEW_DECK_OPTION_VALUE | null | undefined

type TransferActionStatus = "success" | "warning" | "error"
type InlineAlertState = {
  message: string
  variant: Extract<AlertVariant, "warning" | "error">
}

interface ImageOcclusionTransferPanelProps {
  generationScope?: ServicePromptSnapshot | null
  onTransferAction?: (summary: {
    area: "occlusion"
    status: TransferActionStatus
    message: string
  }) => void
}

interface ImageOcclusionDraft {
  id: string
  front: string
  back: string
  notes: string
  tags: string[]
  source_ref_type: "manual"
  source_ref_id: string
}

interface ImageOcclusionPanelState {
  sourceFile: File | null
  sourceUrl: string | null
  regions: ImageOcclusionRegion[]
  selectedRegionId: string | null
}

const parseTagInput = (value: string): string[] => {
  const seen = new Set<string>()
  const tags: string[] = []
  value
    .split(",")
    .map((tag) => tag.trim())
    .filter((tag) => tag.length > 0)
    .forEach((tag) => {
      const normalized = tag.toLowerCase()
      if (seen.has(normalized)) return
      seen.add(normalized)
      tags.push(tag)
    })
  return tags
}

const appendSystemTag = (tags: string[], systemTag: string): string[] => {
  const seen = new Set<string>()
  const combined: string[] = []
  ;[...tags, systemTag].forEach((tag) => {
    const normalized = String(tag || "").trim()
    if (!normalized) return
    const key = normalized.toLowerCase()
    if (seen.has(key)) return
    seen.add(key)
    combined.push(normalized)
  })
  return combined
}

const toUploadFile = (blob: Blob, filename: string): File =>
  new File([blob], filename, {
    type: blob.type || "application/octet-stream"
  })

const toOcclusionNotes = (
  sourceReference: string,
  region: Pick<ImageOcclusionRegion, "x" | "y" | "width" | "height" | "label">
): string =>
  [
    "[image-occlusion]",
    `source=${sourceReference}`,
    `region=${region.x.toFixed(4)},${region.y.toFixed(4)},${region.width.toFixed(4)},${region.height.toFixed(4)}`,
    `label=${region.label.trim()}`
  ].join("\n")

const normalizeCreatedItems = (value: unknown): Array<{ uuid: string }> => {
  if (!Array.isArray(value)) return []
  return value
    .map((entry) => {
      if (!entry || typeof entry !== "object") return null
      const uuid = (entry as Record<string, unknown>).uuid
      if (typeof uuid !== "string" || uuid.trim().length === 0) {
        return null
      }
      return { uuid }
    })
    .filter((entry): entry is { uuid: string } => entry !== null)
}

export const ImageOcclusionTransferPanel: React.FC<ImageOcclusionTransferPanelProps> = ({
  generationScope,
  onTransferAction
}) => {
  const { t } = useTranslation(["option", "common"])
  const message = useAntdMessage()
  const { showUndoNotification } = useUndoNotification()
  const queryClient = useQueryClient()
  const decksQuery = useDecksQuery(generationScope === undefined ? undefined : { scope: generationScope })
  const createDeckMutation = useCreateDeckMutation()
  const createBulkMutation = useCreateFlashcardsBulkMutation()
  const [createdDeck, setCreatedDeck] = React.useState<{ scope: typeof generationScope; deck: Deck; listUpdatedAt: number } | null>(null)
  const decks = React.useMemo(() => {
    const listed = decksQuery.data || []
    const created = createdDeck && createdDeck.scope === generationScope && createdDeck.listUpdatedAt === decksQuery.dataUpdatedAt ? createdDeck.deck : null
    return created && !listed.some(deck => deck.id === created.id) ? [...listed, created] : listed
  }, [decksQuery.data, decksQuery.dataUpdatedAt, createdDeck, generationScope])
  const deckListReady = generationScope === undefined
    ? !decksQuery.isLoading && !decksQuery.isError
    : decksQuery.isSuccess

  // The create acknowledgment bridges only the current list revision. A later
  // successful catalogue is authoritative, including an empty one.
  const latestListUpdatedAt = React.useRef(decksQuery.dataUpdatedAt)
  latestListUpdatedAt.current = decksQuery.dataUpdatedAt
  const mounted = React.useRef(false)
  const currentScope = React.useRef(generationScope)
  currentScope.current = generationScope
  React.useEffect(() => {
    mounted.current = true
    return () => { mounted.current = false }
  }, [])
  const isCurrentScope = React.useCallback(() => mounted.current && currentScope.current === generationScope && generationScope !== null && !generationScope?.scopeSignal.aborted, [generationScope])
  const assertCurrentScope = React.useCallback(() => {
    if (!isCurrentScope()) throw new DOMException("The source account changed.", "AbortError")
  }, [isCurrentScope])
  const requestOptions = React.useMemo(() => generationScope ? {
    requestScope: generationScope.requestScope,
    signal: generationScope.scopeSignal
  } : undefined, [generationScope])

  const [panelState, setPanelState] = React.useState<ImageOcclusionPanelState>({
    sourceFile: null,
    sourceUrl: null,
    regions: [],
    selectedRegionId: null
  })
  const [targetDeckId, setTargetDeckId] = React.useState<DeckSelectionValue>(undefined)
  const [newDeckName, setNewDeckName] = React.useState(() =>
    t("option:flashcards.occlusionDeckName", {
      defaultValue: "Image Occlusion"
    })
  )
  const [reviewPromptSide, setReviewPromptSide] = React.useState<DeckReviewPromptSide>("front")
  const [maskMode, setMaskMode] = React.useState<ImageOcclusionMaskMode>("hide_one_guess_one")
  const [tagsInput, setTagsInput] = React.useState("")
  const [draftTagTextById, setDraftTagTextById] = React.useState<Record<string, string>>({})
  const [drafts, setDrafts] = React.useState<ImageOcclusionDraft[]>([])
  const [inlineAlert, setInlineAlert] = React.useState<InlineAlertState | null>(null)
  const [isGenerating, setIsGenerating] = React.useState(false)
  const [isSaving, setIsSaving] = React.useState(false)
  const schedulerDraft = useDeckSchedulerDraft()
  const selectedDeck = React.useMemo(
    () => (typeof targetDeckId === "number" ? decks.find((deck) => deck.id === targetDeckId) ?? null : null),
    [decks, targetDeckId]
  )
  const deckOptions = React.useMemo(
    () => [
      ...decks.map((deck: Deck) => ({
        label: deck.name,
        value: deck.id
      })),
      {
        label: t("option:flashcards.createNewDeck", {
          defaultValue: "Create new deck"
        }),
        value: NEW_DECK_OPTION_VALUE
      }
    ],
    [decks, t]
  )

  React.useEffect(() => {
    if (!deckListReady || targetDeckId === NEW_DECK_OPTION_VALUE) return
    if (typeof targetDeckId === "number" && decks.some(deck => deck.id === targetDeckId)) return
    if (decks.length > 0) {
      setTargetDeckId(decks[0].id)
      return
    }
    setTargetDeckId(NEW_DECK_OPTION_VALUE)
  }, [deckListReady, decks, targetDeckId])

  const resolveTargetDeckId = React.useCallback(async (): Promise<number> => {
    assertCurrentScope()
    if (!deckListReady) throw new Error("Wait for the current account's decks to load before saving.")
    if (typeof targetDeckId === "number") {
      if (decks.some(deck => deck.id === targetDeckId)) return targetDeckId
      throw new Error("Choose a deck from the current account before saving.")
    }
    if (targetDeckId === undefined && decks.length > 0) return decks[0].id
    if (targetDeckId === NEW_DECK_OPTION_VALUE || (targetDeckId == null && decks.length === 0)) {
      const name = newDeckName.trim()
      if (!name) {
        throw new Error(
          t("option:flashcards.newDeckNameRequired", {
            defaultValue: "Enter a deck name."
          })
        )
      }
      const schedulerSettings = schedulerDraft.getValidatedSettings()
      if (!schedulerSettings) {
        throw new Error(
          t("option:flashcards.schedulerDraftInvalid", {
            defaultValue: "Draft has validation errors."
          })
        )
      }
      const createdDeck = await createDeckMutation.mutateAsync({
        ...(requestOptions ? { requestOptions } : {}),
        name,
        review_prompt_side: reviewPromptSide,
        scheduler_type: schedulerSettings.scheduler_type,
        scheduler_settings: schedulerSettings.scheduler_settings
      })
      assertCurrentScope()
      setCreatedDeck({ scope: generationScope, deck: createdDeck, listUpdatedAt: latestListUpdatedAt.current })
      setTargetDeckId(createdDeck.id)
      return createdDeck.id
    }
    if (targetDeckId == null && decks.length > 0) return decks[0].id
    throw new Error(
      t("option:flashcards.newDeckNameRequired", {
        defaultValue: "Enter a deck name."
      })
    )
  }, [assertCurrentScope, generationScope, deckListReady, requestOptions, createDeckMutation, decks, newDeckName, reviewPromptSide, schedulerDraft, t, targetDeckId])

  const updateDraft = React.useCallback((id: string, patch: Partial<ImageOcclusionDraft>) => {
    setDrafts((current) =>
      current.map((draft) => (draft.id === id ? { ...draft, ...patch } : draft))
    )
  }, [])

  const removeDraft = React.useCallback((id: string) => {
    setDrafts((current) => current.filter((draft) => draft.id !== id))
  }, [])

  const handleGenerateDrafts = React.useCallback(async () => {
    if (!isCurrentScope()) return
    const sourceFile = panelState.sourceFile
    const regions = panelState.regions

    if (!sourceFile) {
      const warningCopy = t("option:flashcards.occlusionMissingSource", {
        defaultValue: "Select a source image before generating drafts."
      })
      setInlineAlert({ message: warningCopy, variant: "warning" })
      message.warning(warningCopy)
      return
    }
    if (regions.length === 0) {
      const warningCopy = t("option:flashcards.occlusionMissingRegions", {
        defaultValue: "Draw at least one region before generating drafts."
      })
      setInlineAlert({ message: warningCopy, variant: "warning" })
      message.warning(warningCopy)
      return
    }
    if (regions.length > MAX_OCCLUSION_REGIONS) {
      const warningCopy = t("option:flashcards.occlusionTooManyRegions", {
        defaultValue: "Limit each generation run to {{count}} regions or fewer.",
        count: MAX_OCCLUSION_REGIONS
      })
      setInlineAlert({ message: warningCopy, variant: "warning" })
      message.warning(warningCopy)
      return
    }

    const unlabeled = regions.filter((region) => region.label.trim().length === 0)
    if (unlabeled.length > 0) {
      const warningCopy = t("option:flashcards.occlusionMissingLabels", {
        defaultValue: "Every region needs an answer label before you generate drafts."
      })
      setInlineAlert({ message: warningCopy, variant: "warning" })
      message.warning(warningCopy)
      return
    }

    setIsGenerating(true)
    setInlineAlert(null)

    try {
      assertCurrentScope()
      const assets =
        maskMode === "hide_one_guess_one"
          ? await generateImageOcclusionAssets(sourceFile, regions)
          : await generateImageOcclusionAssets(sourceFile, regions, { maskMode })
      assertCurrentScope()
      const batchTags = appendSystemTag(parseTagInput(tagsInput), IMAGE_OCCLUSION_SYSTEM_TAG)

      const sourceAsset = await uploadFlashcardAsset(
        toUploadFile(assets.source.blob, "image-occlusion-source.webp"), requestOptions
      )

      assertCurrentScope()
      const nextDrafts: ImageOcclusionDraft[] = []
      for (const [index, generatedRegion] of assets.regions.entries()) {
        const region = regions.find((item) => item.id === generatedRegion.regionId)
        if (!region) continue
        const promptAsset = await uploadFlashcardAsset(
          toUploadFile(generatedRegion.promptBlob, `image-occlusion-prompt-${index + 1}.webp`), requestOptions
        )
        assertCurrentScope()
        const answerAsset = await uploadFlashcardAsset(
          toUploadFile(generatedRegion.answerBlob, `image-occlusion-answer-${index + 1}.webp`), requestOptions
        )

        assertCurrentScope()
        nextDrafts.push({
          id: `occlusion-${generatedRegion.regionId}`,
          front: `Identify the occluded region.\n\n${promptAsset.markdown_snippet}`,
          back: `${region.label.trim()}\n\n${answerAsset.markdown_snippet}`,
          notes: toOcclusionNotes(sourceAsset.reference, region),
          tags: batchTags,
          source_ref_type: "manual",
          source_ref_id: `image-occlusion:${sourceAsset.asset_uuid}:${index}`
        })
      }

      setDrafts(nextDrafts)
      setDraftTagTextById(
        Object.fromEntries(nextDrafts.map((draft) => [draft.id, draft.tags.join(", ")]))
      )
      const successCopy = t("option:flashcards.occlusionDraftsReady", {
        defaultValue: "Prepared {{count}} image occlusion drafts.",
        count: nextDrafts.length
      })
      message.success(successCopy)
      onTransferAction?.({
        area: "occlusion",
        status: "success",
        message: successCopy
      })
    } catch (generationError: unknown) {
      if (!isCurrentScope()) return
      const errorMessage =
        generationError instanceof Error
          ? generationError.message
          : t("option:flashcards.occlusionGenerationFailed", {
              defaultValue: "Image occlusion generation failed."
            })
      setInlineAlert({ message: errorMessage, variant: "error" })
      message.error(errorMessage)
      onTransferAction?.({
        area: "occlusion",
        status: "error",
        message: errorMessage
      })
    } finally {
      if (isCurrentScope()) setIsGenerating(false)
    }
  }, [assertCurrentScope, isCurrentScope, maskMode, requestOptions, message, onTransferAction, panelState, t, tagsInput])

  const handleSaveDrafts = React.useCallback(async () => {
    if (!isCurrentScope()) return
    const validDrafts = drafts.filter((draft) => draft.front.trim() && draft.back.trim())
    if (validDrafts.length === 0) {
      message.warning(
        t("option:flashcards.occlusionNoDraftsToSave", {
          defaultValue: "Generate at least one valid draft before saving."
        })
      )
      return
    }

    setIsSaving(true)
    setInlineAlert(null)
    try {
      const deckId = await resolveTargetDeckId()
      assertCurrentScope()
      const payload: FlashcardCreate[] = validDrafts.map((draft) => ({
        deck_id: deckId,
        front: draft.front.trim(),
        back: draft.back.trim(),
        notes: draft.notes || undefined,
        extra: undefined,
        tags: draft.tags,
        model_type: "basic",
        reverse: false,
        is_cloze: false,
        source_ref_type: draft.source_ref_type,
        source_ref_id: draft.source_ref_id
      }))

      const created = await createBulkMutation.mutateAsync(requestOptions ? { cards: payload, requestOptions } : payload)
      assertCurrentScope()
      const createdItems = normalizeCreatedItems(created.items)

      if (createdItems.length === 0) {
        const warningCopy = t("option:flashcards.occlusionSaveZeroCreated", {
          defaultValue:
            "No image occlusion cards were saved. Details are unavailable; review the drafts and retry."
        })
        setInlineAlert({ message: warningCopy, variant: "warning" })
        message.warning(warningCopy)
        onTransferAction?.({
          area: "occlusion",
          status: "warning",
          message: warningCopy
        })
        return
      }

      setDrafts([])

      const successCopy = t("option:flashcards.occlusionSaveSuccess", {
        defaultValue: "Saved {{count}} image occlusion cards.",
        count: createdItems.length
      })
      message.success(successCopy)
      onTransferAction?.({
        area: "occlusion",
        status: "success",
        message: successCopy
      })

      if (createdItems.length > 0) {
        showUndoNotification({
          title: t("option:flashcards.occlusionUndoTitle", {
            defaultValue: "Image occlusion saved"
          }),
          description: t("option:flashcards.importUndoHint", {
            defaultValue: "Undo within {{seconds}}s to remove {{count}} imported cards.",
            seconds: OCCLUSION_UNDO_SECONDS,
            count: createdItems.length
          }),
          duration: OCCLUSION_UNDO_SECONDS,
          onUndo: async () => {
            assertCurrentScope()
            let failedRollbacks = 0
            await processInChunks(createdItems, OCCLUSION_UNDO_CHUNK_SIZE, async (chunk) => {
              const results = await Promise.allSettled(
                chunk.map(async (item) => {
                  assertCurrentScope()
                  const latest = await getFlashcard(item.uuid, requestOptions)
                  assertCurrentScope()
                  await deleteFlashcard(item.uuid, latest.version, requestOptions)
                  assertCurrentScope()
                })
              )
              failedRollbacks += results.filter((result) => result.status === "rejected").length
            })
            assertCurrentScope()
            await queryClient.invalidateQueries({
              predicate: (query) =>
                Array.isArray(query.queryKey) &&
                typeof query.queryKey[0] === "string" &&
                query.queryKey[0].startsWith("flashcards:")
            })
            assertCurrentScope()
            if (failedRollbacks > 0) {
              throw new UndoOutcomeError(
                t("option:flashcards.importUndoPartialFailure", {
                  defaultValue: "Some imported cards could not be rolled back."
                }),
                failedRollbacks < createdItems.length
              )
            }
          }
        })
      }
    } catch (saveError: unknown) {
      if (!isCurrentScope()) return
      const errorMessage =
        saveError instanceof Error
          ? saveError.message
          : t("option:flashcards.occlusionSaveFailed", {
              defaultValue: "Saving image occlusion cards failed."
            })
      setInlineAlert({ message: errorMessage, variant: "error" })
      message.error(errorMessage)
      onTransferAction?.({
        area: "occlusion",
        status: "error",
        message: errorMessage
      })
    } finally {
      if (isCurrentScope()) setIsSaving(false)
    }
  }, [
    assertCurrentScope,
    isCurrentScope,
    requestOptions,
    createBulkMutation,
    drafts,
    message,
    onTransferAction,
    queryClient,
    resolveTargetDeckId,
    showUndoNotification,
    t
  ])

  return (
    <div className="flex flex-col gap-3">
      <Text type="secondary">
        {t("option:flashcards.occlusionTransferHelp", {
          defaultValue:
            "Upload one image, draw labeled rectangular occlusions, generate drafts, then save them in bulk."
        })}
      </Text>

      <div className="grid grid-cols-1 gap-2 md:grid-cols-2">
        <Form.Item
          label={t("option:flashcards.deck", { defaultValue: "Deck" })}
          className="!mb-2"
        >
          <Select
            allowClear
            value={targetDeckId ?? undefined}
            onChange={(value) => setTargetDeckId((value as DeckSelectionValue) ?? null)}
            data-testid="flashcards-occlusion-deck"
            options={deckOptions}
          />
        </Form.Item>
        {targetDeckId === NEW_DECK_OPTION_VALUE ? (
          <NewDeckConfigurationFields
            deckName={newDeckName}
            onDeckNameChange={setNewDeckName}
            reviewPromptSide={reviewPromptSide}
            onReviewPromptSideChange={setReviewPromptSide}
            schedulerDraft={schedulerDraft}
            nameTestId="flashcards-occlusion-new-deck-name"
          />
        ) : selectedDeck?.scheduler_settings ? (
          <Text
            type="secondary"
            className="block text-xs -mt-2 mb-2"
            data-testid="flashcards-occlusion-selected-deck-summary"
          >
            {formatSchedulerSummary(selectedDeck.scheduler_type, selectedDeck.scheduler_settings)}
          </Text>
        ) : null}
        <Form.Item
          label={t("option:flashcards.occlusionMaskMode", { defaultValue: "Mask mode" })}
          className="!mb-2"
        >
          <Select<ImageOcclusionMaskMode>
            value={maskMode}
            onChange={setMaskMode}
            data-testid="flashcards-occlusion-mask-mode"
            options={[
              {
                value: "hide_one_guess_one",
                label: t("option:flashcards.occlusionMaskHideOne", {
                  defaultValue: "Hide One, Guess One"
                })
              },
              {
                value: "hide_all_guess_one",
                label: t("option:flashcards.occlusionMaskHideAll", {
                  defaultValue: "Hide All, Guess One"
                })
              }
            ]}
          />
        </Form.Item>
        <Form.Item
          label={t("option:flashcards.tags", { defaultValue: "Tags" })}
          className="!mb-2"
        >
          <Input
            value={tagsInput}
            onChange={(event) => setTagsInput(event.target.value)}
            data-testid="flashcards-occlusion-tags"
            placeholder={t("option:flashcards.tagsPlaceholder", {
              defaultValue: "tag-1, tag-2"
            })}
          />
        </Form.Item>
      </div>

      <ImageOcclusionPanel onChange={setPanelState} hideHelpText />

      {inlineAlert && (
        <Alert variant={inlineAlert.variant}>{inlineAlert.message}</Alert>
      )}

      <Button
        type="primary"
        onClick={handleGenerateDrafts}
        disabled={generationScope === null || Boolean(generationScope?.scopeSignal.aborted)}
        loading={isGenerating}
        data-testid="flashcards-occlusion-generate-button"
      >
        {t("option:flashcards.occlusionGenerateButton", {
          defaultValue: "Generate occlusion drafts"
        })}
      </Button>

      {drafts.length > 0 && (
        <div className="space-y-2">
          <Text strong>
            {t("option:flashcards.occlusionDraftsTitle", {
              defaultValue: "Generated occlusion drafts"
            })}
          </Text>
          {drafts.map((draft, index) => (
            <Card
              key={draft.id}
              size="small"
              title={t("option:flashcards.occlusionDraftTitle", {
                defaultValue: "Occlusion {{index}}",
                index: index + 1
              })}
              extra={
                <Button
                  type="text"
                  danger
                  size="small"
                  onClick={() => removeDraft(draft.id)}
                >
                  {t("common:remove", { defaultValue: "Remove" })}
                </Button>
              }
            >
              <Space orientation="vertical" className="w-full">
                <label className="block text-xs font-medium text-text-muted">
                  {t("option:flashcards.front", { defaultValue: "Front" })}
                  <Input.TextArea
                    className="mt-1"
                    rows={3}
                    value={draft.front}
                    data-testid={`flashcards-occlusion-draft-front-${draft.id}`}
                    onChange={(event) => updateDraft(draft.id, { front: event.target.value })}
                  />
                </label>
                <label className="block text-xs font-medium text-text-muted">
                  {t("option:flashcards.back", { defaultValue: "Back" })}
                  <Input.TextArea
                    className="mt-1"
                    rows={3}
                    value={draft.back}
                    data-testid={`flashcards-occlusion-draft-back-${draft.id}`}
                    onChange={(event) => updateDraft(draft.id, { back: event.target.value })}
                  />
                </label>
                <label className="block text-xs font-medium text-text-muted">
                  {t("option:flashcards.tags", { defaultValue: "Tags" })}
                  <Input
                    className="mt-1"
                    value={draftTagTextById[draft.id] ?? draft.tags.join(", ")}
                    onChange={(event) => {
                      const rawText = event.target.value
                      setDraftTagTextById((prev) => ({ ...prev, [draft.id]: rawText }))
                      updateDraft(draft.id, {
                        tags: appendSystemTag(
                          parseTagInput(rawText),
                          IMAGE_OCCLUSION_SYSTEM_TAG
                        )
                      })
                    }}
                  />
                </label>
              </Space>
            </Card>
          ))}
          <Button
            type="primary"
            onClick={handleSaveDrafts}
            loading={isSaving || createBulkMutation.isPending || createDeckMutation.isPending}
            data-testid="flashcards-occlusion-save-button"
          >
            {t("option:flashcards.occlusionSaveButton", {
              defaultValue: "Save occlusion cards"
            })}
          </Button>
        </div>
      )}
    </div>
  )
}

export default ImageOcclusionTransferPanel
