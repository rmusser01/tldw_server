import React from "react"
import { useTranslation } from "react-i18next"
import { z } from "zod"
import { useHistorySelectionContext } from "@/hooks/chat/useHistorySelection"
import { isSavedRoleplayConversation } from "@/hooks/chat/roleplay-resume-source"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { useStoreMessageOption } from "@/store/option"
import { isViewingNonLatestHistoryTip } from "@/utils/history-selection"

// Only a saved-lore preview can attest to the captured revisions. A generic
// preview or a matching row count cannot rule out a concurrent edit.
const savedPreview = z.object({
  chat_id: z.string(),
  character_id: z.number().int().positive(),
  message_count: z.number().int().nonnegative(),
  saved_native_lore_fences: z.object({
    conversation: z.string().min(1),
    history: z.string().min(1),
    settings: z.string().min(1)
  }),
  sections: z.tuple([
    z.object({
      name: z.literal("lorebook"),
      content: z.string(),
      tokens_effective: z.number().int().nonnegative(),
      truncated: z.boolean()
    })
  ])
})

type PreviewStatus = "checking" | "unknown" | "matched" | "empty" | "limited"

/** Report the saved-history check separately from planned sources and the unsent draft. */
export function SavedRoleplayLorePreview() {
  const { t } = useTranslation("playground")
  const selection = useHistorySelectionContext()
  const source = selection?.getCurrent()
  const owner = source?.owner
  const capture = source?.capture
  const characterId = useStoreMessageOption(
    (state) => state.serverChatCharacterId
  )
  const [read, setRead] = React.useState<{
    current: () => boolean
    status: PreviewStatus
  } | null>(null)
  const requestControllerRef = React.useRef<AbortController | null>(null)
  const inFlightRef = React.useRef(false)

  React.useEffect(
    () => () => {
      requestControllerRef.current?.abort()
      requestControllerRef.current = null
      inFlightRef.current = false
    },
    []
  )

  if (
    !selection ||
    !source ||
    !isSavedRoleplayConversation(selection) ||
    owner?.kind !== "native"
  )
    return null
  // A captured single-user server can use a cookie or credential scope
  // without a separate principal ID. Multi-user reads still require it.
  const scope = owner.request_scope
  const available =
    !!scope &&
    (scope.userId != null ||
      (scope.userId === null && scope.config.authMode === "single-user")) &&
    source.status === "ready" &&
    !!source.bookmarkScope &&
    capture?.status === "captured" &&
    !!capture.view.cursor &&
    !isViewingNonLatestHistoryTip(capture.snapshot.nodes, capture.view.cursor)
      .isNonLatest &&
    owner.validate_lease()
  const status = !available ? "unknown" : read?.current() ? read.status : null

  const check = async () => {
    if (!available || capture?.status !== "captured" || inFlightRef.current) return
    const signal = selection.getSignal()
    const sameView = selection.fence()
    const controller = new AbortController()
    const onSelectionAbort = () => controller.abort()
    if (signal) {
      if (signal.aborted) controller.abort()
      else signal.addEventListener("abort", onSelectionAbort, { once: true })
    }
    requestControllerRef.current?.abort()
    requestControllerRef.current = controller
    const current = () =>
      sameView() &&
      !signal?.aborted &&
      !controller.signal.aborted &&
      selection.getSignal() === signal &&
      selection.getCurrent().owner === owner &&
      selection.getCurrent().capture === capture &&
      owner.validate_lease() &&
      isSavedRoleplayConversation(selection) &&
      useStoreMessageOption.getState().serverChatCharacterId === characterId
    if (!current()) {
      signal?.removeEventListener("abort", onSelectionAbort)
      if (requestControllerRef.current === controller)
        requestControllerRef.current = null
      return
    }
    inFlightRef.current = true
    setRead({ current, status: "checking" })
    let outcome: PreviewStatus = "unknown"
    try {
      const result = savedPreview.safeParse(
        await tldwClient.getCharacterPromptPreview(
          owner.conversation_id,
          { saved_native_lore: true, limit: 1000 },
          {
            requestScope: scope,
            signal: controller.signal,
            scope: { type: "global" }
          }
        )
      )
      if (
        result.success &&
        result.data.chat_id === owner.conversation_id &&
        result.data.saved_native_lore_fences.history === capture.snapshot.fences.history &&
        result.data.saved_native_lore_fences.conversation === capture.snapshot.fences.conversation &&
        result.data.saved_native_lore_fences.settings === capture.snapshot.fences.settings &&
        (characterId == null ||
          String(result.data.character_id) === String(characterId)) &&
        result.data.message_count === capture.snapshot.nodes.length
      ) {
        const section = result.data.sections[0]
        if (section.content.trim() && section.tokens_effective > 0)
          outcome = section.truncated ? "limited" : "matched"
        else if (
          !section.truncated &&
          !section.content &&
          !section.tokens_effective
        )
          outcome = "empty"
      }
    } catch {
      // Unsupported history and unavailable servers give no evidence of absence.
    } finally {
      signal?.removeEventListener("abort", onSelectionAbort)
      if (requestControllerRef.current === controller) {
        requestControllerRef.current = null
        inFlightRef.current = false
      }
    }
    if (current()) setRead({ current, status: outcome })
  }

  const labels = {
    checking: t("composer.savedLoreChecking", "Checking saved history…"),
    matched: t(
      "composer.savedLoreFound",
      "The server matched saved lore for this history."
    ),
    limited: t(
      "composer.savedLoreLimited",
      "The server matched saved lore and shortened it to fit the token budget."
    ),
    empty: t(
      "composer.savedLoreEmpty",
      "No saved lore matched this history. Inherited books may still be configured."
    ),
    unknown: t(
      "composer.savedLoreUnknown",
      "Could not confirm saved lore for this history."
    )
  }

  return (
    <section className="space-y-1 break-words text-caption">
      <h4 className="font-semibold text-text">
        {t("composer.savedLore", "Saved lore")}
      </h4>
      <p className="text-text-muted">
        {t(
          "composer.savedLoreHelp",
          "Check this conversation’s saved history for world book matches. This check excludes your draft. The next message may change the result."
        )}
      </p>
      <button
        type="button"
        disabled={!available || status === "checking"}
        className="font-medium text-text underline disabled:opacity-60"
        onClick={() => void check()}
      >
        {t("composer.checkSavedLore", "Check saved lore")}
      </button>
      <p role="status">{status && labels[status]}</p>
    </section>
  )
}
