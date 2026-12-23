import { useQueryClient } from "@tanstack/react-query"
import React from "react"

import { resolveServerPromptApplication } from "@/components/Common/prompt-select-library"
import { getPromptById, upsertServerLibraryPromptCopy } from "@/db/dexie/helpers"
import type { Prompt } from "@/db/dexie/types"
import { usePromptLocalAuthority } from "@/hooks/usePromptLocalAuthority"
import { recordPromptUseServer } from "@/services/prompts-api"
import { getServerPromptDetail } from "@/services/server-prompt-library"
import { systemPromptForNonRagOption } from "@/services/tldw-server"
import { useStoreChatModelSettings } from "@/store/model"
import { useStoreMessageOption } from "@/store/option"
import { scheduleFocusFirstVisibleElement } from "@/utils/focus-return"
import {
  dispatchOpenInstructions,
  OPEN_INSTRUCTIONS_EVENT,
  type InstructionsOpenDetail
} from "@/utils/instructions-events"
import { InstructionsImprove, type InstructionsImproveProps } from "./InstructionsImprove"
import { InstructionsServerLibrary } from "./InstructionsServerLibrary"
import { InstructionsSheet, type InstructionsCharacter } from "./InstructionsSheet"
import {
  describeInstructions,
  InstructionsSourceError,
  promptSystemText,
  type InstructionsPromptRef,
  type InstructionsSummary,
  type InstructionsWrite
} from "./instructions-state"
import { getPromptTemplateById } from "./SystemPromptTemplates"

const TOOLBAR_BUTTON_SELECTOR = "[data-testid='composer-instructions-button']"

export const openInstructionsFromComposer = () =>
  dispatchOpenInstructions({ source: "composer-toolbar" })

/** Character & scene stays open underneath; focus returns to its Behavior link. */
export const openInstructionsFromRolePlaySetup = () =>
  dispatchOpenInstructions({
    source: "role-play-setup",
    returnFocusSelector: "[data-testid='role-play-behavior'] button"
  })

type Sources = { key: string; readFailed: boolean; library: InstructionsPromptRef | null; defaultText: string }

/**
 * What the sheet shows, read fresh on every open so an old copy of the
 * library prompt can never seed the box (Save would write it back as an
 * edit). The library prompt resolves exactly as sending resolves it.
 */
function useInstructionsSources(libraryId: string) {
  const [sources, setSources] = React.useState<Sources | null>(null)
  React.useEffect(() => {
    let current = true
    void Promise.all([
      libraryId ? getPromptById(libraryId).catch(() => false as const) : null,
      systemPromptForNonRagOption().catch(() => "")
    ]).then(([prompt, defaultText]) => {
      if (!current) return
      setSources({
        key: libraryId,
        readFailed: prompt === false,
        library: prompt
          ? { id: libraryId, title: prompt.title, content: promptSystemText(prompt) }
          : null,
        defaultText: typeof defaultText === "string" ? defaultText : ""
      })
    })
    return () => {
      current = false
    }
  }, [libraryId])
  const ready = sources && sources.key === libraryId ? sources : null
  return {
    readFailed: ready?.readFailed ?? false,
    library: ready?.library ?? null,
    libraryResolving: ready === null,
    defaultText: ready?.defaultText ?? ""
  }
}

/** What Instructions holds now, described as its sheet describes it; null while the sources resolve. */
export function useInstructionsSummary(): InstructionsSummary | null {
  const libraryId = useStoreMessageOption((state) => state.selectedSystemPrompt) || ""
  const typedText = useStoreChatModelSettings((state) => state.systemPrompt)
  const templateId = useStoreChatModelSettings((state) => state.systemPromptTemplateId)
  const sources = useInstructionsSources(libraryId)
  if (sources.libraryResolving) return null
  return describeInstructions({
    typedText: typedText ?? "",
    template: getPromptTemplateById(templateId),
    library: sources.library,
    defaultText: sources.defaultText
  })
}

type PlaygroundInstructionsProps = {
  selectedSystemPrompt: string | null | undefined
  /** Must clear typed text and the template id when the selection changes. */
  setSelectedSystemPrompt: (id: string | undefined) => void
  promptLibrary: Prompt[]
  formattingGuideOn: boolean
  character?: InstructionsCharacter | null
  /** Omit to leave Improve out of the sheet. */
  improve?: Omit<InstructionsImproveProps, "text" | "setText" | "bodyTarget">
}

/** The /chat Instructions sheet: opened by OPEN_INSTRUCTIONS_EVENT. */
export const PlaygroundInstructions: React.FC<PlaygroundInstructionsProps> = (props) => {
  const [open, setOpen] = React.useState<InstructionsOpenDetail | null>(null)
  React.useEffect(() => {
    const handler = (event: Event) =>
      setOpen((event as CustomEvent<InstructionsOpenDetail>).detail ?? {})
    window.addEventListener(OPEN_INSTRUCTIONS_EVENT, handler)
    return () => window.removeEventListener(OPEN_INSTRUCTIONS_EVENT, handler)
  }, [])
  if (!open) return null
  const onClose = () => {
    setOpen(null)
    scheduleFocusFirstVisibleElement(open.returnFocusSelector ?? TOOLBAR_BUTTON_SELECTOR)
  }
  return <OpenInstructions {...props} onClose={onClose} />
}

const OpenInstructions: React.FC<PlaygroundInstructionsProps & { onClose: () => void }> = ({
  selectedSystemPrompt,
  setSelectedSystemPrompt,
  promptLibrary,
  formattingGuideOn,
  character,
  improve,
  onClose
}) => {
  const systemPrompt = useStoreChatModelSettings((state) => state.systemPrompt)
  const templateId = useStoreChatModelSettings((state) => state.systemPromptTemplateId)
  const setSystemPrompt = useStoreChatModelSettings((state) => state.setSystemPrompt)
  const updateSettings = useStoreChatModelSettings((state) => state.updateSettings)
  const sources = useInstructionsSources(selectedSystemPrompt || "")
  const ownerId = usePromptLocalAuthority().ownerId
  const queryClient = useQueryClient()
  const libraryPrompts = React.useMemo(
    () =>
      promptLibrary.filter(
        (prompt) =>
          (prompt.is_system || Boolean(prompt.system_prompt?.trim())) &&
          promptSystemText(prompt).trim().length > 0
      ),
    [promptLibrary]
  )
  const onSave = async (write: InstructionsWrite) => {
    if (sources.libraryResolving || sources.readFailed) throw new InstructionsSourceError("readFailed")
    let nextLibraryId = write.selectedSystemPrompt ?? undefined
    if (write.serverPromptId !== undefined) {
      // A server prompt becomes a local copy only now, so Cancel leaves nothing behind.
      const detail = await getServerPromptDetail(write.serverPromptId, ownerId)
      const application = resolveServerPromptApplication(detail)
      if (application.kind !== "system" || application.content !== write.previewedServerText) {
        throw new InstructionsSourceError("serverChanged")
      }
      nextLibraryId = (await upsertServerLibraryPromptCopy(detail, ownerId)).id
      for (const key of ["playgroundStartupPromptLibrary", "getAllPromptsForSelect", "fetchAllPrompts"]) {
        void queryClient.invalidateQueries({ queryKey: [key] })
      }
      void recordPromptUseServer(write.serverPromptId)
    } else if (nextLibraryId && nextLibraryId !== selectedSystemPrompt) {
      const serverId = promptLibrary.find((prompt) => prompt.id === nextLibraryId)?.serverLibraryId
      if (typeof serverId === "number" && serverId > 0) void recordPromptUseServer(serverId)
    }
    // The selection setter clears typed text and the template id when the
    // selection changes, so it runs before the two writes that follow.
    setSelectedSystemPrompt(nextLibraryId)
    setSystemPrompt(write.systemPrompt)
    updateSettings({ systemPromptTemplateId: write.systemPromptTemplateId ?? undefined })
  }
  return (
    <InstructionsSheet
      onClose={onClose}
      current={{
        typedText: systemPrompt ?? "",
        templateId: templateId ?? null,
        libraryId: selectedSystemPrompt || null
      }}
      library={sources.library}
      libraryResolving={sources.libraryResolving}
      libraryPrompts={libraryPrompts}
      defaultText={sources.defaultText}
      formattingGuideOn={formattingGuideOn}
      characterNote={character ?? null}
      onSave={onSave}
      renderImprove={improve ? (draft) => <InstructionsImprove {...draft} {...improve} /> : undefined}
      renderServerLibrary={({ search, beginUse }) => (
        <InstructionsServerLibrary
          search={search}
          localPrompts={promptLibrary}
          expectedOwnerId={ownerId}
          beginUse={beginUse}
        />
      )}
    />
  )
}
