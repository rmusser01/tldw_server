import { normalizeSystemPromptOverrideValue } from "@/components/Common/system-prompt-utils"

export type InstructionsSourceKind = "template" | "library" | "typed" | "default" | "none"

export type InstructionsPromptRef = { id: string; title: string; content: string }

export type DescribeInstructionsInput = {
  typedText: string | null | undefined
  template: InstructionsPromptRef | null
  /** The selected prompt as sending resolves it: system_prompt ?? content. */
  library: InstructionsPromptRef | null
  defaultText: string | null | undefined
}

export type InstructionsSummary = {
  kind: InstructionsSourceKind
  title: string | null
  edited: boolean
  /** What the box shows: the instructions sent, excluding the default. */
  text: string
  revertText: string | null
  defaultSentFirst: boolean
}

/** A server prompt picked in the sheet; Save copies it into the local library. */
export type ServerInstructionsPick = { serverPromptId: number; title: string; systemText: string }

export type ServerInstructionsUse = {
  isCurrent: () => boolean
  stage: (picked: ServerInstructionsPick) => void
}

export type InstructionsDraft = {
  text: string
  templateId: string | null
  libraryId: string | null
  serverPrompt?: { id: number; title: string; text: string }
}

/** A recoverable source failure. Never display errors from the storage layer directly. */
export class InstructionsSourceError extends Error {
  constructor(readonly reason: "readFailed" | "serverChanged") {
    super(reason)
  }
}

export type InstructionsWrite = {
  selectedSystemPrompt: string | null
  systemPrompt: string
  systemPromptTemplateId: string | null
  /** Copy this server prompt on Save and select the copy. */
  serverPromptId?: number
  previewedServerText?: string
}

// Mirrors normalChatMode: the default is sent only when no library prompt
// resolves, and typed text wins over the library prompt's own text.
export function describeInstructions({
  typedText,
  template,
  library,
  defaultText
}: DescribeInstructionsInput): InstructionsSummary {
  const typed = typeof typedText === "string" ? typedText : ""
  const hasDefault = Boolean(defaultText?.trim())
  const summary = (
    kind: InstructionsSourceKind,
    text: string,
    base: InstructionsPromptRef | null
  ): InstructionsSummary => {
    const edited = base !== null && text !== base.content
    return {
      kind,
      title: base?.title ?? null,
      edited,
      text,
      revertText: edited && base ? base.content : null,
      defaultSentFirst: hasDefault && !library && kind !== "default"
    }
  }
  if (typed.trim()) {
    if (template) return summary("template", typed, template)
    if (library) return summary("library", typed, library)
    return summary("typed", typed, null)
  }
  if (library) return summary("library", library.content, library)
  return summary(hasDefault ? "default" : "none", "", null)
}

export function resolveInstructionsSave(
  draft: InstructionsDraft,
  library: InstructionsPromptRef | null,
  options: { savedCharacterChat?: boolean } = {}
): InstructionsWrite {
  if (!draft.text.trim()) {
    return { selectedSystemPrompt: null, systemPrompt: "", systemPromptTemplateId: null }
  }
  // A saved character chat can't send a selected prompt, so its text is kept as typed instructions.
  if (options.savedCharacterChat && (draft.serverPrompt || draft.libraryId)) {
    return { selectedSystemPrompt: null, systemPrompt: draft.text, systemPromptTemplateId: null }
  }
  if (draft.serverPrompt) {
    return {
      selectedSystemPrompt: null,
      systemPrompt: normalizeSystemPromptOverrideValue({
        draft: draft.text,
        templateContent: draft.serverPrompt.text
      }),
      systemPromptTemplateId: null,
      serverPromptId: draft.serverPrompt.id,
      previewedServerText: draft.serverPrompt.text
    }
  }
  if (draft.libraryId && library) {
    return {
      selectedSystemPrompt: draft.libraryId,
      systemPrompt: normalizeSystemPromptOverrideValue({
        draft: draft.text,
        templateContent: library.content
      }),
      systemPromptTemplateId: null
    }
  }
  return {
    selectedSystemPrompt: null,
    systemPrompt: draft.text,
    systemPromptTemplateId: draft.templateId
  }
}

/** A saved prompt's instructions text, the way sending resolves it. */
export const promptSystemText = (prompt: {
  system_prompt?: string | null
  content?: string | null
}): string => prompt.system_prompt ?? prompt.content ?? ""
