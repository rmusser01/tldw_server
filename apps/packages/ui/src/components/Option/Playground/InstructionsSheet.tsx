import { Button, Input, Modal, Tabs } from "antd"
import type { TFunction } from "i18next"
import React from "react"
import { Link } from "react-router-dom"
import { useTranslation } from "react-i18next"

import { matchesLocalPromptSearch } from "@/components/Common/prompt-select-library"
import type { Prompt } from "@/db/dexie/types"
import { useAntdNotification } from "@/hooks/useAntdNotification"
import { toPlainPreview } from "@/utils/plain-text-preview"
import { formatServerRequestErrorToast } from "@/utils/server-error-message"
import { hasUnresolvedTemplateTokens } from "@/utils/template-guards"
import {
  InstructionsSourceError,
  describeInstructions,
  promptSystemText,
  resolveInstructionsSave,
  type InstructionsDraft,
  type InstructionsPromptRef,
  type InstructionsSummary,
  type InstructionsWrite,
  type ServerInstructionsUse
} from "./instructions-state"
import { PROMPT_TEMPLATES, getPromptTemplateById } from "./SystemPromptTemplates"

/** The chat's character: in a saved character chat (`saved`) typed instructions replace its own prompt. */
export type InstructionsCharacter = { name: string; saved: boolean }

/** Where the instructions come from, as the sheet names it; "(edited)" is shown separately. */
export function instructionsSourceLabel(
  summary: InstructionsSummary,
  t: TFunction<["playground", "common", "option"]>,
  character?: InstructionsCharacter | null
): string {
  if (character?.saved && (summary.kind === "default" || summary.kind === "none"))
    return t("playground:instructions.characterOwnPrompt", { defaultValue: "{{name}}'s own prompt", name: character.name })
  return {
    template: t("playground:instructions.sourceTemplate", { defaultValue: "Template · {{title}}", title: summary.title }),
    library: t("playground:instructions.sourceLibrary", { defaultValue: "Library · {{title}}", title: summary.title }),
    typed: t("playground:instructions.sourceTyped", "Typed"),
    default: t("playground:instructions.sourceDefault", "Default"),
    none: t("playground:instructions.sourceNone", "None")
  }[summary.kind]
}

export type InstructionsSheetProps = {
  /** The parent mounts the sheet only while it is open. */
  onClose: () => void
  current: { typedText: string; templateId: string | null; libraryId: string | null }
  /** The selected library prompt as sending resolves it. */
  library: InstructionsPromptRef | null
  libraryResolving: boolean
  /** Owned prompts that carry instructions text. */
  libraryPrompts: Prompt[]
  defaultText: string
  formattingGuideOn: boolean
  /** The chat's character, if any, so the sheet can say how its prompt combines with these. */
  characterNote?: InstructionsCharacter | null
  onSave: (write: InstructionsWrite) => void | Promise<void>
  /** Footer control; `bodyTarget` is where it shows its review and recipe panels. */
  renderImprove?: (draft: {
    text: string
    setText: (next: string) => void
    bodyTarget: HTMLElement | null
  }) => React.ReactNode
  /**
   * Rendered under My library. Call `beginUse` when a Use starts; the result
   * belongs to this draft only until the next edit or selection.
   */
  renderServerLibrary?: (args: {
    search: string
    beginUse: () => ServerInstructionsUse
  }) => React.ReactNode
}

type Row = { key: string; title: string; description: string; inUse: boolean; onUse: () => void }

const RowList: React.FC<{ rows: Row[]; empty: string; useLabel: string; inUseLabel: string }> = ({
  rows,
  empty,
  useLabel,
  inUseLabel
}) =>
  rows.length === 0 ? (
    <p className="py-6 text-center text-sm text-text-muted">{empty}</p>
  ) : (
    <ul className="max-h-[320px] space-y-2 overflow-y-auto pr-1">
      {rows.map((row) => (
        <li
          key={row.key}
          className="flex items-start justify-between gap-3 rounded-lg border border-border bg-surface p-3">
          <div className="min-w-0">
            <div className="font-medium">{row.title}</div>
            <div className="mt-0.5 truncate text-sm text-text-muted">{row.description}</div>
          </div>
          <Button size="small" type={row.inUse ? "default" : "primary"} disabled={row.inUse} onClick={row.onUse}>
            {row.inUse ? inUseLabel : useLabel}
          </Button>
        </li>
      ))}
    </ul>
  )

export const InstructionsSheet: React.FC<InstructionsSheetProps> = ({
  onClose,
  current,
  library,
  libraryResolving,
  libraryPrompts,
  defaultText,
  formattingGuideOn,
  characterNote,
  onSave,
  renderImprove,
  renderServerLibrary
}) => {
  const { t } = useTranslation(["playground", "common", "option"])
  const notification = useAntdNotification()
  const [draft, setDraft] = React.useState<InstructionsDraft | null>(null)
  const [search, setSearch] = React.useState("")
  const [tab, setTab] = React.useState(current.libraryId ? "library" : "templates")
  const [assistBody, setAssistBody] = React.useState<HTMLDivElement | null>(null)
  // Bumped by every draft change, so a slow server Use cannot overwrite a later choice or typing.
  const draftRevision = React.useRef(0)
  const changeDraft = React.useCallback((next: InstructionsDraft) => {
    draftRevision.current += 1
    setDraft(next)
  }, [])

  const libraryRefFor = React.useCallback(
    (id: string | null): InstructionsPromptRef | null => {
      if (!id) return null
      if (id === current.libraryId) return library
      const prompt = libraryPrompts.find((entry) => entry.id === id)
      return prompt ? { id: prompt.id, title: prompt.title, content: promptSystemText(prompt) } : null
    },
    [current.libraryId, library, libraryPrompts]
  )
  const refFor = (next: InstructionsDraft): InstructionsPromptRef | null =>
    next.serverPrompt
      ? { id: `server:${next.serverPrompt.id}`, title: next.serverPrompt.title, content: next.serverPrompt.text }
      : libraryRefFor(next.libraryId)

  // The draft starts once the selected library prompt has resolved, so the
  // box never shows a blank that Save would then write.
  React.useEffect(() => {
    if (draft || libraryResolving) return
    const initial = describeInstructions({
      typedText: current.typedText,
      template: getPromptTemplateById(current.templateId),
      library,
      defaultText
    })
    setDraft({ text: initial.text, templateId: current.templateId, libraryId: current.libraryId })
  }, [draft, libraryResolving, current, library, defaultText])

  const summary = draft
    ? describeInstructions({
        typedText: draft.text,
        template: getPromptTemplateById(draft.templateId),
        library: refFor(draft),
        defaultText
      })
    : null
  const setText = React.useCallback((text: string) => {
    draftRevision.current += 1
    setDraft((prev) => (prev ? { ...prev, text } : prev))
  }, [])
  const beginUse = (): ServerInstructionsUse => {
    const revision = ++draftRevision.current
    const isCurrent = () => draftRevision.current === revision
    return {
      isCurrent,
      stage: ({ serverPromptId, title, systemText }) => {
        if (!isCurrent()) return
        changeDraft({
          text: systemText,
          templateId: null,
          libraryId: null,
          serverPrompt: { id: serverPromptId, title, text: systemText }
        })
      }
    }
  }

  const query = search.trim().toLowerCase()
  const templateRows: Row[] = PROMPT_TEMPLATES.filter(
    (entry) =>
      !query ||
      entry.title.toLowerCase().includes(query) ||
      entry.description.toLowerCase().includes(query) ||
      entry.tags.some((tag) => tag.includes(query))
  ).map((entry) => ({
    key: entry.id,
    title: entry.title,
    description: entry.description,
    inUse: summary?.kind === "template" && draft?.templateId === entry.id,
    onUse: () => changeDraft({ text: entry.content, templateId: entry.id, libraryId: null })
  }))
  const libraryRows = React.useMemo<Row[]>(() => libraryPrompts
    .filter((prompt) => matchesLocalPromptSearch(prompt, search))
    .map((prompt) => ({
      key: prompt.id,
      title: prompt.title,
      description: toPlainPreview(promptSystemText(prompt)),
      inUse: summary?.kind === "library" && draft?.libraryId === prompt.id,
      onUse: () =>
        changeDraft({ text: promptSystemText(prompt), templateId: null, libraryId: prompt.id })
    })), [libraryPrompts, search, summary?.kind, draft?.libraryId, changeDraft])

  const [saving, setSaving] = React.useState(false)
  // A server prompt's copy is made during Save: Cancel then would not cancel it.
  const cancel = () => {
    if (!saving) onClose()
  }

  const handleSave = async () => {
    if (!draft || saving) return
    setSaving(true)
    try {
      await onSave(resolveInstructionsSave(draft, refFor(draft), { savedCharacterChat: characterNote?.saved }))
    } catch (error) {
      setSaving(false)
      const message = error instanceof InstructionsSourceError
        ? error.reason === "readFailed"
          ? t("playground:instructions.readFailed", "Couldn't load the selected prompt. Reopen Instructions to try again.")
          : t("playground:instructions.serverChanged", "The server prompt changed. Select it again to review the latest text before saving.")
        : formatServerRequestErrorToast(
            error, t("playground:instructions.saveFailed", "Couldn't save the instructions."), t
          )
      notification.error({ message })
      return
    }
    if (hasUnresolvedTemplateTokens(draft.text)) {
      notification.warning({
        message: t("option:promptSelect.templateVariablesTitle", {
          defaultValue: "Prompt contains template variables"
        }),
        description: t("option:promptSelect.templateVariablesDesc", {
          defaultValue:
            "Replace {{variables}} in the message or open Prompts to fill them before sending."
        })
      })
    }
    onClose()
  }

  const sourceLabel = summary ? instructionsSourceLabel(summary, t, characterNote) : null
  const useLabel = t("playground:instructions.use", "Use")
  const inUseLabel = t("playground:instructions.inUse", "In use")

  return (
    <Modal
      open
      title={t("playground:instructions.title", "Instructions")}
      onCancel={cancel}
      maskClosable={false}
      width={700}
      footer={
        <div className="flex items-center justify-between gap-2">
          <div>{draft && renderImprove ? renderImprove({ text: draft.text, setText, bodyTarget: assistBody }) : null}</div>
          <div className="flex gap-2">
            <Button disabled={saving} onClick={cancel}>{t("common:cancel", "Cancel")}</Button>
            <Button type="primary" disabled={!draft} loading={saving} onClick={() => void handleSave()}>
              {t("common:save", "Save")}
            </Button>
          </div>
        </div>
      }>
      <div className="space-y-3">
        <div data-testid="instructions-source" className="flex flex-wrap items-center gap-2 text-sm">
          <span className="rounded bg-primary/10 px-1.5 py-0.5 text-xs font-medium text-primary">{inUseLabel}</span>
          <span>{sourceLabel}</span>
          {summary?.edited ? (
            <span className="text-text-muted">{t("playground:instructions.edited", "(edited)")}</span>
          ) : null}
          {summary?.revertText != null ? (
            <button
              type="button"
              className="text-primary underline"
              onClick={() => setText(summary.revertText ?? "")}>
              {summary.kind === "template"
                ? t("playground:instructions.revertTemplate", "Revert to template")
                : t("playground:instructions.revertLibrary", "Revert to library prompt")}
            </button>
          ) : null}
        </div>
        <Input.TextArea
          aria-label={t("playground:instructions.textLabel", "Instructions text")}
          placeholder={t("playground:instructions.placeholder", "Tell the model how to answer.")}
          value={draft?.text ?? ""}
          disabled={!draft}
          onChange={(event) => setText(event.target.value)}
          rows={6}
        />
        <div ref={setAssistBody} />
        {characterNote ? (
          <p className="text-xs text-text-muted">
            {characterNote.saved
              ? t("playground:instructions.characterReplaces", {
                  defaultValue: "In a character chat like this, these instructions replace {{name}}'s own prompt. Leave the box empty to keep it.",
                  name: characterNote.name
                })
              : t("playground:instructions.characterAfter", {
                  defaultValue: "{{name}}'s prompt is sent after these instructions.",
                  name: characterNote.name
                })}
          </p>
        ) : null}
        {characterNote?.saved && summary?.kind === "library" ? (
          <p className="text-xs text-text-muted">
            {t(
              "playground:instructions.savedPromptAsTyped",
              "A character chat like this can't send a saved prompt, so Save keeps its text as typed instructions."
            )}
          </p>
        ) : null}
        {/* In a saved character chat the character's prompt replaces the default too. */}
        {summary?.defaultSentFirst && !characterNote?.saved ? (
          <p className="text-xs text-text-muted">
            {t("playground:instructions.alsoSentDefault", "Also sent first: your default instructions")}
          </p>
        ) : null}
        {/* Character chats never send the guide, so the line would be untrue there. */}
        {formattingGuideOn && !characterNote ? (
          <p className="text-xs text-text-muted">
            {t("playground:instructions.alsoSentFormatting", "Also sent: Markdown formatting guide")}
            {" · "}
            <Link to="/settings/chat" className="underline underline-offset-2">
              {t("playground:instructions.changeInSettings", "change in Settings")}
            </Link>
          </p>
        ) : null}
        <Input
          aria-label={t("playground:instructions.search", "Search instructions")}
          placeholder={t("playground:instructions.search", "Search instructions")}
          value={search}
          onChange={(event) => setSearch(event.target.value)}
          allowClear
        />
        <Tabs
          activeKey={tab}
          onChange={setTab}
          size="small"
          items={[
            {
              key: "templates",
              label: t("playground:instructions.tabTemplates", { defaultValue: "Templates · {{n}}", n: templateRows.length }),
              children: (
                <RowList
                  rows={templateRows}
                  empty={t("playground:instructions.noMatches", "No instructions match your search.")}
                  useLabel={useLabel}
                  inUseLabel={inUseLabel}
                />
              )
            },
            {
              key: "library",
              label: t("playground:instructions.tabLibrary", { defaultValue: "My library · {{n}}", n: libraryRows.length }),
              children: (
                <>
                  <RowList
                    rows={libraryRows}
                    empty={
                      libraryPrompts.length === 0
                        ? t("playground:instructions.libraryEmpty", "No saved instructions yet. Save a system prompt on the Prompts page.")
                        : t("playground:instructions.noMatches", "No instructions match your search.")
                    }
                    useLabel={useLabel}
                    inUseLabel={inUseLabel}
                  />
                  {renderServerLibrary?.({ search, beginUse })}
                </>
              )
            }
          ]}
        />
      </div>
    </Modal>
  )
}
