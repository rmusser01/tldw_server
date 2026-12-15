import { Switch } from "antd"
import { ChevronRight, FileText, Globe, LayoutTemplate, Search, Users } from "lucide-react"
import React from "react"
import { useTranslation } from "react-i18next"
import type { ChatStyle } from "@/hooks/playground/useChatStyle"
import { instructionsSourceLabel, type InstructionsCharacter } from "../InstructionsSheet"
import type { InstructionsSummary } from "../instructions-state"
import { ToolsModelToolsRow } from "../ToolsModelToolsRow"
import { ToolsRow } from "../ToolsRow"
import { ToolsStyleRow } from "../ToolsStyleRow"
import { characterValueLine, interactiveRowState, sourcesValueLine, webSearchRowState } from "../tools-rows"

export type ComposerToolsRowsInput = {
  /** Whether the server offers web search; null until its capabilities are known. */
  hasWebSearch: boolean | null
  webSearch: boolean
  onToggleWebSearch: () => void
  sources: { pinned: number; tabs: number; files: number; sourcesOnly: boolean }
  contextToolsOpen: boolean
  onOpenSources: () => void
  /** A saved role-play chat refuses some options at Send; their rows say so. */
  savedRoleplay: boolean
  /** This chat's instructions (null while a library prompt resolves) and the character whose prompt they relate to. */
  instructions: { summary: InstructionsSummary | null; character: InstructionsCharacter | null }
  onOpenInstructions: () => void
  character: { name: string | null; sceneOn: boolean }
  onOpenCharacter: () => void
  style: ChatStyle
  modelTools: React.ComponentProps<typeof ToolsModelToolsRow>
  interactive: { on: boolean; sending: boolean; onToggle: () => void }
}

const chevron = "inline-flex h-8 w-8 items-center justify-center rounded-md text-text-muted hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"

/** The Tools rows, grouped by how long their values last. */
export function useComposerToolsRows(input: ComposerToolsRowsInput): { thisChat: React.ReactNode; nextMessage: React.ReactNode } {
  const { t } = useTranslation(["playground"])
  const sources = sourcesValueLine({ ...input.sources, savedRoleplay: input.savedRoleplay }, t)
  const webSearch = webSearchRowState(
    {
      on: input.webSearch,
      sourcesOnly: input.sources.sourcesOnly,
      savedRoleplay: input.savedRoleplay,
      unavailable: input.hasWebSearch === false
    },
    t
  )
  const interactive = interactiveRowState({ ...input.interactive, savedRoleplay: input.savedRoleplay }, t)
  const webSearchName = t("playground:tools.webSearch", "Web search")
  const interactiveName = t("playground:composer.tools.interactive", "Interactive answer")
  const thisChat = (
    <>
      <ToolsRow
        id="sources"
        icon={Search}
        name={t("playground:composer.tools.sources", "Sources")}
        value={sources.value}
        reason={sources.reason}
        control={
          <button
            type="button"
            data-testid="knowledge-search-toggle"
            aria-label={t("playground:composer.contextKnowledge", "Search & Context")}
            aria-expanded={input.contextToolsOpen}
            onClick={input.onOpenSources}
            className={chevron}>
            <ChevronRight className="h-4 w-4" aria-hidden="true" />
          </button>
        }
      />
      {/* Also shown while on without server support, so its chip has a row and it can be turned off. */}
      {input.hasWebSearch === true || input.webSearch ? (
        <ToolsRow
          id="webSearch"
          icon={Globe}
          name={webSearchName}
          value={webSearch.value}
          reason={webSearch.reason}
          control={
            <Switch
              data-testid="web-search-toggle"
              aria-label={webSearchName}
              checked={input.webSearch}
              disabled={!webSearch.canTurnOn}
              onChange={() => input.onToggleWebSearch()}
            />
          }
        />
      ) : null}
      <ToolsRow
        id="instructions"
        icon={FileText}
        name={t("playground:composer.instructions", "Instructions")}
        value={
          input.instructions.summary
            ? instructionsSourceLabel(input.instructions.summary, t, input.instructions.character)
            : t("playground:composer.tools.loading", "Loading…")
        }
        control={
          <button
            type="button"
            data-testid="composer-instructions-button"
            aria-label={t("playground:composer.instructions", "Instructions")}
            onClick={input.onOpenInstructions}
            className={chevron}>
            <ChevronRight className="h-4 w-4" aria-hidden="true" />
          </button>
        }
      />
      <ToolsRow
        id="character"
        icon={Users}
        name={t("playground:composer.tools.character", "Character")}
        value={characterValueLine(input.character, t)}
        control={
          <button
            type="button"
            data-testid="composer-role-play-setup"
            aria-label={t("playground:composer.characterScene", "Character & scene")}
            onClick={input.onOpenCharacter}
            className={chevron}>
            <ChevronRight className="h-4 w-4" aria-hidden="true" />
          </button>
        }
      />
      <ToolsStyleRow style={input.style} />
      <ToolsModelToolsRow {...input.modelTools} />
    </>
  )
  const nextMessage = (
    <ToolsRow
      id="interactive"
      icon={LayoutTemplate}
      name={interactiveName}
      value={interactive.value}
      reason={interactive.reason}
      control={
        <Switch
          data-testid="openui-request-mode-toggle"
          aria-label={interactiveName}
          checked={input.interactive.on}
          disabled={!interactive.canTurnOn}
          onChange={() => input.interactive.onToggle()}
        />
      }
    />
  )
  return { thisChat, nextMessage }
}
