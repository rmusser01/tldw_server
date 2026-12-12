import { useQuery } from "@tanstack/react-query"
import { Button } from "antd"
import React from "react"
import { useTranslation } from "react-i18next"

import {
  matchesServerPromptSearch,
  mergePromptLibraries,
  resolveServerPromptApplication
} from "@/components/Common/prompt-select-library"
import type { Prompt } from "@/db/dexie/types"
import {
  getServerPromptDetail,
  listAllServerPrompts,
  type ServerPromptBrief
} from "@/services/server-prompt-library"
import type { ServerInstructionsPick } from "./instructions-state"

type InstructionsServerLibraryProps = {
  search: string
  /** The whole local library: a server prompt with a local copy is listed there, not here. */
  localPrompts: Prompt[]
  expectedOwnerId: string | null
  /** The sheet's stager for one Use; it ignores the pick if the draft changed meanwhile. */
  beginUse: () => (picked: ServerInstructionsPick) => void
}

/**
 * Server-only prompts under My library. Use only stages the prompt in the
 * sheet; the sheet's Save makes the local copy, so Cancel leaves nothing.
 */
export const InstructionsServerLibrary: React.FC<InstructionsServerLibraryProps> = ({
  search,
  localPrompts,
  expectedOwnerId,
  beginUse
}) => {
  const { t } = useTranslation(["playground"])
  const { data } = useQuery({
    queryKey: ["instructionsServerLibrary", expectedOwnerId],
    queryFn: ({ signal }) => listAllServerPrompts({ signal, expectedOwnerId }),
    enabled: Boolean(expectedOwnerId),
    staleTime: 60_000,
    retry: false
  })
  const [rowNotice, setRowNotice] = React.useState<{ id: number; text: string } | null>(null)

  // ponytail: nothing while loading, unconfigured or failing; PromptSelect shows those states.
  const rows = mergePromptLibraries(localPrompts, data?.prompts ?? []).serverOnly.filter((prompt) =>
    matchesServerPromptSearch(prompt, search)
  )
  if (rows.length === 0) return null

  const use = async (prompt: ServerPromptBrief) => {
    const stage = beginUse()
    setRowNotice(null)
    try {
      const application = resolveServerPromptApplication(
        await getServerPromptDetail(prompt.id, expectedOwnerId)
      )
      if (application.kind === "system") {
        stage({ serverPromptId: prompt.id, title: prompt.name, systemText: application.content })
      } else {
        setRowNotice({ id: prompt.id, text: t("playground:instructions.serverNoInstructions", "This prompt has no instructions text") })
      }
    } catch {
      setRowNotice({ id: prompt.id, text: t("playground:instructions.serverLoadFailed", "Couldn't load this prompt from the server.") })
    }
  }

  const heading = t("playground:instructions.onServer", "On the server")
  return (
    <section aria-label={heading} className="mt-3">
      <h3 className="mb-2 text-xs font-medium text-text-muted">{heading}</h3>
      <ul className="max-h-[240px] space-y-2 overflow-y-auto pr-1">
        {rows.map((prompt) => (
          <li
            key={prompt.id}
            className="flex items-start justify-between gap-3 rounded-lg border border-border bg-surface p-3">
            <div className="min-w-0">
              <div className="font-medium">{prompt.name}</div>
              {rowNotice?.id === prompt.id ? (
                <div role="status" className="mt-0.5 text-sm text-text-muted">{rowNotice.text}</div>
              ) : null}
            </div>
            <Button size="small" type="primary" onClick={() => void use(prompt)}>
              {t("playground:instructions.use", "Use")}
            </Button>
          </li>
        ))}
      </ul>
    </section>
  )
}
