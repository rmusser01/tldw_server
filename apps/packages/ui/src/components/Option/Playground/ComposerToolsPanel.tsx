import React from "react"
import { useTranslation } from "react-i18next"
import { thisChatHint, type ToolsRowId } from "./tools-rows"

type Props = {
  thisChat: React.ReactNode
  nextMessage: React.ReactNode
  temporary: boolean
  onOpenAdvancedSettings: () => void
  onOpenNewChatDefaults: () => void
}

/** Moves focus to a Tools row's first enabled control, or to the row itself when none is enabled. */
export function focusToolsRow(id: ToolsRowId): void {
  const row = document.querySelector<HTMLElement>(`[data-tools-row="${id}"]`)
  if (!row) return
  const control = row.querySelector<HTMLElement>(
    'button:not(:disabled), [role="switch"]:not([disabled]):not([aria-disabled="true"])'
  )
  ;(control ?? row).focus()
}

/** A chip's body: opens Tools if it is closed, then focuses the row once the panel has rendered. */
export function useOpenToolsRow(open: boolean, setOpen: (open: boolean) => void): (id: ToolsRowId) => void {
  return React.useCallback(
    (id: ToolsRowId) => {
      if (!open) setOpen(true)
      requestAnimationFrame(() => focusToolsRow(id))
    },
    [open, setOpen]
  )
}

/** Tools: rows grouped by how long they last, and two footer links. */
export const ComposerToolsPanel: React.FC<Props> = ({
  thisChat,
  nextMessage,
  temporary,
  onOpenAdvancedSettings,
  onOpenNewChatDefaults
}) => {
  const { t } = useTranslation(["playground"])
  const thisChatId = React.useId()
  const nextMessageId = React.useId()
  const link = "text-left text-sm text-primaryStrong dark:text-primary underline-offset-2 hover:underline focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
  return (
    <div className="space-y-4 px-2">
      <section role="group" aria-labelledby={thisChatId}>
        <h2 id={thisChatId} className="text-sm font-semibold text-text">
          {t("playground:composer.tools.thisChat", "This chat")}
        </h2>
        <p className="text-xs text-text-muted">{thisChatHint(temporary, t)}</p>
        <div className="mt-1 grid gap-1 md:grid-cols-2">{thisChat}</div>
      </section>
      <section role="group" aria-labelledby={nextMessageId}>
        <h2 id={nextMessageId} className="text-sm font-semibold text-text">
          {t("playground:composer.tools.nextMessage", "Next message only")}
        </h2>
        <p className="text-xs text-text-muted">
          {t("playground:composer.tools.nextMessageHint", "Turns off after you send")}
        </p>
        <div className="mt-1 grid gap-1 md:grid-cols-2">{nextMessage}</div>
      </section>
      <div className="flex flex-wrap gap-x-6 gap-y-2 border-t border-border pt-3">
        <div>
          <button type="button" onClick={onOpenAdvancedSettings} className={link}>
            {t("playground:composer.tools.advancedSettings", "Advanced model settings")}
          </button>
          <p className="text-xs text-text-muted">
            {t("playground:composer.tools.advancedSettingsHint", "Context window, sampling, request overrides")}
          </p>
        </div>
        <div>
          <button type="button" onClick={onOpenNewChatDefaults} className={link}>
            {t("playground:composer.tools.newChatDefaults", "Defaults for new chats")}
          </button>
          <p className="text-xs text-text-muted">
            {t("playground:composer.tools.newChatDefaultsHint", "Markdown formatting, default instructions and more · Settings")}
          </p>
        </div>
      </div>
    </div>
  )
}
