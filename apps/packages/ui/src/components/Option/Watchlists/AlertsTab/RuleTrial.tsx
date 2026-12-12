import React, { useState } from "react"
import { Button } from "antd"
import { useTranslation } from "react-i18next"
import { previewContentAlertRule, type ContentAlertPreview } from "@/services/watchlist-alert-preview"
import type { WatchlistContentAlertRuleCreate } from "@/types/watchlists"

export const RuleTrial = ({ watchlistId, draft }: {
  watchlistId: number
  draft: WatchlistContentAlertRuleCreate
}) => {
  const { t } = useTranslation("watchlists")
  const [result, setResult] = useState<ContentAlertPreview>()
  const [busy, setBusy] = useState(false)
  const [failed, setFailed] = useState(false)
  const run = async () => {
    setBusy(true)
    setFailed(false)
    setResult(undefined)
    try {
      setResult(await previewContentAlertRule(watchlistId, { ...draft, name: draft.name || "Preview" }))
    } catch {
      setFailed(true)
    } finally {
      setBusy(false)
    }
  }

  return (
    <div className="mt-3 space-y-2 text-sm">
      <Button disabled={!draft.pattern || busy} loading={busy} onClick={() => void run()}>
        {t("alerts.trial.action", "Test on recent items")}
      </Button>
      <p>{t("alerts.trial.limit", "Tests up to 50 recently collected items. No rule, inbox entry or notification is created.")}</p>
      {failed && <p role="alert">{t("alerts.trial.error", "Could not run the test. Check the pattern, simplify any regex and retry.")}</p>}
      <div role="status">
        {result && <>
          <p>{t("alerts.trial.counts", "{{checked}} checked · {{eligible}} in scope · {{matched}} matched", {
            checked: result.checked, eligible: result.eligible, matched: result.matched
          })}</p>
          {!result.checked ? t("alerts.trial.empty", "No recent input. Check monitor runs in Activity.")
            : !result.eligible ? t("alerts.trial.scope", "No sampled feeds meet these restrictions. Check tags and feed IDs.")
              : !result.matched ? t("alerts.trial.quiet", "No matches in this sample. Try a shorter phrase or Contains.")
                : result.examples.map(example => (
                  <div key={example.item_id} className="mt-2 break-words">
                    <strong>{example.title || `#${example.item_id}`}</strong>
                    <p>{example.snippet}</p>
                  </div>
                ))}
        </>}
      </div>
    </div>
  )
}
