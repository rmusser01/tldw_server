import React, { useEffect, useState, useSyncExternalStore } from "react"
import { useTranslation } from "react-i18next"
import { resolveRecipePersistenceOwnerView } from "@/services/recipe-persistence-uncertainty"
import { getWatchlistsAccountGeneration, watchWatchlistsAccountChanges } from "@/services/watchlists-account-boundary"

interface DraftOptions<T extends object> {
  open: boolean
  watchlistId?: number | null
  editor: "alerts" | "reports" | "briefing"
  recordId?: number | string | null
  busy?: boolean
  /** Return only allowlisted fields without credentials, delivery consent or action state. */
  getDraft: () => T
  /** Validate the stored data before applying it. Return false on invalid input. */
  restore: (draft: T) => boolean | void
}

const lifetime = 24 * 60 * 60 * 1000
const sensitive = /(?:https?:\/\/[^/\s"]+@|[?&](?:key|(?:x-amz-|x-goog-)?signature|token|sig)=|(?:password|secret|token|authorization|api[-_ ]?key|access[-_ ]?token|refresh[-_ ]?token)["' ]*[:=]|bearer\s+\S+|\bsk-[\w-]{12,}|-----BEGIN .*PRIVATE KEY-----)/i

function readDraft(key: string) {
  const raw = sessionStorage.getItem(key)
  if (!raw) return null
  try {
    const { savedAt, data } = JSON.parse(raw)
    const age = Date.now() - savedAt
    if (Number.isFinite(savedAt) && age >= 0 && age < lifetime &&
        data && typeof data === "object" && !Array.isArray(data) && !sensitive.test(raw)) {
      return { savedAt: savedAt as number, data }
    }
  } catch {
    // An interrupted or invalid write cannot be restored.
  }
  sessionStorage.removeItem(key)
  return null
}

/** A user-requested snapshot. Opening an editor never persists or applies its values. */
export function useWatchlistDraft<T extends object>({
  open, watchlistId, editor, recordId, busy, getDraft, restore
}: DraftOptions<T>) {
  const { t } = useTranslation(["watchlists"])
  const generation = useSyncExternalStore(watchWatchlistsAccountChanges, getWatchlistsAccountGeneration, () => 0)
  const scope = open && watchlistId && Number.isSafeInteger(watchlistId) && watchlistId > 0
    ? JSON.stringify([generation, watchlistId, editor, recordId ?? null]) : null
  const [snapshot, setSnapshot] = useState<{ scope: string; key: string; savedAt?: number }>()
  const [notice, setNotice] = useState("")
  const unavailable = t("watchlists:draft.unavailable", "Draft storage unavailable. Keep this editor open to retain changes.")

  useEffect(() => {
    setSnapshot(undefined)
    setNotice("")
    if (!scope) return
    let retired = false
    // Same server, organization and authenticated principal digest used by prompt drafts.
    void resolveRecipePersistenceOwnerView().then((owner) => {
      if (retired || generation !== getWatchlistsAccountGeneration()) return
      if (!owner?.ownerId || sensitive.test(String(recordId ?? ""))) {
        setNotice(unavailable)
        return
      }
      const key = "watchlists:draft:v1:" + JSON.stringify([owner.ownerId, watchlistId, editor, recordId ?? null])
      setSnapshot({ scope, key, savedAt: readDraft(key)?.savedAt })
    }).catch(() => {
      if (!retired) setNotice(unavailable)
    })
    return () => { retired = true }
  }, [scope, generation, editor, watchlistId, recordId, unavailable])

  const active = snapshot?.scope === scope ? snapshot : undefined
  const discard = () => {
    if (!active || generation !== getWatchlistsAccountGeneration()) return
    try {
      sessionStorage.removeItem(active.key)
      setSnapshot({ ...active, savedAt: undefined })
      setNotice("")
    } catch {
      setNotice(unavailable)
    }
  }
  const save = () => {
    if (!active || generation !== getWatchlistsAccountGeneration()) return
    try {
      const savedAt = Date.now()
      const value = JSON.stringify({ savedAt, data: getDraft() })
      if (sensitive.test(value)) {
        setNotice(t("watchlists:draft.unsafe", "Remove credentials or private links before saving a draft."))
        return
      }
      sessionStorage.setItem(active.key, value)
      setSnapshot({ ...active, savedAt })
      setNotice("")
    } catch {
      setNotice(unavailable)
    }
  }
  const resume = () => {
    if (!active || generation !== getWatchlistsAccountGeneration()) return
    try {
      const stored = readDraft(active.key)
      if (!stored || restore(stored.data) === false) {
        discard()
        setNotice(t("watchlists:draft.invalid", "This draft expired or is no longer valid."))
        return
      }
      setNotice(t("watchlists:draft.restored", "Draft restored. Review your changes before submitting."))
    } catch {
      setNotice(unavailable)
    }
  }
  const buttonClass = "min-h-11 rounded px-2 text-sm underline underline-offset-4"
  const controls = scope && (active || notice) ? (
    <div className="text-sm text-text">
      {active && <>
        <p>{t("watchlists:draft.notice", "Saved drafts stay in this browser tab for up to 24 hours. Leave out secrets.")}</p>
        <div className="flex flex-wrap gap-1">
          <button type="button" className={buttonClass} onClick={save} disabled={busy}>
            {t("watchlists:draft.save", "Save draft in this tab")}
          </button>
          {active.savedAt != null && <>
            <button type="button" className={buttonClass} onClick={resume} disabled={busy}>
              {t("watchlists:draft.resume", "Resume draft")}
            </button>
            <button type="button" className={buttonClass} onClick={discard} disabled={busy}>
              {t("watchlists:draft.discard", "Discard draft")}
            </button>
          </>}
        </div>
      </>}
      <p role="status">
        {active?.savedAt != null && t("watchlists:draft.saved", "Draft saved {{date}}.", { date: new Date(active.savedAt).toLocaleString() })} {notice}
      </p>
    </div>
  ) : null
  return { controls, discard }
}
