import React, { useCallback, useEffect, useRef, useState } from "react"
import { useTranslation } from "react-i18next"
import { Button, Table } from "antd"
import {
  API_KEY_NOT_SUSPENDED_CODE,
  isInteractiveRequiredError,
  listApiKeys,
  unsuspendApiKey,
  type UserApiKey
} from "@/services/auth-sessions"
import { errorCode } from "@/services/tldw/session-identity"

export const SuspendedApiKeys = ({
  formatTime,
  onCount
}: {
  formatTime: (iso: string) => string
  /** Reports how many suspended keys are listed, whenever that changes. */
  onCount?: (count: number) => void
}): JSX.Element | null => {
  const { t } = useTranslation(["settings", "common"])
  const [keys, setKeys] = useState<UserApiKey[]>([])
  const [status, setStatus] = useState("")
  const [busy, setBusy] = useState(false)
  const pendingRef = useRef(false)

  // Any load failure (403 for an unverified account included) leaves the section
  // hidden: a suspended key does not work, so nothing is lost until the next visit.
  const load = useCallback(async () => {
    try {
      const rows = await listApiKeys()
      setKeys(rows.filter((k) => k.suspended_at))
    } catch {
      setKeys([])
    }
  }, [])

  useEffect(() => {
    onCount?.(keys.length)
  }, [keys.length, onCount])

  useEffect(() => {
    void load()
  }, [load])

  const label = (k: UserApiKey) =>
    k.name || k.key_prefix || t("settings:activeSessions.keyUnnamed", "Unnamed key")

  const restore = async (k: UserApiKey) => {
    if (pendingRef.current) return
    pendingRef.current = true
    setBusy(true)
    setStatus("")
    try {
      await unsuspendApiKey(k.id)
      setKeys((rows) => rows.filter((r) => r.id !== k.id))
      setStatus(
        t("settings:activeSessions.keyRestored", {
          name: label(k),
          defaultValue: `Restored ${label(k)}. It works again.`
        })
      )
    } catch (error) {
      if (isInteractiveRequiredError(error)) {
        setStatus(
          t("settings:activeSessions.keyRestoreInteractive", "Sign in from a browser to restore API keys.")
        )
      } else if (errorCode(error) === API_KEY_NOT_SUSPENDED_CODE) {
        setStatus(
          t(
            "settings:activeSessions.keyRestoreGone",
            "That key was already restored or no longer exists. The list below is reloaded; restore any key still in it that you created."
          )
        )
        await load()
      } else {
        setStatus(t("settings:activeSessions.keyRestoreFailed", "Could not restore the key. Try again."))
      }
    } finally {
      pendingRef.current = false
      setBusy(false)
    }
  }

  if (keys.length === 0 && !status) return null
  // Two keys with one name get their prefix in the button's name, so a screen reader can tell them apart.
  const restoreName = (k: UserApiKey) =>
    k.name && k.key_prefix && keys.some((other) => other.id !== k.id && other.name === k.name)
      ? t("settings:activeSessions.keyRestoreAriaPrefixed", {
          name: k.name,
          prefix: k.key_prefix,
          defaultValue: `Restore ${k.name}, key ${k.key_prefix}`
        })
      : t("settings:activeSessions.keyRestoreAria", { name: label(k), defaultValue: `Restore ${label(k)}` })

  const columns = [
    {
      title: t("settings:activeSessions.keysColName", "Name"),
      key: "name",
      render: (_: unknown, k: UserApiKey) => <span className="font-medium">{label(k)}</span>
    },
    {
      title: t("settings:activeSessions.keysColKey", "Key"),
      dataIndex: "key_prefix",
      key: "prefix",
      render: (v: string | null) => v ?? "-"
    },
    {
      title: t("settings:activeSessions.keysColCreated", "Created"),
      dataIndex: "created_at",
      key: "created",
      render: (iso: string | null) => (iso ? <span title={iso}>{formatTime(iso)}</span> : "-")
    },
    {
      title: t("settings:activeSessions.keysColLastUsed", "Last used"),
      dataIndex: "last_used_at",
      key: "lastUsed",
      render: (iso: string | null) =>
        iso ? <span title={iso}>{formatTime(iso)}</span> : t("settings:activeSessions.keysNever", "Never")
    },
    {
      title: t("settings:activeSessions.keysColLastIp", "Last used from"),
      dataIndex: "last_used_ip",
      key: "ip",
      render: (ip: string | null) => ip ?? "-"
    },
    {
      title: <span className="sr-only">{t("settings:activeSessions.colActions", "Actions")}</span>,
      key: "actions",
      render: (_: unknown, k: UserApiKey) => (
        <Button
          size="small"
          disabled={busy}
          aria-label={restoreName(k)}
          onClick={() => void restore(k)}>
          {t("settings:activeSessions.keyRestore", "Restore")}
        </Button>
      )
    }
  ]

  // Once the last key is gone only the status line is left. It stays the same element in both states, so a
  // screen reader still announces the restore that emptied the list.
  const listed = keys.length > 0
  return (
    <section className="mt-8" aria-labelledby={listed ? "suspended-keys-heading" : undefined}>
      {listed && (
        <>
          <h3 id="suspended-keys-heading" className="text-lg font-semibold text-text">
            {t("settings:activeSessions.keysTitle", "Suspended API keys")}
          </h3>
          <p className="mt-1 text-sm text-text-muted">
            {t(
              "settings:activeSessions.keysIntro",
              "An account lock suspended these keys because they were created shortly before it. Restore only keys you created yourself. A suspended key does not work, so leave any you do not recognise as they are."
            )}
          </p>
        </>
      )}
      <p role="status" className="my-3 text-sm text-text-muted">
        {status}
      </p>
      {listed && (
        <div className="overflow-x-auto">
          <Table dataSource={keys} columns={columns} rowKey="id" pagination={false} size="small" />
        </div>
      )}
    </section>
  )
}

export default SuspendedApiKeys
