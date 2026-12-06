import React from "react"
import { useTranslation } from "react-i18next"
import { Button, Spin } from "antd"
import { BookMarked, RefreshCw } from "lucide-react"
import { tldwClient } from "@/services/tldw/TldwApiClient"

interface ZoteroAccount {
  id: number | string
  display_name?: string
  provider?: string
}

interface ZoteroCollectionItem {
  id: string
  name: string
  path?: string
}

interface ZoteroLibrarySectionProps {
  onImported?: () => void
  setError: (error: string | null) => void
}

export const ZoteroLibrarySection: React.FC<ZoteroLibrarySectionProps> = ({
  onImported,
  setError
}) => {
  const { t } = useTranslation(["playground", "common"])
  const [loading, setLoading] = React.useState(false)
  const [accounts, setAccounts] = React.useState<ZoteroAccount[]>([])
  const [collections, setCollections] = React.useState<ZoteroCollectionItem[]>([])
  const [importingId, setImportingId] = React.useState<string | null>(null)
  const [connecting, setConnecting] = React.useState(false)
  const [unavailable, setUnavailable] = React.useState(false)

  const loadZoteroState = React.useCallback(async () => {
    setLoading(true)
    try {
      const accountsRes = await tldwClient.fetchWithAuth("/api/v1/connectors/accounts", {
        method: "GET"
      })
      if (!accountsRes.ok) {
        setUnavailable(true)
        return
      }
      const accountsJson = await accountsRes.json()
      const allAccounts = Array.isArray(accountsJson?.accounts)
        ? accountsJson.accounts
        : Array.isArray(accountsJson)
          ? accountsJson
          : []
      const zoteroAccounts = allAccounts.filter(
        (acc: any) => String(acc?.provider || "").toLowerCase() === "zotero"
      )
      setAccounts(zoteroAccounts)
      setUnavailable(false)

      if (zoteroAccounts.length > 0) {
        const browseRes = await tldwClient.fetchWithAuth(
          `/api/v1/connectors/providers/zotero/sources/browse?account_id=${encodeURIComponent(String(zoteroAccounts[0].id))}`,
          { method: "GET" }
        )
        if (browseRes.ok) {
          const browseJson = await browseRes.json()
          const items = Array.isArray(browseJson?.items)
            ? browseJson.items
            : Array.isArray(browseJson?.collections)
              ? browseJson.collections
              : []
          setCollections(
            items.map((item: any) => ({
              id: String(item.id ?? item.remote_id ?? ""),
              name: String(item.name ?? item.title ?? "Collection"),
              path: typeof item.path === "string" ? item.path : undefined
            }))
          )
        }
      }
    } catch {
      setUnavailable(true)
    } finally {
      setLoading(false)
    }
  }, [])

  React.useEffect(() => {
    void loadZoteroState()
  }, [loadZoteroState])

  const handleConnectZotero = async () => {
    setConnecting(true)
    setError(null)
    try {
      const res = await tldwClient.fetchWithAuth(
        "/api/v1/connectors/providers/zotero/authorize",
        { method: "POST" }
      )
      if (!res.ok) {
        throw new Error(`Zotero authorization failed (${res.status})`)
      }
      const payload = await res.json()
      const authUrl =
        typeof payload?.auth_url === "string" && payload.auth_url.trim()
          ? payload.auth_url.trim()
          : typeof payload?.authorize_url === "string" && payload.authorize_url.trim()
            ? payload.authorize_url.trim()
            : ""
      if (!authUrl) {
        throw new Error(
          t(
            "playground:sources.zoteroMissingAuthUrl",
            "Zotero authorization URL was not returned by the server."
          )
        )
      }
      window.open(authUrl, "_blank", "noopener,noreferrer")
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : t("playground:sources.zoteroConnectFailed", "Could not start Zotero OAuth connection.")
      )
    } finally {
      setConnecting(false)
    }
  }

  const handleImportCollection = async (collection: ZoteroCollectionItem) => {
    const account = accounts[0]
    if (!account) return
    setImportingId(collection.id)
    setError(null)
    try {
      const linkRes = await tldwClient.fetchWithAuth("/api/v1/connectors/sources", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          account_id: account.id,
          provider: "zotero",
          remote_id: collection.id,
          type: "collection",
          path: collection.path || collection.name
        })
      })
      if (!linkRes.ok) {
        throw new Error(`Failed to link Zotero collection (${linkRes.status})`)
      }
      const linked = await linkRes.json()
      const sourceId = linked?.id ?? linked?.source_id
      if (sourceId) {
        await tldwClient.fetchWithAuth(
          `/api/v1/connectors/sources/${encodeURIComponent(String(sourceId))}/import`,
          { method: "POST" }
        )
      }
      onImported?.()
    } catch (err) {
      setError(
        err instanceof Error
          ? err.message
          : t("playground:sources.zoteroImportFailed", "Failed to import Zotero collection.")
      )
    } finally {
      setImportingId(null)
    }
  }

  return (
    <div
      data-testid="zotero-library-section"
      className="rounded-lg border border-border bg-surface2/40 p-3 text-xs"
    >
      <div className="flex items-center justify-between gap-2">
        <span className="inline-flex items-center gap-1.5 font-semibold text-text">
          <BookMarked className="h-3.5 w-3.5 text-primary" aria-hidden="true" />
          {t("playground:sources.zoteroLibrary", "Zotero Reference Library")}
        </span>
        <Button
          size="small"
          type="text"
          icon={<RefreshCw className="h-3 w-3" />}
          onClick={() => void loadZoteroState()}
          loading={loading}
          aria-label={t("playground:sources.refreshZotero", "Refresh Zotero")}
        />
      </div>

      {loading ? (
        <div className="py-3 text-center">
          <Spin size="small" />
        </div>
      ) : unavailable ? (
        <p className="mt-1 text-text-muted">
          {t(
            "playground:sources.zoteroUnavailable",
            "Zotero connector is not enabled on this server yet. Enable external connectors in server settings to sync collections."
          )}
        </p>
      ) : accounts.length === 0 ? (
        <div className="mt-2 flex flex-wrap items-center justify-between gap-2">
          <p className="text-text-muted">
            {t(
              "playground:sources.zoteroConnectPrompt",
              "Connect your Zotero account to browse and import scholarly collections."
            )}
          </p>
          <Button
            size="small"
            type="primary"
            loading={connecting}
            onClick={() => void handleConnectZotero()}
          >
            {t("playground:sources.connectZotero", "Connect Zotero")}
          </Button>
        </div>
      ) : collections.length === 0 ? (
        <p className="mt-1 text-text-muted">
          {t("playground:sources.zoteroNoCollections", "No Zotero collections found.")}
        </p>
      ) : (
        <ul className="mt-2 max-h-36 space-y-1 overflow-y-auto">
          {collections.map((col) => (
            <li
              key={col.id}
              className="flex items-center justify-between gap-2 rounded border border-border bg-surface px-2 py-1.5"
            >
              <span className="truncate font-medium text-text">{col.name}</span>
              <Button
                size="small"
                loading={importingId === col.id}
                onClick={() => void handleImportCollection(col)}
              >
                {t("playground:sources.importCollection", "Import")}
              </Button>
            </li>
          ))}
        </ul>
      )}
    </div>
  )
}

export default ZoteroLibrarySection
