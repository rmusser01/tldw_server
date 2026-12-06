import { tldwClient } from "@/services/tldw/TldwApiClient"

export const fetchResearchDiscoverySources = () =>
  tldwClient.fetchWithAuth("/api/v1/research/sources", { method: "GET" })

export const searchResearchDiscoveryPapers = (payload: {
  query: string
  source_ids: string[]
  total_limit: number
}) =>
  tldwClient.fetchWithAuth("/api/v1/research/discovery/search", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  })

export const ingestArxivPaper = (arxivId: string, performChunking = true) => {
  const params = new URLSearchParams({
    arxiv_id: arxivId,
    perform_chunking: performChunking ? "true" : "false"
  })
  return tldwClient.fetchWithAuth(
    `/api/v1/paper-search/arxiv/ingest?${params.toString()}`,
    { method: "POST" }
  )
}

export const ingestPaperByDoi = (doi: string, performChunking = true) => {
  const params = new URLSearchParams({
    doi,
    perform_chunking: performChunking ? "true" : "false"
  })
  return tldwClient.fetchWithAuth(
    `/api/v1/paper-search/ingest/by-doi?${params.toString()}`,
    { method: "POST" }
  )
}

export const fetchConnectorAccounts = () =>
  tldwClient.fetchWithAuth("/api/v1/connectors/accounts", { method: "GET" })

export const browseZoteroSources = (accountId: number | string) =>
  tldwClient.fetchWithAuth(
    `/api/v1/connectors/providers/zotero/sources/browse?account_id=${encodeURIComponent(String(accountId))}`,
    { method: "GET" }
  )

export const authorizeZoteroConnector = () =>
  tldwClient.fetchWithAuth("/api/v1/connectors/providers/zotero/authorize", {
    method: "POST"
  })

export const linkZoteroCollectionSource = (payload: {
  account_id: number | string
  provider: "zotero"
  remote_id: string
  type: "collection"
  path: string
}) =>
  tldwClient.fetchWithAuth("/api/v1/connectors/sources", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload)
  })

export const triggerConnectorSourceImport = (sourceId: number | string) =>
  tldwClient.fetchWithAuth(
    `/api/v1/connectors/sources/${encodeURIComponent(String(sourceId))}/import`,
    { method: "POST" }
  )
