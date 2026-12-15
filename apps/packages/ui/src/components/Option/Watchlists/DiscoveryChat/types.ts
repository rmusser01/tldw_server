import type { SourceType } from "@/types/watchlists"
import type { ChatToolRecord } from "@/utils/chat-tools"

export type DiscoveryTargetWatchlist = {
  id: number
  name: string
  domain?: string | null
  objective?: string | null
  tags?: string[]
}

export type DiscoveryToolCapabilities = {
  canVerifyFeeds: boolean
  canWebSearch: boolean
  canManageWatchlists: boolean
}

export type DiscoveryToolset = {
  requestTools: ChatToolRecord[]
  chatNameToRawName: Map<string, string>
  rawNameToChatName: Map<string, string>
  capabilities: DiscoveryToolCapabilities
}

export type DiscoveryToolActivityStatus = "running" | "success" | "error"

export type DiscoveryToolActivity = {
  id: string
  chatName: string
  rawName: string
  label: string
  status: DiscoveryToolActivityStatus
  summary?: string
  error?: string
}

export type VerifiedFeedSampleHeadline = {
  title: string
  url?: string | null
  published?: string | null
}

export type VerifiedFeedCandidate = {
  resolvedUrl: string
  sourceType: SourceType
  suggestedName: string
  feedTitle: string | null
  itemCount: number
  headlines: VerifiedFeedSampleHeadline[]
  alreadyTracked: boolean
  added?: boolean
  adding?: boolean
}

export type DiscoveryChatMessage = {
  id: string
  role: "user" | "assistant"
  content: string
  createdAt: number
  toolActivities?: DiscoveryToolActivity[]
  verifiedFeeds?: VerifiedFeedCandidate[]
  discoveredFeeds?: string[]
  error?: string | null
}
