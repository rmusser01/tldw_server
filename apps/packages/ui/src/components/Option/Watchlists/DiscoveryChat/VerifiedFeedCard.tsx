import React, { useCallback, useEffect, useMemo, useRef, useState } from "react"
import { Button, Input, Tag } from "antd"
import { Check, ExternalLink, Plus, Rss } from "lucide-react"
import { useTranslation } from "react-i18next"
import { Badge } from "@/components/ui/primitives/Badge"
import type { SourceType } from "@/types/watchlists"
import type { VerifiedFeedCandidate } from "./types"
import {
  normalizeFeedUrlForComparison,
  sanitizeHttpUrl
} from "./verified-feed-extractor"

const SOURCE_TYPE_COLORS: Record<SourceType, string> = {
  rss: "blue",
  site: "green",
  forum: "purple"
}

export interface VerifiedFeedCardProps {
  candidate: VerifiedFeedCandidate
  nameValue?: string
  onNameChange?: (resolvedUrl: string, nextName: string) => void
  onAdd: (candidate: VerifiedFeedCandidate, customName: string) => void | Promise<unknown>
  disabled?: boolean
}

export const VerifiedFeedCard: React.FC<VerifiedFeedCardProps> = ({
  candidate,
  nameValue,
  onNameChange,
  onAdd,
  disabled = false
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const [localName, setLocalName] = useState(candidate.suggestedName)
  const prevUrlRef = useRef(candidate.resolvedUrl)
  const prevSuggestedRef = useRef(candidate.suggestedName)

  useEffect(() => {
    if (
      prevUrlRef.current !== candidate.resolvedUrl ||
      prevSuggestedRef.current !== candidate.suggestedName
    ) {
      prevUrlRef.current = candidate.resolvedUrl
      prevSuggestedRef.current = candidate.suggestedName
      setLocalName(candidate.suggestedName)
    }
  }, [candidate.resolvedUrl, candidate.suggestedName])

  const effectiveName = nameValue !== undefined ? nameValue : localName
  const safeResolvedUrl = useMemo(
    () => sanitizeHttpUrl(candidate.resolvedUrl),
    [candidate.resolvedUrl]
  )
  const headlines = useMemo(
    () => (Array.isArray(candidate.headlines) ? candidate.headlines.slice(0, 3) : []),
    [candidate.headlines]
  )

  const isAdded = Boolean(candidate.added)
  const isTracked = Boolean(candidate.alreadyTracked) || isAdded
  const isAdding = Boolean(candidate.adding)

  const sourceTypeLabel =
    candidate.sourceType === "site"
      ? t("watchlists:discoveryChat.sourceType.site", "Site")
      : candidate.sourceType === "forum"
        ? t("watchlists:discoveryChat.sourceType.forum", "Forum")
        : t("watchlists:discoveryChat.sourceType.rss", "RSS")

  const handleNameInputChange = (event: React.ChangeEvent<HTMLInputElement>) => {
    const nextValue = event.target.value
    setLocalName(nextValue)
    onNameChange?.(candidate.resolvedUrl, nextValue)
  }

  const handleAddClick = () => {
    if (isTracked || isAdding || disabled) return
    const finalName = effectiveName.trim() || candidate.suggestedName
    void onAdd(candidate, finalName)
  }

  return (
    <div
      className="rounded-lg border border-border bg-surface p-3 space-y-2.5"
      data-testid="discovery-verified-feed-card"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex flex-wrap items-center gap-1.5 min-w-0">
          <Tag
            color={SOURCE_TYPE_COLORS[candidate.sourceType] ?? "blue"}
            className="m-0 inline-flex items-center gap-1"
          >
            <Rss className="h-3 w-3" aria-hidden />
            <span>{sourceTypeLabel}</span>
          </Tag>
          {isAdded ? (
            <Badge variant="success">
              {t("watchlists:discoveryChat.added", "Added")}
            </Badge>
          ) : candidate.alreadyTracked ? (
            <Badge variant="secondary">
              {t(
                "watchlists:discoveryChat.alreadyInWatchlist",
                "Already in watchlist"
              )}
            </Badge>
          ) : null}
          <span className="text-xs text-text-muted">
            {t("watchlists:discoveryChat.itemCount", "{{count}} recent updates", {
              count: candidate.itemCount
            })}
          </span>
        </div>

        <Button
          size="small"
          type={isTracked ? "default" : "primary"}
          icon={isTracked ? <Check className="h-3.5 w-3.5" aria-hidden /> : <Plus className="h-3.5 w-3.5" aria-hidden />}
          loading={isAdding}
          disabled={disabled || isTracked || isAdding}
          onClick={handleAddClick}
          data-testid="discovery-add-verified-feed"
        >
          {isAdded
            ? t("watchlists:discoveryChat.addedToWatchlist", "Added to Watchlist")
            : t("watchlists:discoveryChat.addToWatchlist", "Add to Watchlist")}
        </Button>
      </div>

      {candidate.feedTitle && (
        <div className="text-sm font-medium text-text break-words">
          {candidate.feedTitle}
        </div>
      )}

      <div className="space-y-1">
        <Input
          size="small"
          value={effectiveName}
          onChange={handleNameInputChange}
          disabled={disabled || isTracked || isAdding}
          aria-label={t("watchlists:discoveryChat.feedNameLabel", "Feed name")}
          placeholder={candidate.suggestedName}
          data-testid="discovery-verified-feed-name-input"
        />

        <div className="text-xs text-text-muted break-all">
          {safeResolvedUrl ? (
            <a
              href={safeResolvedUrl}
              target="_blank"
              rel="noopener noreferrer"
              aria-label={t(
                "watchlists:discoveryChat.openFeedUrl",
                "Open feed URL: {{url}}",
                { url: safeResolvedUrl }
              )}
              className="inline-flex items-center gap-1 text-primary hover:underline"
            >
              <span>{safeResolvedUrl}</span>
              <ExternalLink className="h-3 w-3 shrink-0" aria-hidden />
            </a>
          ) : (
            <span>{candidate.resolvedUrl}</span>
          )}
        </div>
      </div>

      {headlines.length > 0 && (
        <div className="border-t border-border/70 pt-2 space-y-1">
          <div className="text-[11px] font-medium uppercase tracking-wide text-text-subtle">
            {t("watchlists:discoveryChat.headlinesHeading", "Sample updates")}
          </div>
          <ul className="m-0 list-none p-0 space-y-1">
            {headlines.map((headline, index) => {
              const safeHeadlineUrl = sanitizeHttpUrl(headline.url)
              return (
                <li
                  key={`${headline.title}-${index}`}
                  className="flex flex-wrap items-baseline justify-between gap-2 text-xs"
                >
                  <span className="min-w-0 flex-1 break-words text-text">
                    {safeHeadlineUrl ? (
                      <a
                        href={safeHeadlineUrl}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="text-text hover:text-primary hover:underline"
                      >
                        {headline.title}
                      </a>
                    ) : (
                      <span>{headline.title}</span>
                    )}
                  </span>
                  {headline.published && (
                    <span className="shrink-0 text-[11px] text-text-subtle">
                      {headline.published}
                    </span>
                  )}
                </li>
              )
            })}
          </ul>
        </div>
      )}
    </div>
  )
}

export interface VerifiedFeedCardListProps {
  verifiedFeeds?: VerifiedFeedCandidate[]
  discoveredFeeds?: string[]
  onAdd: (candidate: VerifiedFeedCandidate, customName: string) => void | Promise<unknown>
  onAddAll: (candidates: VerifiedFeedCandidate[], nameOverrides: Record<string, string>) => void | Promise<unknown>
  onTestDiscoveredFeed: (url: string) => void | Promise<unknown>
  disabled?: boolean
}

export const VerifiedFeedCardList: React.FC<VerifiedFeedCardListProps> = ({
  verifiedFeeds = [],
  discoveredFeeds = [],
  onAdd,
  onAddAll,
  onTestDiscoveredFeed,
  disabled = false
}) => {
  const { t } = useTranslation(["watchlists", "common"])
  const [nameOverrides, setNameOverrides] = useState<Record<string, string>>({})
  const [addingAll, setAddingAll] = useState(false)
  const [testingUrls, setTestingUrls] = useState<Record<string, boolean>>({})

  const handleNameChange = useCallback((resolvedUrl: string, nextName: string) => {
    const key = normalizeFeedUrlForComparison(resolvedUrl) || resolvedUrl
    setNameOverrides((prev) => {
      if (prev[key] === nextName) return prev
      return {
        ...prev,
        [key]: nextName
      }
    })
  }, [])

  const unaddedCandidates = useMemo(
    () => verifiedFeeds.filter((c) => !c.alreadyTracked && !c.added),
    [verifiedFeeds]
  )

  const unverifiedDiscoveredUrls = useMemo(() => {
    const verifiedKeys = new Set(
      verifiedFeeds.map((candidate) =>
        normalizeFeedUrlForComparison(candidate.resolvedUrl)
      )
    )
    const seenKeys = new Set<string>()
    const result: string[] = []
    for (const rawUrl of discoveredFeeds) {
      const safeUrl = sanitizeHttpUrl(rawUrl)
      if (!safeUrl) continue
      const normKey = normalizeFeedUrlForComparison(safeUrl)
      if (verifiedKeys.has(normKey) || seenKeys.has(normKey)) continue
      seenKeys.add(normKey)
      result.push(safeUrl)
    }
    return result
  }, [discoveredFeeds, verifiedFeeds])

  const anyCandidateAdding = verifiedFeeds.some((candidate) =>
    Boolean(candidate.adding)
  )

  const handleAddAllClick = async () => {
    if (unaddedCandidates.length < 2 || addingAll || anyCandidateAdding || disabled) {
      return
    }
    setAddingAll(true)
    try {
      await onAddAll(unaddedCandidates, nameOverrides)
    } finally {
      setAddingAll(false)
    }
  }

  const handleTestDiscoveredClick = async (safeUrl: string) => {
    const normKey = normalizeFeedUrlForComparison(safeUrl)
    if (testingUrls[normKey] || disabled) return
    setTestingUrls((prev) => ({ ...prev, [normKey]: true }))
    try {
      await onTestDiscoveredFeed(safeUrl)
    } finally {
      setTestingUrls((prev) => {
        const next = { ...prev }
        delete next[normKey]
        return next
      })
    }
  }

  if (verifiedFeeds.length === 0 && unverifiedDiscoveredUrls.length === 0) {
    return null
  }

  return (
    <div className="mt-2 space-y-2">
      {unaddedCandidates.length >= 2 && (
        <div className="flex justify-end">
          <Button
            type="primary"
            size="small"
            icon={<Plus className="h-3.5 w-3.5" aria-hidden />}
            loading={addingAll || anyCandidateAdding}
            disabled={disabled || addingAll || anyCandidateAdding}
            onClick={() => void handleAddAllClick()}
            data-testid="discovery-add-all-verified"
          >
            {t(
              "watchlists:discoveryChat.addAllVerified",
              "Add all verified ({{count}})",
              { count: unaddedCandidates.length }
            )}
          </Button>
        </div>
      )}

      {verifiedFeeds.map((candidate) => {
        const normKey = normalizeFeedUrlForComparison(candidate.resolvedUrl)
        return (
          <VerifiedFeedCard
            key={normKey}
            candidate={candidate}
            nameValue={
              nameOverrides[candidate.resolvedUrl] ?? nameOverrides[normKey]
            }
            onNameChange={handleNameChange}
            onAdd={onAdd}
            disabled={disabled}
          />
        )
      })}

      {unverifiedDiscoveredUrls.length > 0 && (
        <div className="space-y-1 pt-1">
          <div className="text-xs font-medium text-text-muted">
            {t(
              "watchlists:discoveryChat.discoveredFeedsLabel",
              "Discovered feeds to test"
            )}
          </div>
          <div className="flex flex-wrap gap-1.5">
            {unverifiedDiscoveredUrls.map((safeUrl) => {
              const normKey = normalizeFeedUrlForComparison(safeUrl)
              const isTesting = Boolean(testingUrls[normKey])
              return (
                <Button
                  key={normKey}
                  size="small"
                  loading={isTesting}
                  disabled={disabled || isTesting}
                  title={safeUrl}
                  onClick={() => void handleTestDiscoveredClick(safeUrl)}
                  data-testid="discovery-test-discovered-feed"
                  className="inline-flex max-w-full items-center gap-1.5"
                >
                  <span className="font-medium">
                    {t("watchlists:discoveryChat.testAndAdd", "Test & Add")}
                  </span>
                  <span className="max-w-[200px] truncate text-xs text-text-muted">
                    {safeUrl}
                  </span>
                </Button>
              )
            })}
          </div>
        </div>
      )}
    </div>
  )
}
