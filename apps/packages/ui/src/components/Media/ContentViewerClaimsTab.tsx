import React, { useCallback, useEffect, useState } from 'react'
import { Button, Spin, Tag, message } from 'antd'
import { ExternalLink, RefreshCw, ShieldCheck, Sparkles } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { tldwClient } from '@/services/tldw/TldwApiClient'

export interface MediaClaimRecord {
  id?: number | string
  claim_id?: number | string
  claim_text?: string
  text?: string
  review_status?: string | null
  verification_status?: string | null
  status?: string | null
  confidence?: number | null
  extractor?: string | null
  created_at?: string | null
}

interface ContentViewerClaimsTabProps {
  mediaId: number
  mediaTitle: string
  active: boolean
  onNavigate?: (path: string) => void
}

const normalizeClaimsResponse = (raw: any): MediaClaimRecord[] => {
  if (Array.isArray(raw)) return raw
  if (Array.isArray(raw?.claims)) return raw.claims
  if (Array.isArray(raw?.items)) return raw.items
  if (Array.isArray(raw?.data)) return raw.data
  return []
}

const resolveStatusColor = (status?: string | null): string => {
  const normalized = String(status || '').toLowerCase()
  if (normalized.includes('support') || normalized.includes('verif') || normalized === 'approved') {
    return 'success'
  }
  if (normalized.includes('refut') || normalized.includes('contradict') || normalized === 'rejected') {
    return 'error'
  }
  if (normalized.includes('contest') || normalized.includes('flag') || normalized.includes('uncertain')) {
    return 'warning'
  }
  return 'default'
}

export const ContentViewerClaimsTab: React.FC<ContentViewerClaimsTabProps> = ({
  mediaId,
  mediaTitle,
  active,
  onNavigate
}) => {
  const { t } = useTranslation(['review', 'common'])
  const navigateTo = useCallback(
    (path: string) => {
      if (onNavigate) {
        onNavigate(path)
        return
      }
      if (typeof window !== 'undefined') {
        window.location.assign(path)
      }
    },
    [onNavigate]
  )
  const [claims, setClaims] = useState<MediaClaimRecord[]>([])
  const [loading, setLoading] = useState(false)
  const [loadedForMediaId, setLoadedForMediaId] = useState<number | null>(null)
  const [error, setError] = useState<string | null>(null)
  const [rebuilding, setRebuilding] = useState(false)
  const [verifyingId, setVerifyingId] = useState<string | null>(null)
  const [fvaResults, setFvaResults] = useState<Record<string, { status: string; rationale?: string }>>({})

  const fetchClaims = useCallback(async () => {
    setLoading(true)
    setError(null)
    try {
      const response = await tldwClient.getMediaClaims(mediaId, { limit: 100, offset: 0 })
      setClaims(normalizeClaimsResponse(response))
      setLoadedForMediaId(mediaId)
    } catch (err: any) {
      setError(err?.message || t('review:claims.loadFailed', 'Could not load extracted claims.'))
    } finally {
      setLoading(false)
    }
  }, [mediaId, t])

  useEffect(() => {
    setClaims([])
    setLoadedForMediaId(null)
    setError(null)
    setFvaResults({})
  }, [mediaId])

  useEffect(() => {
    if (!active || loadedForMediaId === mediaId) return
    void fetchClaims()
  }, [active, fetchClaims, loadedForMediaId, mediaId])

  const handleRebuildClaims = async () => {
    setRebuilding(true)
    try {
      await tldwClient.rebuildMediaClaims(mediaId)
      message.success(
        t('review:claims.rebuildQueued', 'Claims extraction queued for this item.')
      )
      await fetchClaims()
    } catch (err: any) {
      message.error(
        err?.message || t('review:claims.rebuildFailed', 'Failed to queue claims extraction.')
      )
    } finally {
      setRebuilding(false)
    }
  }

  const handleVerifyClaim = async (claim: MediaClaimRecord, key: string) => {
    const text = String(claim.claim_text || claim.text || '').trim()
    if (!text) return
    setVerifyingId(key)
    try {
      const claimIdNum = Number(claim.id ?? claim.claim_id)
      const res = await tldwClient.verifyClaimFva({
        claims: [
          {
            text,
            ...(Number.isFinite(claimIdNum) && claimIdNum > 0 ? { claim_id: claimIdNum } : {})
          }
        ],
        query: mediaTitle || text,
        sources: ['media_db'],
        top_k: 8
      })
      const firstResult =
        (Array.isArray(res?.results) ? res.results[0] : null) ||
        (Array.isArray(res?.verifications) ? res.verifications[0] : null) ||
        res
      const verdict = String(
        firstResult?.status ||
          firstResult?.verdict ||
          firstResult?.verification_status ||
          'checked'
      )
      const rationale =
        typeof firstResult?.rationale === 'string'
          ? firstResult.rationale
          : typeof firstResult?.explanation === 'string'
            ? firstResult.explanation
            : undefined
      setFvaResults((prev) => ({
        ...prev,
        [key]: { status: verdict, rationale }
      }))
      message.success(
        t('review:claims.verifiedToast', 'Verification finished: {{status}}', {
          status: verdict
        })
      )
    } catch (err: any) {
      message.error(
        err?.message || t('review:claims.verifyFailed', 'Claim verification failed.')
      )
    } finally {
      setVerifyingId(null)
    }
  }

  return (
    <div className="space-y-3" data-testid="media-claims-tab-panel">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="text-xs font-medium text-text">
          {t('review:claims.title', 'Structured Claims')} ({claims.length})
        </div>
        <div className="flex flex-wrap items-center gap-1.5">
          <Button
            size="small"
            icon={<Sparkles className="h-3 w-3" />}
            loading={rebuilding}
            onClick={() => void handleRebuildClaims()}
            data-testid="media-claims-rebuild-button"
          >
            {claims.length > 0
              ? t('review:claims.rebuild', 'Rebuild')
              : t('review:claims.extract', 'Extract claims')}
          </Button>
          <Button
            size="small"
            icon={<RefreshCw className="h-3 w-3" />}
            onClick={() => void fetchClaims()}
            aria-label={t('review:claims.refresh', 'Refresh claims')}
          />
          <Button
            size="small"
            type="link"
            icon={<ExternalLink className="h-3 w-3" />}
            onClick={() => navigateTo(`/claims-review?media_id=${encodeURIComponent(String(mediaId))}`)}
          >
            {t('review:claims.openReview', 'Claims Review')}
          </Button>
        </div>
      </div>

      {loading ? (
        <div className="flex items-center justify-center py-6">
          <Spin size="small" />
        </div>
      ) : error ? (
        <div className="rounded-md border border-danger/40 bg-danger/10 p-2.5 text-xs text-danger">
          {error}
        </div>
      ) : claims.length === 0 ? (
        <div className="rounded-md border border-border bg-surface2/50 p-3 text-xs text-text-muted space-y-2">
          <p className="m-0">
            {t(
              'review:claims.empty',
              'No structured claims have been extracted for this item yet.'
            )}
          </p>
        </div>
      ) : (
        <ul className="space-y-2 max-h-96 overflow-y-auto pr-0.5">
          {claims.map((claim, idx) => {
            const key = String(claim.id ?? claim.claim_id ?? idx)
            const claimText = String(claim.claim_text || claim.text || '').trim()
            const fva = fvaResults[key]
            const badgeStatus =
              fva?.status || claim.verification_status || claim.review_status || claim.status || 'unverified'
            return (
              <li
                key={key}
                className="rounded-md border border-border bg-surface p-2.5 space-y-1.5"
              >
                <p className="m-0 text-xs text-text leading-relaxed">{claimText}</p>
                {fva?.rationale && (
                  <p className="m-0 text-[11px] text-text-muted">{fva.rationale}</p>
                )}
                <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
                  <div className="flex items-center gap-1.5">
                    <Tag color={resolveStatusColor(badgeStatus)} className="m-0 text-[10px]">
                      {badgeStatus}
                    </Tag>
                    {typeof claim.confidence === 'number' && Number.isFinite(claim.confidence) && (
                      <span className="text-[10px] text-text-muted">
                        {Math.round(claim.confidence * 100)}%
                      </span>
                    )}
                  </div>
                  <Button
                    size="small"
                    type="text"
                    icon={<ShieldCheck className="h-3 w-3" />}
                    loading={verifyingId === key}
                    onClick={() => void handleVerifyClaim(claim, key)}
                    className="text-[11px]"
                  >
                    {t('review:claims.verifyFva', 'Verify (FVA)')}
                  </Button>
                </div>
              </li>
            )
          })}
        </ul>
      )}
    </div>
  )
}
