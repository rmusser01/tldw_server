import React, { useCallback, useEffect, useRef, useState } from 'react'
import { Button, message } from 'antd'
import { ExternalLink, Loader2, RefreshCw, ShieldCheck, Sparkles } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { Badge, type BadgeVariant } from '@/components/ui/primitives/Badge'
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

const DANGER_CLAIM_STATUSES = new Set([
  'refuted',
  'contradicted',
  'false',
  'rejected',
  'unsupported',
  'disputed',
  'debunked',
  'incorrect',
  'failed'
])

const NEUTRAL_CLAIM_STATUSES = new Set([
  '',
  'unverified',
  'not_verified',
  'pending',
  'unreviewed',
  'unknown',
  'none',
  'not_checked'
])

const WARNING_CLAIM_STATUSES = new Set([
  'contested',
  'flagged',
  'uncertain',
  'needs_review',
  'partial',
  'partially_supported',
  'mixed',
  'inconclusive'
])

const SUCCESS_CLAIM_STATUSES = new Set([
  'verified',
  'supported',
  'approved',
  'confirmed',
  'true',
  'corroborated'
])

export const resolveStatusVariant = (status?: string | null): BadgeVariant => {
  const normalized = String(status || '')
    .trim()
    .toLowerCase()
    .replace(/[\s-]+/g, '_')
  if (DANGER_CLAIM_STATUSES.has(normalized)) {
    return 'danger'
  }
  if (NEUTRAL_CLAIM_STATUSES.has(normalized)) {
    return 'secondary'
  }
  if (WARNING_CLAIM_STATUSES.has(normalized)) {
    return 'warning'
  }
  if (SUCCESS_CLAIM_STATUSES.has(normalized)) {
    return 'success'
  }
  if (normalized.includes('refut') || normalized.includes('contradict')) {
    return 'danger'
  }
  if (normalized.includes('contest') || normalized.includes('flag') || normalized.includes('uncertain')) {
    return 'warning'
  }
  return 'secondary'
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
  const activeMediaIdRef = useRef(mediaId)
  const fetchSeqRef = useRef(0)
  const fetchAbortRef = useRef<AbortController | null>(null)
  activeMediaIdRef.current = mediaId

  const fetchClaims = useCallback(async () => {
    const requestMediaId = mediaId
    const requestSeq = ++fetchSeqRef.current
    fetchAbortRef.current?.abort()
    const controller = new AbortController()
    fetchAbortRef.current = controller
    const isCurrent = () =>
      !controller.signal.aborted &&
      activeMediaIdRef.current === requestMediaId &&
      fetchSeqRef.current === requestSeq

    setLoading(true)
    setError(null)
    try {
      const response = await tldwClient.getMediaClaims(
        requestMediaId,
        { limit: 100, offset: 0 },
        { signal: controller.signal }
      )
      if (!isCurrent()) return
      setClaims(normalizeClaimsResponse(response))
      setLoadedForMediaId(requestMediaId)
    } catch (err: any) {
      if (!isCurrent()) return
      setError(err?.message || t('review:claims.loadFailed', 'Could not load extracted claims.'))
    } finally {
      if (isCurrent()) {
        setLoading(false)
      }
    }
  }, [mediaId, t])

  useEffect(() => {
    fetchSeqRef.current += 1
    fetchAbortRef.current?.abort()
    fetchAbortRef.current = null
    setClaims([])
    setLoadedForMediaId(null)
    setError(null)
    setLoading(false)
    setRebuilding(false)
    setVerifyingId(null)
    setFvaResults({})
    return () => {
      fetchAbortRef.current?.abort()
      fetchAbortRef.current = null
    }
  }, [mediaId])

  useEffect(() => {
    if (!active || loadedForMediaId === mediaId) return
    void fetchClaims()
  }, [active, fetchClaims, loadedForMediaId, mediaId])

  const handleRebuildClaims = async () => {
    const requestMediaId = mediaId
    setRebuilding(true)
    try {
      await tldwClient.rebuildMediaClaims(requestMediaId)
      if (activeMediaIdRef.current !== requestMediaId) return
      message.success(
        t('review:claims.rebuildQueued', 'Claims extraction queued for this item.')
      )
      await fetchClaims()
    } catch (err: any) {
      if (activeMediaIdRef.current !== requestMediaId) return
      message.error(
        err?.message || t('review:claims.rebuildFailed', 'Failed to queue claims extraction.')
      )
    } finally {
      if (activeMediaIdRef.current === requestMediaId) {
        setRebuilding(false)
      }
    }
  }

  const handleVerifyClaim = async (claim: MediaClaimRecord, key: string) => {
    const requestMediaId = mediaId
    const text = String(claim.claim_text || claim.text || '').trim()
    if (!text) return
    setVerifyingId(key)
    try {
      const res = await tldwClient.verifyClaimFva({
        claims: [{ text }],
        query: mediaTitle || text,
        sources: ['media_db'],
        top_k: 8
      })
      if (activeMediaIdRef.current !== requestMediaId) return
      const firstResult =
        (Array.isArray(res?.results) ? res.results[0] : null) ||
        (Array.isArray(res?.verifications) ? res.verifications[0] : null) ||
        res
      if (firstResult?.error === 'verification_failed') {
        message.error(t('review:claims.verifyFailed', 'Claim verification failed.'))
        return
      }
      const verdict = String(
        firstResult?.final_status ||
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
      if (activeMediaIdRef.current !== requestMediaId) return
      message.error(
        err?.message || t('review:claims.verifyFailed', 'Claim verification failed.')
      )
    } finally {
      if (activeMediaIdRef.current === requestMediaId) {
        setVerifyingId(null)
      }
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
        <div className="flex items-center justify-center py-6" role="status">
          <Loader2 className="h-4 w-4 animate-spin text-primary" aria-hidden="true" />
          <span className="sr-only">{t('common:loading.title', 'Loading...')}</span>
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
                    <Badge variant={resolveStatusVariant(badgeStatus)} size="sm" pill={false}>
                      {badgeStatus}
                    </Badge>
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
