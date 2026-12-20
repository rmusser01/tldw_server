import { WorkspaceSaveDetails } from "@/components/Common/WorkspaceSaveDetails"
import { useOptionalAnnounce } from '@/hooks/useAnnounce'
import React from 'react'
import { Tooltip } from 'antd'
import { useTranslation } from 'react-i18next'
import type { SaveIndicatorState } from './notes-manager-types'

interface NotesSaveStatusProps {
  state: SaveIndicatorState
  /** A shared toast may announce the saved outcome instead. */
  announceSaved?: boolean
  lastSavedAt?: string | null
  onRetry?: () => void
  /** Hide inline Retry when the save-issue banner already shows Retry. */
  hideInlineRetry?: boolean
  /** Version, last save and where the note is stored (shown on hover/focus). */
  detail?: string | null
}

type Translate = (key: string, opts?: Record<string, unknown>) => string

/**
 * The editor's one save status (NS-06). The pill is visible but not live;
 * a separate polite region announces only outcomes (saved, problems), never
 * "Unsaved changes" or "Saving..." on every keystroke.
 */
const NotesSaveStatus: React.FC<NotesSaveStatusProps> = ({
  state,
  announceSaved = true,
  lastSavedAt,
  onRetry,
  hideInlineRetry = false,
  detail
}) => {
  const { t } = useTranslation(['option'])
  const [, setTick] = React.useState(0)
  React.useEffect(() => {
    if (state !== 'saved' || !lastSavedAt) return
    const interval = window.setInterval(() => {
      setTick((current) => current + 1)
    }, 30_000)
    return () => window.clearInterval(interval)
  }, [state, lastSavedAt])
  const config = statusConfig(state, lastSavedAt, t)
  const announcesOutcome = ANNOUNCED_STATES.has(state) && (state !== 'saved' || announceSaved)
  const announce = useOptionalAnnounce()
  // Only the visible pill should change when the relative timestamp advances.
  const announcement = !announcesOutcome ? '' : state === 'saved'
    ? t('option:notesSearch.saveStatusSaved', { defaultValue: 'Saved' })
    : config?.text ?? ''
  const savedAt = state === 'saved' ? lastSavedAt : null
  const previous = React.useRef<{ text: string; savedAt?: string | null } | null>(null)
  React.useEffect(() => {
    if (previous.current?.text === announcement && previous.current.savedAt === savedAt) return
    previous.current = { text: announcement, savedAt }
    if (announcement) announce?.(announcement)
  }, [announce, announcement, savedAt])
  const showRetry = !hideInlineRetry && (state === 'error' || state === 'retrying') && Boolean(onRetry)

  const label = (tabIndex?: number) => (
    <span className="inline-flex min-w-0 items-center gap-1.5" tabIndex={tabIndex}>
      <span className={`inline-block w-1.5 h-1.5 shrink-0 rounded-full ${config?.dotClass}`} aria-hidden="true" />
      <span>{config?.text}</span>
    </span>
  )

  return (
    <>
      <span
        className={`inline-flex shrink-0 max-w-full flex-wrap items-center gap-1.5 whitespace-nowrap text-caption [overflow-wrap:anywhere] ${config?.textClass ?? ''}`}
        data-testid="notes-save-status"
        data-state={state}
      >
        {config ? (
          <WorkspaceSaveDetails
            detail={detail ?? ''}
            fallback={<Tooltip title={detail || undefined}>{label(detail ? 0 : undefined)}</Tooltip>}
          >
            {label()}
          </WorkspaceSaveDetails>
        ) : null}
        {detail ? (
          <span className="sr-only" data-testid="notes-editor-revision-meta">
            {detail}
          </span>
        ) : null}
        {showRetry && (
          <button
            type="button"
            onClick={onRetry}
            className="underline hover:no-underline ml-0.5"
            data-testid="notes-save-retry"
          >
            {t('option:notesSearch.saveStatusRetry', { defaultValue: 'Retry' })}
          </button>
        )}
      </span>
      {!announce && (
        <span
          className="sr-only"
          role="status"
          aria-live="polite"
          aria-atomic="true"
          data-testid="notes-save-status-announcement"
        >
          {announcement}
        </span>
      )}
    </>
  )
}

const ANNOUNCED_STATES = new Set<SaveIndicatorState>(['saved', 'error', 'retrying', 'conflict', 'offline'])

// Text colours are theme tokens so they follow the palette and stay at
// 4.5:1 on every surface (AX-07); the dot carries the status hue.
function statusConfig(
  state: SaveIndicatorState,
  lastSavedAt: string | null | undefined,
  t: Translate
): { dotClass: string; text: string; textClass: string } | null {
  switch (state) {
    case 'idle':
      return null
    case 'dirty':
      return {
        dotClass: 'bg-amber-400',
        text: t('option:notesSearch.saveStatusDirty', { defaultValue: 'Unsaved changes' }),
        textClass: 'text-warn'
      }
    case 'saving':
      return {
        dotClass: 'bg-blue-400 animate-pulse',
        text: t('option:notesSearch.saving', { defaultValue: 'Saving...' }),
        textClass: 'text-primaryStrong dark:text-primary'
      }
    case 'saved':
      return {
        dotClass: 'bg-emerald-500',
        text: formatSavedText(lastSavedAt, t),
        textClass: 'text-success'
      }
    case 'offline':
      return {
        dotClass: 'bg-sky-500',
        text: t('option:notesSearch.saveStatusOffline', { defaultValue: 'Saved on this device' }),
        textClass: 'text-primaryStrong dark:text-primary'
      }
    case 'retrying':
      return {
        dotClass: 'bg-amber-500 animate-pulse',
        text: t('option:notesSearch.saveStatusRetrying', { defaultValue: 'Not saved, retrying' }),
        textClass: 'text-warn'
      }
    case 'conflict':
      return {
        dotClass: 'bg-amber-500',
        text: t('option:notesSearch.saveStatusConflict', { defaultValue: 'Changed elsewhere' }),
        textClass: 'text-warn'
      }
    case 'error':
      return {
        dotClass: 'bg-red-500',
        text: t('option:notesSearch.saveStatusError', { defaultValue: 'Not saved, needs attention' }),
        textClass: 'text-danger'
      }
  }
}

function formatSavedText(lastSavedAt: string | null | undefined, t: Translate): string {
  if (!lastSavedAt) {
    return t('option:notesSearch.saveStatusSaved', { defaultValue: 'Saved' })
  }
  const elapsed = Date.now() - new Date(lastSavedAt).getTime()
  if (elapsed < 10_000) {
    return t('option:notesSearch.saveStatusSavedJustNow', { defaultValue: 'Saved just now' })
  }
  if (elapsed < 60_000) {
    return t('option:notesSearch.saveStatusSavedSecondsAgo', {
      defaultValue: 'Saved a few seconds ago'
    })
  }
  const minutes = Math.floor(elapsed / 60_000)
  if (minutes < 60) {
    return t('option:notesSearch.saveStatusSavedMinutesAgo', {
      defaultValue: `Saved ${minutes}m ago`,
      count: minutes
    })
  }
  return t('option:notesSearch.saveStatusSaved', { defaultValue: 'Saved' })
}

export default React.memo(NotesSaveStatus)
