import React from 'react'
import {
  AlertCircle,
  Pause,
  Play,
  RefreshCw,
  SkipBack,
  SkipForward,
  Square
} from 'lucide-react'
import { Tooltip } from 'antd'

import type { ReadAlongSessionState } from './types'

type Translate = (key: string, opts?: Record<string, any>) => string

interface MediaReadAlongTransportProps {
  state: ReadAlongSessionState
  anchorRect: DOMRect | null
  viewportRect?: DOMRect | null
  onToggle: () => void
  onStop: () => void
  onRetry: () => void
  onSkip: () => void
  onPrevious?: () => void
  t: Translate
}

const visibleStatuses = new Set([
  'preparing',
  'playing',
  'paused',
  'segment-error'
])

const EDGE_MARGIN_PX = 8
const ESTIMATED_TRANSPORT_WIDTH_PX = 260
const ESTIMATED_TRANSPORT_HEIGHT_PX = 44

const clamp = (value: number, min: number, max: number): number =>
  Math.max(min, Math.min(value, max))

const getViewportRect = (viewportRect?: DOMRect | null): DOMRect => {
  const width = typeof window !== 'undefined' ? window.innerWidth : 1024
  const height = typeof window !== 'undefined' ? window.innerHeight : 768
  const windowViewport = {
    x: 0,
    y: 0,
    left: 0,
    top: 0,
    width,
    height,
    right: width,
    bottom: height,
    toJSON: () => ({})
  } as DOMRect
  if (!viewportRect) return windowViewport

  const left = Math.max(windowViewport.left, viewportRect.left)
  const top = Math.max(windowViewport.top, viewportRect.top)
  const right = Math.min(windowViewport.right, viewportRect.right)
  const bottom = Math.min(windowViewport.bottom, viewportRect.bottom)
  if (right - left <= EDGE_MARGIN_PX * 2 || bottom - top <= EDGE_MARGIN_PX * 2) {
    return windowViewport
  }

  return {
    x: left,
    y: top,
    left,
    top,
    width: right - left,
    height: bottom - top,
    right,
    bottom,
    toJSON: () => ({})
  } as DOMRect
}

const getTransportPosition = (
  anchorRect: DOMRect | null,
  viewportRect?: DOMRect | null
): { left: number; maxWidth: number; top: number } => {
  const viewport = getViewportRect(viewportRect)
  const viewportWidth = Math.max(0, viewport.right - viewport.left)
  const transportWidth = Math.min(
    ESTIMATED_TRANSPORT_WIDTH_PX,
    Math.max(0, viewportWidth - EDGE_MARGIN_PX * 2)
  )
  const minLeft = viewport.left + EDGE_MARGIN_PX
  const maxLeft = Math.max(
    minLeft,
    viewport.right - transportWidth - EDGE_MARGIN_PX
  )
  const minTop = viewport.top + EDGE_MARGIN_PX
  const maxTop = Math.max(
    minTop,
    viewport.bottom - ESTIMATED_TRANSPORT_HEIGHT_PX - EDGE_MARGIN_PX
  )
  const left = clamp(anchorRect?.left ?? minLeft, minLeft, maxLeft)

  return {
    left,
    maxWidth: Math.max(0, viewport.right - left - EDGE_MARGIN_PX),
    top: clamp((anchorRect?.bottom ?? minTop + 72) + EDGE_MARGIN_PX, minTop, maxTop)
  }
}

export function MediaReadAlongTransport({
  state,
  anchorRect,
  viewportRect,
  onToggle,
  onStop,
  onRetry,
  onSkip,
  onPrevious,
  t
}: MediaReadAlongTransportProps) {
  if (!visibleStatuses.has(state.status)) return null

  const isPaused = state.status === 'paused'
  const isPreparing = state.status === 'preparing'
  const hasError = state.status === 'segment-error'
  const canSkipNext =
    !isPreparing &&
    (hasError ||
      (state.totalSegments > 1 && state.activeIndex < state.totalSegments - 1))
  const canSkipPrevious =
    Boolean(onPrevious) && !isPreparing && state.activeIndex > 0
  const progress =
    state.totalSegments > 0 && state.activeIndex >= 0
      ? `${state.activeIndex + 1}/${state.totalSegments}`
      : isPreparing
        ? t('review:mediaPage.readAlongPreparing', { defaultValue: 'Preparing' })
        : '0/0'
  const position = getTransportPosition(anchorRect, viewportRect)

  return (
    <div
      className="fixed z-40 flex flex-wrap items-center gap-1 overflow-hidden rounded border border-border bg-surface px-2 py-1 text-xs text-text shadow-lg"
      style={{
        left: position.left,
        maxWidth: position.maxWidth,
        top: position.top
      }}
      data-testid="media-read-along-transport"
      role="group"
      aria-label={t('review:mediaPage.readAlongTransport', {
        defaultValue: 'Read-along controls'
      })}
    >
      {onPrevious ? (
        <Tooltip title={t('review:mediaPage.readAlongPrevious', { defaultValue: 'Previous segment' })}>
          <button
            type="button"
            className="inline-flex h-7 w-7 items-center justify-center rounded text-text-muted hover:bg-surface2 hover:text-text disabled:cursor-not-allowed disabled:opacity-40"
            onClick={onPrevious}
            disabled={!canSkipPrevious}
            aria-label={t('review:mediaPage.readAlongPrevious', { defaultValue: 'Previous segment' })}
            data-testid="media-read-along-previous"
          >
            <SkipBack className="h-3.5 w-3.5" />
          </button>
        </Tooltip>
      ) : null}
      <Tooltip
        title={
          isPaused
            ? t('review:mediaPage.readAlongResume', { defaultValue: 'Resume' })
            : t('review:mediaPage.readAlongPause', { defaultValue: 'Pause' })
        }
      >
        <button
          type="button"
          className="inline-flex h-7 w-7 items-center justify-center rounded text-text-muted hover:bg-surface2 hover:text-text disabled:cursor-not-allowed disabled:opacity-40"
          onClick={onToggle}
          disabled={isPreparing || hasError}
          aria-label={
            isPaused
              ? t('review:mediaPage.readAlongResume', { defaultValue: 'Resume' })
              : t('review:mediaPage.readAlongPause', { defaultValue: 'Pause' })
          }
          data-testid="media-read-along-toggle"
        >
          {isPaused ? <Play className="h-3.5 w-3.5" /> : <Pause className="h-3.5 w-3.5" />}
        </button>
      </Tooltip>
      <Tooltip title={t('review:mediaPage.readAlongStop', { defaultValue: 'Stop' })}>
        <button
          type="button"
          className="inline-flex h-7 w-7 items-center justify-center rounded text-text-muted hover:bg-surface2 hover:text-text"
          onClick={onStop}
          aria-label={t('review:mediaPage.readAlongStop', { defaultValue: 'Stop' })}
          data-testid="media-read-along-stop"
        >
          <Square className="h-3.5 w-3.5" />
        </button>
      </Tooltip>
      <span
        className="min-w-[44px] rounded bg-surface2 px-1.5 py-0.5 text-center tabular-nums text-text-muted"
        data-testid="media-read-along-progress"
        role="status"
        aria-live="polite"
        aria-atomic="true"
      >
        {progress}
      </span>
      <Tooltip title={t('review:mediaPage.readAlongRetry', { defaultValue: 'Retry' })}>
        <button
          type="button"
          className="inline-flex h-7 w-7 items-center justify-center rounded text-text-muted hover:bg-surface2 hover:text-text disabled:cursor-not-allowed disabled:opacity-40"
          onClick={onRetry}
          disabled={!hasError}
          aria-label={t('review:mediaPage.readAlongRetry', { defaultValue: 'Retry' })}
          data-testid="media-read-along-retry"
        >
          <RefreshCw className="h-3.5 w-3.5" />
        </button>
      </Tooltip>
      <Tooltip title={t('review:mediaPage.readAlongSkip', { defaultValue: 'Skip' })}>
        <button
          type="button"
          className="inline-flex h-7 w-7 items-center justify-center rounded text-text-muted hover:bg-surface2 hover:text-text disabled:cursor-not-allowed disabled:opacity-40"
          onClick={onSkip}
          disabled={!canSkipNext}
          aria-label={t('review:mediaPage.readAlongSkip', { defaultValue: 'Skip' })}
          data-testid="media-read-along-skip"
        >
          <SkipForward className="h-3.5 w-3.5" />
        </button>
      </Tooltip>
      {hasError ? (
        <span
          className="inline-flex max-w-[180px] items-center gap-1 truncate text-warn"
          data-testid="media-read-along-error"
          role="status"
          aria-live="polite"
          aria-atomic="true"
        >
          <AlertCircle className="h-3.5 w-3.5 shrink-0" />
          <span className="truncate">{state.error || 'Playback failed'}</span>
        </span>
      ) : null}
    </div>
  )
}
