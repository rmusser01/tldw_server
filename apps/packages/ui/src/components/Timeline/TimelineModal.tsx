/**
 * TimelineModal Component
 *
 * Main modal container for the conversation timeline/graph view.
 * Displays the graph canvas, toolbar, and info panel.
 */

import React, { useEffect, useCallback } from 'react'
import { Modal, Spin } from 'antd'
import { useTranslation } from 'react-i18next'
import { translateRequestRecovery } from '@/utils/server-error-message'
import { useTimelineStore } from '@/store/timeline'
import { Alert } from '@/components/ui/primitives'
import { GraphCanvas } from './GraphCanvas'
import { TimelineTranscript } from './TimelineTranscript'
import { TimelineToolbar } from './TimelineToolbar'
import { NodeInfoPanel } from './NodeInfoPanel'

// ============================================================================
// Component
// ============================================================================

export const TimelineModal: React.FC = () => {
  const [reading, setReading] = React.useState(false)
  const { t } = useTranslation('common')
  const {
    isOpen,
    isLoading,
    error,
    graph,
    selectedNodeId,
    closeTimeline,
    selectNode,
    settings
  } = useTimelineStore()

  // Handle keyboard shortcuts
  const handleKeyDown = useCallback(
    (e: KeyboardEvent) => {
      if (!isOpen) return

      // Escape to close
      if (e.key === 'Escape') {
        if (!reading && selectedNodeId) {
          // First escape clears selection
          selectNode(null)
        } else {
          // Second escape closes modal
          closeTimeline()
        }
        e.preventDefault()
      }

      // Ctrl+F to focus search
      if ((e.ctrlKey || e.metaKey) && e.key === 'f') {
        const searchInput = document.getElementById(
          'timeline-search-input'
        ) as HTMLInputElement | null
        searchInput?.focus()
        e.preventDefault()
      }
    },
    [isOpen, reading, selectedNodeId, selectNode, closeTimeline]
  )

  useEffect(() => {
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [handleKeyDown])

  // Don't render if not open
  if (!isOpen) return null

  return (
    <Modal
      open={isOpen}
      onCancel={closeTimeline}
      classNames={{ header: 'sr-only' }}
      title={t('common:timeline.title', { defaultValue: 'Chat timeline' })}
      footer={null}
      width="100vw"
      style={{
        top: 0,
        padding: 0,
        maxWidth: '100vw'
      }}
      styles={{
        body: {
          height: 'calc(100vh - 55px)',
          padding: 0,
          overflow: 'hidden'
        }
      }}
      closable={true}
      maskClosable={false}
      destroyOnHidden
      className="timeline-modal"
    >
      <div className="timeline-container">
        {/* Toolbar */}
        <TimelineToolbar
          reading={reading}
          onToggleReading={() => {
            selectNode(null)
            setReading(current => !current)
          }}
        />

        {/* Main content area */}
        <div className="timeline-content">
          {/* Loading state */}
          {isLoading && (
            <div className="timeline-loading flex-col gap-2" role="status">
              <span aria-hidden="true"><Spin size="large" /></span>
              {t('common:timeline.loading', { defaultValue: 'Loading chat timeline…' })}
            </div>
          )}

          {/* Error state */}
          {error && !isLoading && (
            <div className="timeline-error">
              <Alert
                variant="error"
                title={t('common:timeline.loadFailed', { defaultValue: 'Could not load the chat timeline' })}
              >
                {translateRequestRecovery(error, t)}
              </Alert>
            </div>
          )}

          {/* Graph canvas */}
          {graph && !isLoading && !error && (
            reading ? <TimelineTranscript graph={graph} /> : <GraphCanvas />
          )}

          {/* Empty state */}
          {!graph && !isLoading && !error && (
            <div className="timeline-empty">
              <Alert
                variant="info"
                title={t('common:timeline.emptyTitle', { defaultValue: 'No messages yet' })}
              >
                {t('common:timeline.emptyHint', { defaultValue: 'Send a message in this chat to start the timeline.' })}
              </Alert>
            </div>
          )}
        </div>

        {/* Info panel (shown when node selected) */}
        {!reading && graph && !error && !isLoading && selectedNodeId && (
          <NodeInfoPanel />
        )}

        {/* Legend */}
        {!reading && settings.showLegend && graph && !isLoading && !error && (
          <div className="timeline-legend">
            <div className="legend-item">
              <span
                className="legend-dot"
                style={{ backgroundColor: settings.userNodeColor }}
              />
              <span>User</span>
            </div>
            <div className="legend-item">
              <span
                className="legend-dot"
                style={{
                  backgroundColor: settings.assistantNodeColor,
                  border: '1px solid #ccc'
                }}
              />
              <span>Assistant</span>
            </div>
            <div className="legend-item">
              <span
                className="legend-dot"
                style={{ backgroundColor: settings.systemNodeColor }}
              />
              <span>System</span>
            </div>
          </div>
        )}
      </div>

    </Modal>
  )
}

export default TimelineModal
