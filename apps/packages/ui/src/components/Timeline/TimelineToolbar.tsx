/**
 * TimelineToolbar Component
 *
 * Toolbar with search, layout controls, and other actions.
 */

import React from 'react'
import { Input, Button, Tooltip, Space, Select } from 'antd'
import {
  SearchOutlined,
  ReloadOutlined,
  RotateRightOutlined,
  ZoomInOutlined,
  ZoomOutOutlined,
  ExpandOutlined,
  CompressOutlined,
  UnorderedListOutlined,
  CloseOutlined
} from '@ant-design/icons'
import { useTimelineStore } from '@/store/timeline'
import { translateMessage } from '@/i18n/translateMessage'
import { useTranslation } from 'react-i18next'
import { useShallow } from 'zustand/react/shallow'

const TOOLBAR_FOCUS_RING_CLASS =
  "focus:outline-none focus-visible:ring-2 focus-visible:ring-focus focus-visible:ring-offset-2 focus-visible:ring-offset-bg"

// ============================================================================
// Component
// ============================================================================

export const TimelineToolbar = ({ reading = false, onToggleReading }: {
  reading?: boolean
  onToggleReading?: () => void
}) => {
  const { t } = useTranslation(['common'])
  const {
    graph,
    searchQuery,
    searchPending,
    searchResults,
    searchMode,
    settings,
    isLoading,
    error,
    setSearchQuery,
    setSearchMode,
    clearSearch,
    refreshGraph,
    toggleLayoutDirection,
    expandAllSwipes,
    collapseAllSwipes,
    updateSettings,
    closeTimeline
  } = useTimelineStore(
    useShallow((state) => ({
      graph: state.graph,
      searchQuery: state.searchQuery,
      searchPending: state.searchPending,
      searchResults: state.searchResults,
      searchMode: state.searchMode,
      settings: state.settings,
      isLoading: state.isLoading,
      error: state.error,
      setSearchQuery: state.setSearchQuery,
      setSearchMode: state.setSearchMode,
      clearSearch: state.clearSearch,
      refreshGraph: state.refreshGraph,
      toggleLayoutDirection: state.toggleLayoutDirection,
      expandAllSwipes: state.expandAllSwipes,
      collapseAllSwipes: state.collapseAllSwipes,
      updateSettings: state.updateSettings,
      closeTimeline: state.closeTimeline
    }))
  )

  const count = searchResults.length
  const hasSearch = searchQuery.trim().length > 0
  const graphReady = Boolean(graph) && !isLoading && !error
  const nextLayoutDirectionLabel =
    settings.layoutDirection === 'TB'
      ? translateMessage(t, 'common:timeline.layout.horizontal', 'horizontal')
      : translateMessage(t, 'common:timeline.layout.vertical', 'vertical')

  const zoomTo = React.useCallback((nextZoom: number) => {
    const clamped = Math.min(settings.maxZoom, Math.max(settings.minZoom, nextZoom))
    updateSettings({ zoomLevel: clamped })
  }, [settings.maxZoom, settings.minZoom, updateSettings])

  return (
    <div className="timeline-toolbar">
      {/* Left section - Title and close */}
      <div className="toolbar-left">
        <Button
          type="text"
          icon={<CloseOutlined />}
          onClick={closeTimeline}
          className={TOOLBAR_FOCUS_RING_CLASS}
          aria-label={translateMessage(t, "common:timeline.close", "Close timeline")}
          style={{ marginRight: 8 }}
        />
        <strong className="text-base">
          {translateMessage(
            t,
            'common:timeline.title',
            'Chat timeline'
          )}
        </strong>
      </div>

      {/* Center section - Search */}
      <div className="toolbar-center">
        <div className="timeline-search-fields">
          <Select
            value={searchMode}
            onChange={setSearchMode}
            aria-label={translateMessage(t, 'common:timeline.searchModeLabel', 'Match messages by')}
            options={[
              {
                value: 'fragments',
                label: translateMessage(
                  t,
                  'common:timeline.searchMode.fragments',
                  'All terms'
                )
              },
              {
                value: 'substring',
                label: translateMessage(
                  t,
                  'common:timeline.searchMode.substring',
                  'Exact phrase'
                )
              },
              {
                value: 'regex',
                label: translateMessage(
                  t,
                  'common:timeline.searchMode.regex',
                  'Regular expression'
                )
              }
            ]}
          />
          <Input
            id="timeline-search-input"
            aria-label={translateMessage(t, 'common:timeline.searchLabel', 'Search messages')}
            placeholder={translateMessage(
              t,
              'common:timeline.searchPlaceholder',
              'Search messages'
            )}
            prefix={<SearchOutlined />}
            suffix={
              <Button
                type="text"
                className={TOOLBAR_FOCUS_RING_CLASS}
                icon={<CloseOutlined />}
                onClick={(event) => {
                  event.currentTarget.ownerDocument.getElementById('timeline-search-input')?.focus()
                  clearSearch()
                }}
                disabled={!hasSearch}
                aria-label={translateMessage(t, "common:timeline.clearSearch", "Clear search")}
                aria-hidden={!hasSearch}
                tabIndex={hasSearch ? 0 : -1}
                style={{
                  marginRight: -8,
                  visibility: hasSearch ? 'visible' : 'hidden',
                  pointerEvents: hasSearch ? 'auto' : 'none'
                }}
              />
            }
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            allowClear={false}
          />
        </div>
        <span role="status" className="text-xs text-text-muted">
          {hasSearch && !searchPending && graphReady && (
            count === 0
              ? translateMessage(t, 'common:timeline.searchNoMatches', 'No matches')
              : count === 1
                ? translateMessage(t, 'common:timeline.searchMatch', '1 match')
                : count + ' ' + translateMessage(t, 'common:timeline.searchMatches', 'matches')
          )}
        </span>
      </div>

      {/* Right section - Actions */}
      <div className="toolbar-right flex-wrap gap-2">
        {onToggleReading && (
          <Button
            aria-pressed={reading}
            type={reading ? 'primary' : 'default'}
            className={TOOLBAR_FOCUS_RING_CLASS}
            onClick={onToggleReading}
          >
            {translateMessage(t, 'common:timeline.messages', 'Messages')}
          </Button>
        )}
        {/* Refresh */}
        <Tooltip
          title={translateMessage(t, 'common:timeline.refreshGraph', 'Refresh graph')}
        >
          <Button
            icon={<ReloadOutlined spin={isLoading} />}
            onClick={() => void refreshGraph()}
            disabled={isLoading}
            className={TOOLBAR_FOCUS_RING_CLASS}
            aria-label={translateMessage(t, "common:timeline.refreshGraph", "Refresh graph")}
          />
        </Tooltip>

        {!reading && (
          <Space wrap>
            {/* Toggle layout direction */}
            <Tooltip
              title={translateMessage(
                t,
                'common:timeline.switchLayout',
                'Switch to {{layout}} layout',
                { layout: nextLayoutDirectionLabel }
              )}
            >
              <Button
                icon={<RotateRightOutlined />}
                onClick={toggleLayoutDirection}
                className={TOOLBAR_FOCUS_RING_CLASS}
                aria-label={translateMessage(
                  t,
                  "common:timeline.switchLayout",
                  "Switch to {{layout}} layout",
                  { layout: nextLayoutDirectionLabel }
                )}
              />
            </Tooltip>

            {/* Expand/Collapse swipes */}
            <Tooltip
              title={translateMessage(
                t,
                'common:timeline.expandAllAlternatives',
                'Expand all alternatives'
              )}
            >
              <Button
                icon={<ExpandOutlined />}
                onClick={expandAllSwipes}
                className={TOOLBAR_FOCUS_RING_CLASS}
                aria-label={translateMessage(
                  t,
                  "common:timeline.expandAllAlternatives",
                  "Expand all alternatives"
                )}
              />
            </Tooltip>
            <Tooltip
              title={translateMessage(
                t,
                'common:timeline.collapseAllAlternatives',
                'Collapse all alternatives'
              )}
            >
              <Button
                icon={<CompressOutlined />}
                onClick={collapseAllSwipes}
                className={TOOLBAR_FOCUS_RING_CLASS}
                aria-label={translateMessage(
                  t,
                  "common:timeline.collapseAllAlternatives",
                  "Collapse all alternatives"
                )}
              />
            </Tooltip>

            {/* Toggle legend */}
            <Tooltip
              title={
                settings.showLegend
                  ? translateMessage(
                      t,
                      'common:timeline.hideLegend',
                      'Hide legend'
                    )
                  : translateMessage(
                      t,
                      'common:timeline.showLegend',
                      'Show legend'
                    )
              }
            >
              <Button
                icon={<UnorderedListOutlined />}
                type={settings.showLegend ? 'primary' : 'default'}
                onClick={() => updateSettings({ showLegend: !settings.showLegend })}
                className={TOOLBAR_FOCUS_RING_CLASS}
                aria-label={
                  settings.showLegend
                    ? translateMessage(t, "common:timeline.hideLegend", "Hide legend")
                    : translateMessage(t, "common:timeline.showLegend", "Show legend")
                }
              />
            </Tooltip>

            {/* Zoom controls */}
            <Space.Compact>
              <Tooltip title={translateMessage(t, 'common:timeline.zoomIn', 'Zoom in')}>
                <Button
                  icon={<ZoomInOutlined />}
                  disabled={!graphReady}
                  onClick={() => zoomTo(settings.zoomLevel * 1.2)}
                  className={TOOLBAR_FOCUS_RING_CLASS}
                  aria-label={translateMessage(t, "common:timeline.zoomIn", "Zoom in")}
                />
              </Tooltip>
              <Tooltip
                title={translateMessage(t, 'common:timeline.zoomOut', 'Zoom out')}
              >
                <Button
                  icon={<ZoomOutOutlined />}
                  disabled={!graphReady}
                  onClick={() => zoomTo(settings.zoomLevel / 1.2)}
                  className={TOOLBAR_FOCUS_RING_CLASS}
                  aria-label={translateMessage(t, "common:timeline.zoomOut", "Zoom out")}
                />
              </Tooltip>
            </Space.Compact>
          </Space>
        )}
      </div>
    </div>
  )
}

export default TimelineToolbar
