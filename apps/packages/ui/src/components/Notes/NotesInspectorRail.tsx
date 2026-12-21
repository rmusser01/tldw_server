import React from 'react'
import { Button, Typography } from 'antd'
import { PanelRightClose } from 'lucide-react'
import { useTranslation } from 'react-i18next'

export type NotesInspectorTab = 'all' | 'outline' | 'links' | 'tasks' | 'sources' | 'files' | 'ask'

export interface NotesInspectorRailProps {
  open: boolean
  activeTab: NotesInspectorTab
  onTabChange: (tab: NotesInspectorTab) => void
  onClose: () => void
  hasOutline: boolean
  hasLinks: boolean
  hasTasks: boolean
  hasSources: boolean
  hasFiles: boolean
  hasAsk?: boolean
  outlineContent?: React.ReactNode
  linksContent?: React.ReactNode
  tasksContent?: React.ReactNode
  sourcesContent?: React.ReactNode
  filesContent?: React.ReactNode
  askContent?: React.ReactNode
}

export const NotesInspectorRail: React.FC<NotesInspectorRailProps> = ({
  open,
  activeTab,
  onTabChange,
  onClose,
  hasOutline,
  hasLinks,
  hasTasks,
  hasSources,
  hasFiles,
  hasAsk = false,
  outlineContent,
  linksContent,
  tasksContent,
  sourcesContent,
  filesContent,
  askContent,
}) => {
  const { t } = useTranslation(['option'])

  if (!open) return null

  const allTabs: Array<{ id: NotesInspectorTab; label: string; visible: boolean }> = [
    { id: 'all', label: t('option:notesSearch.inspectorTabAll', { defaultValue: 'All' }), visible: true },
    { id: 'outline', label: t('option:notesSearch.inspectorTabOutline', { defaultValue: 'Outline' }), visible: hasOutline },
    { id: 'links', label: t('option:notesSearch.inspectorTabLinks', { defaultValue: 'Links' }), visible: hasLinks },
    { id: 'tasks', label: t('option:notesSearch.inspectorTabTasks', { defaultValue: 'Tasks' }), visible: hasTasks },
    { id: 'sources', label: t('option:notesSearch.inspectorTabSources', { defaultValue: 'Sources' }), visible: hasSources },
    { id: 'files', label: t('option:notesSearch.inspectorTabFiles', { defaultValue: 'Files' }), visible: hasFiles },
    { id: 'ask', label: t('option:notesSearch.inspectorTabAsk', { defaultValue: 'Ask' }), visible: hasAsk },
  ]
  const tabs = allTabs.filter((tab) => tab.visible)
  const effectiveTab: NotesInspectorTab = tabs.some((tab) => tab.id === activeTab)
    ? activeTab
    : 'all'

  const showSection = (tabId: Exclude<NotesInspectorTab, 'all'>) =>
    effectiveTab === 'all' || effectiveTab === tabId

  return (
    <aside
      aria-label={t('option:notesSearch.inspectorAria', { defaultValue: 'Note inspector' })}
      // Below xl the rail is capped under the editor. Ask gets a larger cap, still
      // bounded, so the rail scrolls its answer and the editor keeps some height.
      className={`flex min-h-0 ${effectiveTab === 'ask' ? 'max-h-[60%]' : 'max-h-[min(14rem,35%)]'} shrink-0 flex-col gap-3 overflow-auto overscroll-contain border-t border-border pt-3 xl:max-h-none xl:w-80 xl:border-l xl:border-t-0 xl:pl-4 xl:pt-0`}
      data-testid="notes-inspector-rail"
    >
      <div className="flex items-center justify-between gap-2">
        <Typography.Text className="text-[11px] font-semibold uppercase tracking-[0.08em] text-text-muted">
          {t('option:notesSearch.inspectorHeading', { defaultValue: 'Inspector' })}
        </Typography.Text>
        <Button
          size="small"
          type="text"
          icon={<PanelRightClose className="h-4 w-4" />}
          onClick={onClose}
          aria-label={t('option:notesSearch.inspectorCloseAria', { defaultValue: 'Hide inspector' })}
          data-testid="notes-inspector-close"
        />
      </div>

      {tabs.length > 2 && (
        <div
          role="tablist"
          aria-label={t('option:notesSearch.inspectorTabsAria', { defaultValue: 'Inspector sections' })}
          className="flex flex-wrap gap-1"
          data-testid="notes-inspector-tabs"
        >
          {tabs.map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              aria-selected={effectiveTab === tab.id}
              onClick={() => onTabChange(tab.id)}
              className={`rounded-md px-2 py-1 text-xs font-medium transition-colors ${
                effectiveTab === tab.id
                  ? 'bg-primary text-primary-foreground'
                  : 'bg-surface2 text-text-muted hover:text-text'
              }`}
              data-testid={`notes-inspector-tab-${tab.id}`}
            >
              {tab.label}
            </button>
          ))}
        </div>
      )}

      <div className="space-y-3">
        {hasOutline && showSection('outline') && outlineContent}
        {hasLinks && showSection('links') && linksContent}
        {hasTasks && showSection('tasks') && tasksContent}
        {hasFiles && showSection('files') && filesContent}
        {hasSources && showSection('sources') && sourcesContent}
        {/* Ask is a conversation, not a summary: only its own tab shows it. It stays
            mounted under the other tabs, so their use keeps the question and answer. */}
        {hasAsk && <div hidden={effectiveTab !== 'ask'}>{askContent}</div>}
      </div>
    </aside>
  )
}

export default NotesInspectorRail
