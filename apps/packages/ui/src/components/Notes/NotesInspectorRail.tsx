import React from 'react'
import IconButton from '@/components/Common/IconButton'
import { useHorizontalTabs } from '@/components/a11y/useHorizontalTabs'
import { toolbar } from '@/styles/tokens/toolbar'
import { PanelRightClose } from 'lucide-react'
import { useTranslation } from 'react-i18next'

export type NotesInspectorTab = 'all' | 'outline' | 'links' | 'tasks' | 'sources' | 'files'

export interface NotesInspectorRailProps {
  inspectorId?: string
  returnLink?: React.ReactNode
  open: boolean
  activeTab: NotesInspectorTab
  onTabChange: (tab: NotesInspectorTab) => void
  onClose: () => void
  hasOutline: boolean
  hasLinks: boolean
  hasTasks: boolean
  hasSources: boolean
  hasFiles: boolean
  outlineContent?: React.ReactNode
  linksContent?: React.ReactNode
  tasksContent?: React.ReactNode
  sourcesContent?: React.ReactNode
  filesContent?: React.ReactNode
}

export const NotesInspectorRail: React.FC<NotesInspectorRailProps> = ({
  inspectorId,
  returnLink,
  open,
  activeTab,
  onTabChange,
  onClose,
  hasOutline,
  hasLinks,
  hasTasks,
  hasSources,
  hasFiles,
  outlineContent,
  linksContent,
  tasksContent,
  sourcesContent,
  filesContent,
}) => {
  const { t } = useTranslation(['option'])

  const id = React.useId()
  const closeRef = React.useRef<HTMLButtonElement>(null)
  const tabList = useHorizontalTabs(closeRef)

  if (!open) return null

  const allTabs: Array<{ id: NotesInspectorTab; label: string; visible: boolean }> = [
    { id: 'all', label: t('option:notesSearch.inspectorTabAll', { defaultValue: 'All' }), visible: true },
    { id: 'outline', label: t('option:notesSearch.inspectorTabOutline', { defaultValue: 'Outline' }), visible: hasOutline },
    { id: 'links', label: t('option:notesSearch.inspectorTabLinks', { defaultValue: 'Links' }), visible: hasLinks },
    { id: 'tasks', label: t('option:notesSearch.inspectorTabTasks', { defaultValue: 'Tasks' }), visible: hasTasks },
    { id: 'sources', label: t('option:notesSearch.inspectorTabSources', { defaultValue: 'Sources' }), visible: hasSources },
    { id: 'files', label: t('option:notesSearch.inspectorTabFiles', { defaultValue: 'Files' }), visible: hasFiles },
  ]
  const tabs = allTabs.filter((tab) => tab.visible)
  const showTabs = tabs.length > 2
  const effectiveTab: NotesInspectorTab = tabs.some((tab) => tab.id === activeTab)
    ? activeTab
    : 'all'

  const showSection = (tabId: Exclude<NotesInspectorTab, 'all'>) =>
    effectiveTab === 'all' || effectiveTab === tabId

  return (
    <aside
      id={inspectorId}
      tabIndex={-1}
      aria-label={t('option:notesSearch.inspectorAria', { defaultValue: 'Note inspector' })}
      className="relative flex min-h-0 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-focus max-h-[min(14rem,35%)] shrink-0 flex-col gap-3 overflow-auto overscroll-contain border-t border-border pt-3 xl:max-h-none xl:w-80 xl:border-l xl:border-t-0 xl:pl-4 xl:pt-0"
      data-testid="notes-inspector-rail"
    >
      {returnLink}
      <div className="flex items-center justify-between gap-2">
        <span className="text-label font-semibold uppercase tracking-[0.08em] text-text-muted">
          {t('option:notesSearch.inspectorHeading', { defaultValue: 'Inspector' })}
        </span>
        <IconButton
          ref={closeRef}
          size="toolbar"
          onClick={onClose}
          ariaLabel={t('option:notesSearch.inspectorCloseAria', { defaultValue: 'Hide inspector' })}
          dataTestId="notes-inspector-close"
          className="hover:bg-surface2"
        >
          <PanelRightClose aria-hidden="true" className="h-4 w-4" />
        </IconButton>
      </div>

      {showTabs && (
        <div
          {...tabList}
          aria-label={t('option:notesSearch.inspectorTabsAria', { defaultValue: 'Inspector sections' })}
          className="flex flex-wrap gap-1"
          data-testid="notes-inspector-tabs"
        >
          {tabs.map((tab) => (
            <button
              key={tab.id}
              type="button"
              role="tab"
              id={id + '-' + tab.id}
              aria-controls={id + '-panel'}
              tabIndex={effectiveTab === tab.id ? 0 : -1}
              aria-selected={effectiveTab === tab.id}
              onClick={() => onTabChange(tab.id)}
              className={`${toolbar.targetHeight} max-w-full rounded-lg px-2 py-1 text-control font-medium [overflow-wrap:anywhere] transition-colors focus-visible:outline focus-visible:outline-2 focus-visible:outline-focus ${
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

      <div
        id={id + '-panel'}
        role={showTabs ? 'tabpanel' : undefined}
        aria-labelledby={showTabs ? id + '-' + effectiveTab : undefined}
        tabIndex={showTabs ? 0 : undefined}
        className="space-y-3 focus-visible:outline focus-visible:outline-2 focus-visible:outline-focus"
      >
        {hasOutline && showSection('outline') && outlineContent}
        {hasLinks && showSection('links') && linksContent}
        {hasTasks && showSection('tasks') && tasksContent}
        {hasFiles && showSection('files') && filesContent}
        {hasSources && showSection('sources') && sourcesContent}
      </div>
    </aside>
  )
}

export default NotesInspectorRail
