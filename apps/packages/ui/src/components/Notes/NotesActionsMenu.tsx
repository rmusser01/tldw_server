import React from 'react'
import { Button } from 'antd'
import type { MenuProps } from 'antd'
import { MoreHorizontal } from 'lucide-react'
import { useTranslation } from 'react-i18next'
import { MenuButton } from '@/components/a11y/MenuButton'
import type { ServerCapabilities } from '@/services/tldw/server-capabilities'

type NotesActionsMenuProps = {
  isOnline: boolean
  isTrashView: boolean
  hasNotes: boolean
  capsLoading: boolean
  capabilities: ServerCapabilities | null
  importInProgress?: boolean
  syncFolderInProgress?: boolean
  exportInProgress?: boolean
  touchTargetClass?: string
  onImportNotes?: () => void
  onSyncFolder?: () => void
  onExportAllMd: () => void
  onExportAllCsv: () => void
  onExportAllJson: () => void
}

/**
 * The sidebar header "Notes actions" menu: import, folder sync and export.
 * They do not apply to Trash (NL-15), so nothing renders there.
 */
export const NotesActionsMenu: React.FC<NotesActionsMenuProps> = ({
  isOnline,
  isTrashView,
  hasNotes,
  capsLoading,
  capabilities,
  importInProgress = false,
  syncFolderInProgress = false,
  exportInProgress = false,
  touchTargetClass = '',
  onImportNotes,
  onSyncFolder,
  onExportAllMd,
  onExportAllCsv,
  onExportAllJson
}) => {
  const { t } = useTranslation(['option'])
  if (isTrashView) return null

  const exportDisabled = !isOnline || !hasNotes || exportInProgress
  const exportReason = exportDisabled
    ? exportInProgress
      ? t('option:notesSearch.exportProgressDisabled', { defaultValue: 'Export in progress' })
      : t('option:notesSearch.exportDisabled', {
          defaultValue: isOnline ? 'No results to export' : 'Connect to export notes'
        })
    : undefined
  const importDisabled = !isOnline || importInProgress
  const importReason = importDisabled
    ? importInProgress
      ? t('option:notesSearch.importInProgress', { defaultValue: 'Import in progress' })
      : t('option:notesSearch.importDisabled', { defaultValue: 'Connect to import notes' })
    : undefined
  const canSyncFolder =
    isOnline &&
    !capsLoading &&
    Boolean(capabilities?.hasNotes) &&
    Boolean(capabilities?.hasIngestionSources) &&
    capabilities?.canCreateLocalDirectoryIngestionSource !== false
  const syncFolderDisabled = !canSyncFolder || syncFolderInProgress
  const syncFolderReason = (() => {
    if (!syncFolderDisabled) return undefined
    if (syncFolderInProgress) {
      return t('option:notesSearch.syncFolderOpening', { defaultValue: 'Opening folder sync...' })
    }
    if (!isOnline) {
      return t('option:notesSearch.syncFolderOfflineDisabled', {
        defaultValue: 'Connect to sync folders'
      })
    }
    if (capsLoading) {
      return t('option:notesSearch.syncFolderChecking', {
        defaultValue: 'Checking folder sync availability'
      })
    }
    if (!capabilities?.hasNotes || !capabilities?.hasIngestionSources) {
      return t('option:notesSearch.syncFolderSourcesUnsupported', {
        defaultValue: 'Sources are not available on this server'
      })
    }
    return t('option:notesSearch.syncFolderEntitlementDisabled', {
      defaultValue: 'Ask an administrator to enable server folder sync for this account'
    })
  })()

  const item = (
    key: string,
    label: string,
    disabled: boolean,
    reason: string | undefined
  ): NonNullable<MenuProps['items']>[number] => ({
    key,
    disabled,
    title: reason,
    label: <span title={reason}>{label}</span>
  })
  const handlers: Record<string, (() => void) | undefined> = {
    import: onImportNotes,
    sync: onSyncFolder,
    md: onExportAllMd,
    csv: onExportAllCsv,
    json: onExportAllJson
  }

  return (
    <MenuButton
      placement="bottomRight"
      menu={{
        items: [
          item('import', t('option:notesSearch.importMenuItem', { defaultValue: 'Import notes…' }), importDisabled, importReason),
          item('sync', t('option:notesSearch.syncFolderMenuItem', { defaultValue: 'Sync folder…' }), syncFolderDisabled, syncFolderReason),
          { type: 'divider' },
          item('md', t('option:notesSearch.exportMdTooltip', { defaultValue: 'Export matching notes as Markdown (.md)' }), exportDisabled, exportReason),
          item('csv', t('option:notesSearch.exportCsvTooltip', { defaultValue: 'Export matching notes as CSV' }), exportDisabled, exportReason),
          item('json', t('option:notesSearch.exportJsonTooltip', { defaultValue: 'Export matching notes as JSON' }), exportDisabled, exportReason)
        ],
        onClick: ({ key }) => handlers[key]?.()
      }}
    >
      {(triggerProps) => (
        <Button
          {...triggerProps}
          type="text"
          shape="circle"
          className={`flex items-center justify-center ${touchTargetClass}`}
          icon={<MoreHorizontal className="w-4 h-4" aria-hidden="true" />}
          aria-label={t('option:notesSearch.notesActions', { defaultValue: 'Notes actions' })}
          data-testid="notes-actions-menu"
        />
      )}
    </MenuButton>
  )
}

export default NotesActionsMenu
