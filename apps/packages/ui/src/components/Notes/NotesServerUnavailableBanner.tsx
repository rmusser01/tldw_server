import React from 'react'
import { useTranslation } from 'react-i18next'
import { RecoveryCallout } from '@/components/ui/state'

/**
 * Editor notice shown while the notes server cannot be reached (NL-16).
 *
 * The editor stays usable: saves that fail because the server is down keep
 * the draft on this device and send it once the server answers (NS-05).
 */
const NotesServerUnavailableBanner: React.FC = () => {
  const { t } = useTranslation(['option'])
  return (
    <RecoveryCallout
      state="degraded"
      className="mb-3 border-border p-3"
      role="status"
      aria-live="polite"
      aria-atomic="true"
      data-testid="notes-server-unavailable-banner"
      title={t('option:notesSearch.serverUnavailableTitle', {
        defaultValue: 'Notes server unavailable'
      })}
      message={t('option:notesSearch.serverUnavailableDescription', {
        defaultValue:
          'You can keep writing. Your edits are kept on this device and saved when the server is back.'
      })}
    />
  )
}

export default NotesServerUnavailableBanner
