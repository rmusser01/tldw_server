import React from 'react'
import { useTranslation } from 'react-i18next'
import {
  NOTES_MAX_FILTER_TOKENS,
  type NotesFilterTokenLimit
} from '@/services/notes-filter-tokens'

/**
 * Why the tag picker stops (W7-4, decision 40): a notes search takes at most
 * 20 tags, counting Inbox and the saved filter. Names the tags left out when
 * the list is over. The status region stays mounted, so a reader using a
 * screen reader hears the reason when it appears.
 */
const NotesTagLimitNotice: React.FC<{ limit: NotesFilterTokenLimit }> = ({ limit }) => {
  const { t } = useTranslation(['option'])
  const text = (() => {
    if (limit.omitted.length > 0) {
      return t('option:notesSearch.tagLimitOmitted', {
        defaultValue:
          'Up to {{max}} tags can filter the list at once, counting Inbox and the saved filter. Not applied: {{tags}}.',
        max: NOTES_MAX_FILTER_TOKENS,
        tags: limit.omitted.join(', ')
      })
    }
    if (limit.room > 0) return ''
    // With no picked tag to remove, the saved filter (and Inbox) fill the cap.
    if (limit.pickedApplied === 0) {
      return t('option:notesSearch.tagLimitFilledBySavedFilter', {
        defaultValue:
          'Up to {{max}} tags can filter the list at once, counting Inbox and the saved filter. The saved filter leaves no room for more, so clear it to pick tags.',
        max: NOTES_MAX_FILTER_TOKENS
      })
    }
    return t('option:notesSearch.tagLimitReached', {
      defaultValue:
        'Up to {{max}} tags can filter the list at once, counting Inbox and the saved filter. Remove a tag to pick another.',
      max: NOTES_MAX_FILTER_TOKENS
    })
  })()
  return (
    <p
      role="status"
      className="mb-0 mt-1 break-words text-caption text-text-muted empty:mt-0"
      data-testid="notes-tag-limit-notice"
    >
      {text}
    </p>
  )
}

export default NotesTagLimitNotice
