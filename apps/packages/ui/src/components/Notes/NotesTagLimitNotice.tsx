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
  const text =
    limit.omitted.length > 0
      ? t('option:notesSearch.tagLimitOmitted', {
          defaultValue:
            'Up to {{max}} tags can filter the list at once, counting Inbox and the saved filter. Not applied: {{tags}}.',
          max: NOTES_MAX_FILTER_TOKENS,
          tags: limit.omitted.join(', ')
        })
      : limit.room === 0
        ? t('option:notesSearch.tagLimitReached', {
            defaultValue:
              'Up to {{max}} tags can filter the list at once, counting Inbox and the saved filter. Remove a tag to pick another.',
            max: NOTES_MAX_FILTER_TOKENS
          })
        : ''
  return (
    <p
      role="status"
      className="mb-0 mt-1 text-[11px] text-text-muted empty:mt-0"
      data-testid="notes-tag-limit-notice"
    >
      {text}
    </p>
  )
}

export default NotesTagLimitNotice
