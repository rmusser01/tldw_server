export type NotePurgeResult = {
  purged?: boolean
  note_id?: string
  sync_tombstone_published?: boolean
  sync_tombstone_queued?: boolean
  message?: string
}

export type NotesEmptyTrashResult = {
  purged_count?: number
  skipped_count?: number
  failed_count?: number
  sync_tombstone_published?: boolean
  sync_queued_count?: number
  message?: string
}
