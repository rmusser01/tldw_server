# Recover older workflow Notes

A Notes step uses the persisted run owner and the same content store as the Notes API. In multi-user mode, a run without an owner cannot open Notes, Collections, Claims or character chat. A field named `inputs.user_id` is ordinary template data. In single-user mode a missing owner resolves to the configured single-user ID.

Older SQLite workflows could write to `USER_DB_BASE_DIR/<id>/<id>/ChaChaNotes.db`. The current store is `USER_DB_BASE_DIR/<id>/ChaChaNotes.db`. The workflow leaves the nested file alone, even when an ID exists in both files. Never replace the current file with the nested one. Each may also contain unrelated data.

## Recover selected notes as new copies

1. Confirm the numeric owner against trusted workflow run records. Back up both stores before recovery. For SQLite, use consistent backups that include committed WAL changes. Work from a private copy of the nested backup.
2. Review the active notes on that copy. Export only verified records. For example, run the following in a new private directory with `SNAPSHOT` set to the backup file. The example exports the active rows for review.

   ```sh
   umask 077
   sqlite3 -readonly -json "$SNAPSHOT" \
     'SELECT id, title, content FROM notes WHERE deleted=0 ORDER BY id' > review.json
   ```

3. Remove unrelated or unverified rows from the export. Check for later edits, deletions and purges in the current store. Exclude deleted or purged content. Keep a record of what you select so repeated imports do not duplicate it.
4. As the verified owner, submit the reviewed JSON array as a string to `POST /api/v1/notes/import`. Use the owner's normal authenticated session. The request below shows the body for one example row. Split large exports at note boundaries to keep each item's content under 5,000,000 characters.

   ```json
   {
     "duplicate_strategy": "create_copy",
     "items": [
       {
         "format": "json",
         "content": "[{\"id\":\"7026bca1-9987-4a90-bcf9-118e7dc123da\",\"title\":\"Draft\",\"content\":\"Recovered text\"}]"
       }
     ]
   }
   ```

5. Verify each file's `created_count`, `failed_count` and `errors`, then check the new IDs and contents in Notes. Existing IDs retain their current content. Retry only failed rows. This export recovers title and body. Keep the backups for history, links, tags, attachments and other metadata that the export does not restore.

For PostgreSQL, earlier steps could share the `workflow_engine` client label. It does not identify an owner. A database operator can review a restricted backup against trusted run outputs and export only rows independently attributed to one owner. Use the same per-owner copy process. Leave ambiguous records in the backup and never reassign the shared label wholesale.
