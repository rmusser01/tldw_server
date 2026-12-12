# Scheduled backup lifecycle

The AuthNZ pool prepares schedule and run history tables at startup. SQLite
normally obtains them through migration 061. Startup also handles in-memory
stores and older files missing the tables. PostgreSQL migration owners serialize
schema setup before the first table creation. Run the owner bootstrap before
starting a restricted PostgreSQL role. Missing required columns or a failed
installation fail the bootstrap so a later startup can retry.

The scheduler and worker prepare execution receipts once per writable pool.
A direct delivery can initialize them on first use. Collection reads do not
create receipts. Reopening a pool resets readiness.

The scheduler scans active IDs and due times in ID order, 200 per page. A
changed due time replaces its timer. A missing timer is reinstalled, including
overdue slots. Timers absent from a complete scan are removed. A failed scan
leaves unvisited timers intact for the next pass. Local edit notifications
serialize with the scan. Changes made on another replica behind the current
page are picked up by the next periodic scan. Timer callbacks reread the row
and check its due time before claiming a slot for Jobs.
