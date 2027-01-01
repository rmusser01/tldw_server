# Logging

### Info
- Logging in this project is currently handled using loguru.
- This is defined in the Utils/Utils.py file.
- Every logging instance in this project should import and use the `logger` instance from Utils/Utils.py.
- This is to ensure that all logging is handled in a consistent manner.
- It is also done this way so that if for whatever reason you would prefer to use the built-in logging module, you can do so by simply removing the `logger` instance from Utils/Utils.py and replacing it with a standard logging configuration.
- It also makes it easier to drop-in the standard logging lib if you're using one of the libraries in this project in your own project.


## Admin system logs

Each server process keeps a bounded deque of recent events and offers captured
events to its bounded FIFO for the shared JSONL file. The default file queue
holds 1,000 records. Configure its capacity with `SYSTEM_LOG_FILE_QUEUE_SIZE`
(minimum 100). When the queue fills, the newest event remains in the memory
buffer and its file copy is dropped. The writer reports aggregate drop counts
to stderr at most once per 30 seconds, plus a final count on flush. Appends and
compaction use the same interprocess lock.

At graceful ASGI shutdown and normal interpreter exit, each process waits up
to five seconds for writes admitted ahead of its flush marker. A timeout emits
a diagnostic. A live daemon can continue draining after that deadline. An
abrupt process exit can lose pending file writes. Separate processes keep FIFO
order within their own queues, and their file appends can interleave.

Admin log queries capture the file and its length under the lock, then stream
and filter that snapshot outside the event loop. POSIX readers retain the open
file across atomic compaction. Windows readers copy the locked file to temporary
storage so compaction may replace it while rows are parsed. The page keeps at
most `offset + limit` matching candidates and the bounded memory buffer.
Physical file duplicates retain their positions. Distinct memory-only entries
follow file entries at tied timestamps. An unreadable timestamp sorts last
and appears as null in the HTTP response.
