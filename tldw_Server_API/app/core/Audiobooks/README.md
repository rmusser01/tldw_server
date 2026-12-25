# Audiobooks

Audiobooks contains the text parsing, chapter/tag interpretation, subtitle generation, subtitle parsing, and alignment helpers used by the audiobook creation API. It turns structured or tagged source text into chapter-aware plans, generates SRT/VTT/ASS subtitle cues, and applies alignment anchors to TTS output timing data.

## Start Here

- `chapter_detection.py` detects ebook headings for both the preview API and the synthesis worker.
- `tag_parser.py` parses audiobook markup, chapter markers, scalar controls, speed controls, and timestamp tags.
- `subtitle_generator.py` creates subtitle cues and exports SRT, VTT, and ASS output.
- `subtitle_parser.py` normalizes existing subtitle or plain-text inputs.
- `alignment_utils.py` applies timing anchors, scales payloads for playback speed, and stitches alignment payloads.
- Related API surface: `tldw_Server_API/app/api/v1/endpoints/audio/audiobooks.py`, declared under `/audiobooks`.
- Related schemas: `tldw_Server_API/app/api/v1/schemas/audiobook_schemas.py`; the alignment and subtitle models (`AlignmentPayload`, `AlignmentWord`, `ChapterPreview`, subtitle literals) are defined in this package's `audiobook_schemas.py`; the api module re-exports them.
- Related tests: `tldw_Server_API/tests/Audiobooks/`.

## Responsibilities

- Parse tagged audiobook source text into chapters, narration text, and voice or speed directives.
- Build chapter structures from explicit markers.
- Generate subtitle cues from text and timing metadata.
- Export subtitles in SRT, VTT, and ASS formats.
- Parse imported SRT, VTT, ASS, and text sources into normalized cues.
- Apply alignment anchors and speed scaling to TTS timing payloads.
- Support audiobook API flows for parsing, jobs, projects, chapters, artifacts, voice profiles, and subtitle export.

## Module Map

- `tag_parser.py`: audiobook markup and chapter parser.
- `subtitle_generator.py`: cue generation, sentence splitting, line chunking, and subtitle format serialization.
- `subtitle_parser.py`: import-side subtitle normalization.
- `alignment_utils.py`: alignment anchors, speed scaling, and payload stitching.
- `__init__.py`: package marker.

## How It Connects

- `audio/audiobooks.py` exposes parse, job, project, chapter, artifact, voice profile, and subtitle export routes.
- `audiobook_schemas.py` defines source references, chapter selection, voice overrides, output options, subtitle options, queue options, alignment payloads, jobs, projects, artifacts, and voice profiles.
- The endpoint connects to the Jobs module for background audiobook work and to Collections DB for project and artifact state.
- Audiobook flows connect to uploads, notes export, voice profile storage, and TTS provider hints through the endpoint layer.
- Subtitle persistence and cache behavior are controlled by Audiobooks configuration keys used by the endpoint and subtitle generation flow.

## Extension Points

- Add new source tags or chapter directives in `tag_parser.py`.
- Add a subtitle output option in `subtitle_generator.py` and `audiobook_schemas.py`.
- Add subtitle import behavior in `subtitle_parser.py`.
- Change timing behavior in `alignment_utils.py` before touching endpoint or job orchestration.
- Extend voice profile or project API behavior in `audio/audiobooks.py` and matching schema tests.

## Testing

- Direct tests live under `tldw_Server_API/tests/Audiobooks/`.
- Integration coverage includes worker pipeline, jobs endpoints, parse endpoint, alignment flow, subtitle export endpoint, and voice profile tests.
- Unit coverage includes tag parser, subtitle generator, subtitle parser, alignment anchor, worker plan tag, and schema tests.

## Gotchas

- Sentence splitting can use spaCy when enabled in Audiobooks configuration; behavior can differ when the optional model is absent.
- Subtitle persistence and cache lifetime depend on Audiobooks configuration.
- Speed scaling changes alignment timing, so subtitle and artifact tests should be checked together when timing logic changes.

## Generation recovery and storage accounting

Audiobook workers renew the acquired Jobs lease during synthesis. Conversion runs in a private attempt directory. The worker checks the exact live lease when it commits a chapter checkpoint, publishes an output, or acknowledges the job. Cancellation retires the current delivery. Unfinished provider calls can run again after a crash. Completed chapter audio, alignment, provider route, and the source plan resume from the owner's transient output directory. Keep that directory available to replacement workers alongside the user's output files and Collections database.

A retry uses the same Jobs UUID, project, chapter ordinals, and output IDs. A committed output has one owner quota charge and one project link. Retrying after a user removed an output preserves the removal. A prepared result also survives losing the Jobs acknowledgement. Active or archived Jobs state supplies the public project status if the final Collections status update was interrupted. Success or terminal failure releases the chapter checkpoints. A replacement attempt retires abandoned render directories for its job.

The worker can recover one historical project with the owner and server-generated project reference, or use a historical link to the job's output. Ambiguous unbound historical projects require operator inspection. For an old output committed before its link, the worker preserves its existing file and metadata and reconciles usage while recreating the link. Historical projects without saved provider work can require synthesis again.

The worker and persisted subtitle exports check the same live owner quota. An owner with no counter starts from active output metadata and falls back to the stored file size for older rows. Existing counters normally continue from their recorded value. To repair an existing inaccurate counter on a deployment with a positive audiobook storage cap, set `AUDIOBOOK_QUOTA_RECOMPUTE=1` for the next generation or persisted subtitle export. The Collections maintenance method `recompute_audiobook_output_usage()` is also available. Scheduled and manual expiry release the removed bytes once, including for older files without stored sizes.
