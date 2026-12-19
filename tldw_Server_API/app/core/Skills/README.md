# Skills

Skills manages user-defined skill bundles stored as `SKILL.md` plus optional supporting files. The package parses skill metadata, synchronizes the per-user skill filesystem with ChaChaNotes registry rows, exposes skill context to chat/persona flows, and executes skill prompts with constrained tool access.

## Start Here

- `skills_service.py` is the primary CRUD, import/export, filesystem, and registry synchronization service.
- `skill_parser.py` parses `SKILL.md` content and front matter.
- `skill_executor.py` resolves arguments, allowed tools, and execution payloads for chat-time skill use.
- Related API surface: `app/api/v1/endpoints/skills.py`.
- Related schemas: `app/api/v1/schemas/skills_schemas.py`.
- Related tests: `tests/Skills/`.

## Responsibilities

- Create, update, rename, delete, import, and export per-user skill directories under the user's database storage area.
- Validate skill names, supporting filenames, file counts, and total supporting-file byte limits.
- Keep skill registry metadata in ChaChaNotes in sync with the filesystem.
- Parse skill descriptions, allowed tools, execution mode, and prompt body from `SKILL.md`.
- Build skill context payloads for chat/persona consumers.
- Substitute skill arguments and filter available tools before execution.

## Skill bundle format

Preview and import identify ZIP uploads by signature. The upload limit is 6 MiB.
A bundle contains one UTF-8 `SKILL.md` of up to 500,000 characters and up to
20 flat UTF-8 supporting files. Each supporting file may contain up to 500,000
bytes, with 5 MiB total. Extensions are optional. ZIP files can contain up to
100 entries. Nested supporting directories are ignored during import.

The upload cap also applies to exported ZIP files. A mostly incompressible
bundle with multibyte Markdown and near-limit supporting files can exceed
6 MiB compressed. Export remains available. Reduce the bundle below the
upload limit or use JSON import for those files.

Invalid UTF-8 and duplicate ZIP member names in the selected bundle cause a
validation error before publication. Files newly covered by integrity checks,
such as `README` and `guide.csv`, can change the digest of an existing skill.

## Module Map

- `skills_service.py` - filesystem-backed skill management plus registry persistence.
- `skill_parser.py` - parser for skill markdown and metadata.
- `skill_executor.py` - argument substitution, tool filtering, and inline/fork execution helpers.
- `context_integration.py` - context bridge used by chat and persona routes.
- `exceptions.py` - module-specific exception types.
- `builtin/` - package namespace for built-in skill assets.

## Editing a skill

Edits and overwrite imports share the per-user operation lock and publish one
complete directory. An edit starts with a copy of the current bundle, including
unmodified assets. An overwrite starts with the supplied files. Changing only a
supporting file also advances the registry version.

If publication stops between the directory swap and the registry update, the
next registry sync uses the saved version and content hash to restore the prior
bundle or retain the committed replacement. An ambiguous outcome preserves the
copies for recovery. After a write error, reload the current version before retrying.

## How It Connects

- `app/api/v1/endpoints/skills.py` exposes the REST API for listing, reading, writing, importing, exporting, and executing skills.
- `app/core/Chat/command_router.py` can execute skills from chat commands.
- `app/core/Chat/completion_admission.py` and `completion_preparation.py` (the `/chat/completions` use cases) and `app/core/Persona/live_stream_tools.py` (the persona live stream) use skill context integration when preparing chat/persona context.
- ChaChaNotes stores registry metadata while the canonical editable content lives in per-user files.

## Invocation and fork limits

Model dispatch checks the verified skill file and the current registry revision
before execution. A skill with `disable-model-invocation: true` stays out of
model discovery. An authorized user may still invoke it by name with `/skill`
when `user-invocable` is true.

`RequestContext.max_tool_calls` limits tool attempts across the entire fork.
The default is five. Failed attempts count, and zero permits only an answer
without tools. At the limit the provider receives the completed results and a
final chance to answer without tools. If it still requests tools, the command
and persona handlers report `skill_tool_budget_exhausted` and REST execution
returns HTTP 502 with that code. An empty final answer without a tool request
remains a successful result.

## Extension Points

- For new skill metadata fields, update `skill_parser.py`, `skills_schemas.py`, and registry serialization in `skills_service.py`.
- For new execution behavior, inspect `skill_executor.py` and the chat command router before changing endpoint code.
- For import/export changes, start with `skills_service.py` and add tests under `tests/Skills/unit/`.
- For chat context changes, update `context_integration.py` and the relevant chat/persona tests.

## Testing

- `tests/Skills/unit/`
- `tests/Skills/integration/`
- Chat command and context behavior is also covered by chat/persona tests that import `app/core/Skills/context_integration.py`.

## Gotchas

- Skill files are user-editable, so path traversal checks, filename validation, and file-size limits are part of the security boundary.
- Tool access must be filtered through the skill's allowed-tool configuration before execution.
- Registry rows and filesystem state can drift; `skills_service.py` includes synchronization logic that callers should reuse instead of reimplementing.
