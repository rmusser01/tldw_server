# config_sections

`config_sections` is a support package for typed configuration section loading. It is not a user-facing feature module; it breaks the larger configuration loader into small section-specific dataclasses and helpers used by `app/core/config.py` and adjacent policy code.

## Start Here

- `__init__.py` exports `ConfigSections`, `load_config_sections`, and section-specific loader helpers.
- `types.py` defines shared configuration parser protocols.
- `precedence.py` holds `resolve`, the one env-over-config resolver every loader reads through.
- Section files such as `auth.py`, `database.py`, `server.py`, `stt.py`, and `providers.py` contain typed dataclasses and loaders for specific config areas.
- Related runtime entry point: `app/core/config.py`.
- Related tests: `tests/Config/test_config_sections_typed_loaders.py`.

## Responsibilities

- Load individual config sections into typed dataclasses instead of raw dictionaries.
- Keep section parsing for auth, audio, chat, chunking, database, embeddings, jobs, logging, moderation, providers, RAG, server, and STT separated by concern.
- Provide an aggregate `ConfigSections` object for callers that need multiple typed sections.
- Resolve environment-over-`config.txt` precedence through `precedence.resolve` (also used by `app/core/config.py`'s precedence helpers).
- Give STT policy code typed access to vNext STT config flags.

## Module Map

- `__init__.py` - aggregate exports and top-level loader helpers.
- `types.py` - shared parser type definitions.
- `precedence.py` - `resolve`: first set env key, then first set config option, then the default.
- `audio.py`, `auth.py`, `chat.py`, `chunking.py`, `database.py`, `embeddings.py`, `jobs.py`, `logging.py`, `moderation.py`, `providers.py`, `rag.py`, `server.py`, and `stt.py` - section dataclasses and loaders.
- `research_radar.py` - Research Radar switches, limits and sealing key, plus the OpenAlex and Firecrawl keys its searches use; functions, no dataclass.
- `redis.py` - `REDIS_URL` resolution (`resolve_redis_url`, `redis_url_env`); no dataclass.

## How It Connects

- `app/core/config.py` imports the aggregate loaders and exposes the effective application configuration.
- `app/core/Ingestion_Media_Processing/Audio/stt_policy.py` reads typed STT configuration from this package.
- Config endpoint and effective-config tests cover behavior that flows through these typed loaders.
- Documentation for the modularization work lives under `Docs/Plans/2026-03-02-config-modularization-*`.

## Extension Points

- For a new config section, add a section module, export it from `__init__.py`, and add typed-loader tests.
- For new keys in an existing section, update the section dataclass/loader and the relevant config precedence tests.
- For STT config flags, inspect `stt.py` and `stt_policy.py` together.

## Testing

- `tests/Config/test_config_sections_typed_loaders.py`
- `tests/Audio/test_stt_vnext_config_flags.py`
- `tests/Config/test_effective_config_api.py`

## Gotchas

- This package should stay lightweight. Avoid importing provider, database, or service modules from section loaders.
- Read env and config values through `precedence.resolve`, not `os.environ`; the env-read ratchet (`tests/lint/test_env_read_ratchet.py`) fails on a new direct read. `tests/Config/test_config_resolver_characterization.py` pins every loader's values, keys and read order.
