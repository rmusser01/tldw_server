# tldw_setup Wizard — Developer Guide

This document describes the setup wizard CLI skeleton, usage patterns, and troubleshooting tips.

## Overview

- Console entrypoint: `tldw-setup [command] [options]`
- Module fallback (repo/local): `python -m tldw_Server_API.cli.wizard.cli [command] [options]`
- Current state: scaffold implementation with safe, idempotent file operations and JSON output mode for automation.

## Selecting the deployment

`init`, `auth`, `providers`, `db`, `doctor` and `verify` accept `--env-file PATH` and report the chosen path in `paths.env`. Repeat this option on each command when using an alternate file.

Profile setup and verification in a checkout use `tldw_Server_API/Config_Files/.env`. Follow-up commands find that file from any checkout subdirectory. A standalone setup without a configured profile file keeps using the checkout root's `.env`, or the current directory's `.env` outside a checkout. Explicit paths always win. Relative database paths use the checkout root or the standalone working directory. The wizard prefers saved mode, database and single-user settings, with shell defaults for missing values. The providers command still imports new values from the shell.

```bash
tldw-setup init --profile local-single --env-file ./example.env
tldw-setup db --env-file ./example.env --dry-run --json
tldw-setup doctor --env-file ./example.env --dry-run
```

## AuthNZ initialization

For multi-user setup, `init` and `auth` save the selected settings before starting the initializer. The child uses only the selected env file. With `--yes`, it runs non-interactively. A failed launch or nonzero child exit sets the wizard status to `error` and exits with code 1. Check the recorded return code, correct the saved settings and retry the same command. A changed pre-existing file has a timestamped backup.

The `authnz_initializer` action distinguishes a completed run, failure, a declined or non-interactive skip and a dry-run preview. Docker profiles using separate PostgreSQL fields defer database setup to the container and never run the host initializer. The database command checks PostgreSQL connectivity directly against the selected URL.

## Commands

- `init` — full guided setup (scaffold)
  - Options: `--default`, `--install-dir PATH`, `--non-interactive`, `--debug`, `--dry-run`, `--json`, `--yes/--no-input`, `--no-format`, `--no-color`, `--quiet`
  - Behavior (scaffold): detects environment, plans `.env` creation and `.gitignore` updates. In non-dry-run mode creates `.env` (0600) with basic defaults and ensures `.gitignore` entries. When `AUTH_MODE=multi_user` and a valid Postgres `DATABASE_URL` is present, `--yes` auto-runs the AuthNZ initializer; otherwise the wizard prompts in interactive shells.

- `auth` — configure authentication mode
  - Options: `--mode [single_user|multi_user]`, `--json`, `--dry-run`, `--yes/--no-input`
  - Behavior: updates `.env` with `AUTH_MODE`, generates `SINGLE_USER_API_KEY` when needed, validates `DATABASE_URL` for multi-user, and prompts to run the AuthNZ initializer when appropriate. Creates a timestamped backup on first modification.

- `db` — initialize/validate databases
  - Options: `--json`, `--dry-run`
  - Behavior: creates per-user SQLite files for Media/ChaChaNotes/Evaluations, ensures a shared evaluations DB under `Databases/`, and validates Postgres connectivity when `DATABASE_URL` uses a Postgres scheme.

- `providers` — collect/store provider keys
  - Options: `--json`, `--dry-run`, `--check-provider`, `--write-config`
  - Behavior: reads provider keys from environment variables, writes them into `.env` (masked in output), and optionally updates `config.txt` when `--write-config` is set. Provider checks remain offline/mock and only run when `--check-provider` or `TLDW_CHECK_PROVIDER=1` is set.

- `mcp [add|remove]` — manage MCP client configs
  - Options: `--json`, `--dry-run`, `--client`, `--config-path`, `--server-url`, `--api-key`, `--api-key-env`, `--verify`, `--yes/--no-input`
  - Behavior: updates per-client JSON settings for Cursor/Claude/VS Code/Zed with a `mcpServers` entry, creating timestamped backups and providing unified diffs in dry-run mode. Removal prompts for confirmation unless `--yes` is provided. Override detection with `--config-path` (single client) and set `TLDW_MCP_URL` or `--server-url` to customize the target endpoint. Without a credential the config is written with a placeholder and reported as configured but not ready.

Examples:

```bash
python -m tldw_Server_API.cli.wizard mcp add --client cursor --api-key "$SINGLE_USER_API_KEY" --verify
python -m tldw_Server_API.cli.wizard mcp add --client cursor --api-key-env SINGLE_USER_API_KEY --dry-run
```

- `verify` — run verification checks (scaffold)
  - Options: `--json`, `--check-provider`, `--dry-run`
  - Behavior: detects `ffmpeg`/CUDA, probes `/api/v1/health`, `/api/v1/healthz`, and `/api/v1/mcp/status`, and can spin up an ephemeral server on a free port (or `TLDW_SERVER_PORT`) when no server is running.

- `format` runs the available Black and Ruff tools on changed or untracked `.py` and `.pyi` files from the Git worktree root. It skips symlinks and excludes deleted paths and rename or copy sources from discovery.
  - Use `--dry-run` to list the paths the available tools would receive. Use `--json` for machine-readable results.
  - The command exits nonzero if Git discovery fails, a formatter fails, or eligible files exist and neither formatter is available. An empty worktree change set succeeds.

- `doctor` — detect issues and propose fixes (scaffold)
  - Options: `--json`, `--dry-run`, `--yes/--no-input`
  - Behavior: checks `.env` and `.gitignore` basics, validates `DATABASE_URL` in multi-user mode, detects port conflicts, and flags missing `ffmpeg`. Uses `--yes` to apply recommended fixes.

## Non-Interactive Usage

When running with `--non-interactive` or `--yes`, the wizard consumes environment variables instead of prompting. Common variables:

- `AUTH_MODE`, `SINGLE_USER_API_KEY`, `DATABASE_URL`
- `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` (and other providers)
- `TLDW_CHECK_PROVIDER=1` to enable provider verification
- `TLDW_SERVER_PORT` to control the port used by ephemeral server verification

Example (CI):

```bash
AUTH_MODE=single_user \
OPENAI_API_KEY=sk-... \
tldw-setup init --non-interactive --yes --json --no-format
```

## Output Modes

- Human-readable (default) — concise status, actions, and notes.
- JSON (`--json`) — machine-readable, stable schema per command (`command`, `status`, `facts`, `actions`, `paths`, etc.).

## JSON Output Schema (Stable Envelope)

All wizard commands emit a common JSON envelope when `--json` is provided:

```json
{
  "command": "init|auth|db|providers|mcp|verify|format|doctor",
  "status": "ok|error",
  "actions": [],
  "facts": {},
  "notes": [],
  "paths": {},
  "dry_run": false
}
```

Command-specific additions:
- `init`/`auth`: include `mode`, `paths.env`, and `actions` entries like `set_env`, `validate_database_url`, `authnz_initializer`.
- `db`: includes `validate_database_url`, `authnz_db`, `postgres_check`, and `sqlite_files` actions.
- `verify`: includes `facts.server_mode`, `actions.server`, and `actions.endpoints` for each probed path.
- `format` reports files that passed all available tools in `actions.checked` and files whose contents changed in `actions.formatted`. A tool can change a file and still fail. Its diagnostics appear under that path in `actions.failed`. The report also lists `skipped` paths, `missing_tools` and the dry-run selection in `would_format`.
- `providers`: includes `actions.providers`, `set_env`, optional `config_txt`, and optional `provider_checks`.
- `mcp`: includes `actions.mcp_client` entries with `path`, `status`, `readiness`, `credential_source`, and optional `diff`, `backup`, or `verification`.
- `doctor`: includes `actions.env`, `set_env`, `gitignore`, `ffmpeg`, and optional `validate_database_url` or `port` actions.

Error responses keep the same envelope and set `status=error` plus an error-relevant action (for example `validate_database_url`).

## Files Managed

- The wizard creates `.env` and its timestamped backups with mode 0600. It merges duplicate entries and preserves unrelated keys and comments.
- Concurrent wizard writers use an empty lock file alongside the target, such as `.env.lock`. Leave it in place. The operating system releases the lock on close or process exit. The lock covers credential generation, backup and atomic replacement. Other editors must cooperate with the lock to avoid overwriting changes. Dry runs create no lock, target or backup.
- `.gitignore`: ensures `.env`, `.env.*.bak`, `.env.lock`, `.env.local`, and `wizard.log` entries.
- `wizard.log`: optional local troubleshooting log (future step); must be redacted and gitignored.

## Troubleshooting

- `ffmpeg` not detected
  - Install via package manager: `brew install ffmpeg` (macOS), `apt-get install -y ffmpeg` (Debian/Ubuntu), `choco install ffmpeg` or `scoop install ffmpeg` (Windows).

- CUDA check noisy on Apple Silicon or CPU-only systems
  - Pass `--non-interactive` without GPU flags; the wizard only performs passive detection in scaffold.

- Formatting didn’t run
  - Run `tldw-setup format --dry-run --json` from the worktree root to check eligible paths and tool availability. Install Black or Ruff to enable formatting.

- Multi-user AuthNZ initializer
  - The full implementation will offer to run: `python -m tldw_Server_API.app.core.AuthNZ.initialize`.

## Roadmap Notes

- CI/DX polish: coverage targets and README quickstart link.
