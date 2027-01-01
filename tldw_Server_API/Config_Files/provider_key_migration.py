"""Shared INI-to-dotenv migration for the operator configuration scripts."""

import configparser
import io
import os
import re
import tempfile
from collections.abc import Mapping
from datetime import datetime
from pathlib import Path
from uuid import uuid4

from dotenv.main import DotEnv
from dotenv.parser import parse_stream
from dotenv.variables import Variable, parse_variables

KeyMapping = dict[tuple[str, str], str]
FoundKey = tuple[str, str, str]

_CLOUD = (
    "openai",
    "anthropic",
    "cohere",
    "groq",
    "deepseek",
    "qwen",
    "google",
    "huggingface",
    "mistral",
    "openrouter",
    "elevenlabs",
    "custom_openai",
    "custom_openai2",
)
_LOCAL = ("kobold", "llama", "ooba", "tabby", "vllm", "ollama", "aphrodite")
_SEARCH = {
    "search_engine_api_key_bing": "BING_SEARCH_API_KEY",
    "search_engine_api_key_brave_regular": "BRAVE_SEARCH_API_KEY",
    "search_engine_api_key_brave_ai": "BRAVE_AI_API_KEY",
    "search_engine_api_key_google": "GOOGLE_SEARCH_API_KEY",
    "search_engine_id_google": "GOOGLE_SEARCH_ENGINE_ID",
    "search_engine_api_key_kagi": "KAGI_API_KEY",
    "search_engine_api_key_tavily": "TAVILY_API_KEY",
    "search_engine_api_key_serper": "SERPER_API_KEY",
    "search_engine_api_key_baidu": "BAIDU_API_KEY",
    "search_engine_api_key_deepseek": "DEEPSEEK_SEARCH_API_KEY",
    "search_engine_api_key_yandex": "YANDEX_API_KEY",
    "search_engine_id_yandex": "YANDEX_SEARCH_ID",
}
_UNCHECKED = object()
_PLACEHOLDERS = {"", "None", "your-api-key-here", "your_api_key_here"}


class MigrationError(ValueError):
    """An operator-facing diagnostic that contains no credential values."""


def key_mappings(*, include_endpoints: bool = False) -> KeyMapping:
    """Return canonical sources before aliases that the migration CLIs have accepted."""
    mapping = {("API", f"{p}_api_key"): f"{p.upper()}_API_KEY" for p in _CLOUD}
    for section in ("Local-API", "API"):
        mapping.update({(section, f"{p}_api_key"): f"{p.upper()}_API_KEY" for p in _LOCAL})
    if not include_endpoints:
        mapping.update({("Search-Engines", key): dest for key, dest in _SEARCH.items()})
        mapping[("Web-Scraper", "web_scraper_api_key")] = "WEB_SCRAPER_API_KEY"
    mapping[("Embeddings", "embedding_api_key")] = "EMBEDDING_API_KEY"
    if include_endpoints:
        for key in ("custom_openai_api_ip", "custom_openai2_api_ip"):
            mapping[("API", key)] = key.upper()
        mapping[("Embeddings", "embedding_api_url")] = "EMBEDDING_API_URL"
        # The general command also accepted these keys in the older provider sections.
        for section in ("API", "Local-API"):
            for key in ("embedding_api_key", "embedding_api_url"):
                mapping[(section, key)] = key.upper()
        for p in _CLOUD:
            mapping[("Local-API", f"{p}_api_key")] = f"{p.upper()}_API_KEY"
    return mapping


def read_ini(text: str) -> configparser.ConfigParser:
    """Parse credential options literally, without expanding percent signs."""
    config = configparser.ConfigParser(interpolation=None)
    try:
        config.read_string(text)
    except configparser.Error:
        raise MigrationError("Cannot parse config.txt; source retained.") from None
    return config


def source_values(config: configparser.ConfigParser, mapping: KeyMapping) -> dict[FoundKey, str]:
    found = {}
    for (section, key), name in mapping.items():
        value = config.get(section, key, raw=True, fallback=None)
        if not value or value in _PLACEHOLDERS or (value.startswith("<") and value.endswith(">")):
            continue
        if name == "EMBEDDING_API_URL" and value == "http://localhost:8080/v1/embeddings":
            continue
        found[(section, key, name)] = value
    return found


def env_values(text: str) -> dict[str, str | None]:
    """Use the server's dotenv expansion order, without mutating the process environment."""
    return DotEnv(None, stream=io.StringIO(text), override=False).dict()


def planned_updates(
    sources: dict[FoundKey, str],
    existing: Mapping[str, str | None],
    force: bool,
) -> tuple[dict[str, str], list[FoundKey]]:
    """Choose a single durable value per name, and retain differing source aliases."""
    selected: dict[str, str] = {}
    updates = {}
    verified = []
    for entry, value in sources.items():
        name = entry[2]
        if selected.setdefault(name, value) != value:
            print(f"  Conflict: retaining differing [{entry[0]}] {entry[1]} in config.txt.")
        elif existing.get(name) == value:
            print(f"  Already equal: {name}.")
            verified.append(entry)
        elif existing.get(name) and not force:
            print(f"  Conflict: retaining existing {name} in .env and its source in config.txt.")
        else:
            updates[name] = value
            verified.append(entry)
            print(f"  Found {name} (value hidden)")
    return updates, verified


def encode_value(name: str, value: str) -> str:
    """Encode a literal for python-dotenv, rejecting values that change at runtime."""
    if "\0" in value or any(isinstance(atom, Variable) for atom in parse_variables(value)):
        raise MigrationError(f"{name} cannot be represented literally in the runtime environment; source retained.")
    # Prefer an unquoted token whenever the runtime would read it verbatim.
    if "\n" not in value and "\r" not in value:
        reading = next(parse_stream(io.StringIO(f"{name}={value}\n")))
        if not reading.error and reading.value == value:
            return value
    escaped = value.replace("\\", "\\\\").replace("'", "\\'")
    if value.endswith("\\"):
        # A final backslash can consume the closing quote and the next binding.
        # An empty-name default expands to empty (a process variable cannot have
        # an empty name), keeping the literal slash away from the delimiter.
        escaped += "${:-}"
    return "'" + escaped + "'"


def _replace_binding(original: str, value: str) -> str:
    """Keep a recognized binding's leading layout, export prefix, trailing comment and newline."""
    prefix = re.match(r"\s*(?:export[ \t]+)?(?:'\w+'|\w+)[ \t]*(?:=[ \t]*)?", original)
    if prefix is None:
        raise MigrationError("Cannot update .env binding; source retained.")
    start = prefix.group()
    rest = original[prefix.end() :]
    if rest.startswith(("'", '"')):
        # Match the same quoted token grammar as python-dotenv, including multiline values.
        pattern = r"'(?:\\'|[^'])*'" if rest[0] == "'" else r'"(?:\\"|[^"])*"'
        quoted = re.match(pattern, rest)
        if quoted is None:
            raise MigrationError("Cannot update quoted .env binding; source retained.")
        suffix = rest[quoted.end() :]
    elif "=" not in start:
        suffix = rest
    else:
        trailer = re.search(r"(?:[ \t]+#[^\r\n]*)?[ \t]*(?:\r\n|\n|\r)?\Z", rest)
        if trailer is None:
            raise MigrationError("Cannot locate .env binding suffix. Source retained.")
        suffix = trailer.group()
    if "=" not in start:
        key_prefix = start.rstrip(" \t")
        suffix = start[len(key_prefix) :] + suffix
        start = key_prefix + "="
    if suffix.startswith("#"):
        suffix = " " + suffix
    return start + value + suffix


def render_env(text: str, updates: dict[str, str]) -> str:
    """Update the effective binding and preserve unrelated dotenv source verbatim."""
    bindings = list(parse_stream(io.StringIO(text)))
    last = {}
    for i, binding in enumerate(bindings):
        if binding.error:
            raise MigrationError(f"Cannot parse .env at line {binding.original.line}; source retained.")
        last[binding.key] = i
    encoded = {name: encode_value(name, value) for name, value in updates.items()}
    parts = []
    for i, binding in enumerate(bindings):
        original = binding.original.string
        if binding.key in encoded and last[binding.key] == i:
            original = _replace_binding(original, encoded.pop(binding.key))
        parts.append(original)
    if encoded:
        parts.append("\n# Migrated from config.txt on " + datetime.now().isoformat() + "\n")
        parts.extend(f"{name}={encoded[name]}\n" for name in sorted(encoded))
    result = "".join(parts)
    verify_env(result, updates)
    return result


def verify_env(text: str, expected: dict[str, str]) -> None:
    effective = env_values(text)
    for name, value in effective.items():
        if value is not None and (not name or "=" in name or "\0" in name or "\0" in value):
            raise MigrationError("A .env binding cannot be loaded into the process environment; source retained.")
    for name, value in expected.items():
        if effective.get(name) != value:
            raise MigrationError(f"Runtime readback differs for {name}; source retained.")


def file_only_values(text: str) -> dict[str, str | None]:
    """Resolve in file order, without relying on variables unique to the migration process."""
    stored: dict[str, str | None] = {}
    for key, value in DotEnv(None, stream=io.StringIO(text)).parse():
        stored[key] = None if value is None else "".join(atom.resolve(stored) for atom in parse_variables(value))
    return stored


def optional_bytes(path: Path) -> bytes | None:
    """Distinguish a missing file from an existing, empty one."""
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def private_write(destination: Path, data: bytes, *, expected: bytes | None | object = _UNCHECKED) -> None:
    """Stage bytes in a private sibling, flushing before a same-filesystem atomic replacement."""
    stage = None
    try:
        with tempfile.NamedTemporaryFile(dir=destination.parent, prefix=".migration-", delete=False) as stream:
            stage = Path(stream.name)
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        if expected is not _UNCHECKED and optional_bytes(destination) != expected:
            raise MigrationError(f"{destination.name} changed during migration; retry with the latest settings.")
        os.replace(stage, destination)
    finally:
        if stage is not None:
            stage.unlink(missing_ok=True)


def backup_file(path: Path, directory: Path) -> Path:
    directory.mkdir(mode=0o700, exist_ok=True)
    name = f"{path.name}.backup_{datetime.now():%Y%m%d_%H%M%S}_{uuid4().hex}"
    backup = directory / name
    private_write(backup, path.read_bytes(), expected=None)
    print(f"Backup saved to {backup}. It may still contain credentials.")
    return backup


def redact_ini(text: str, entries: list[FoundKey]) -> str:
    """Redact only the selected INI options, including their indented continuation lines."""
    targets = {(section, key) for section, key, _ in entries}
    section = None
    indent = None
    hide = False
    result = []
    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        if not stripped or stripped.startswith(("#", ";")):
            result.append(line)
            continue
        current_indent = len(line) - len(line.lstrip())
        if indent is not None and current_indent > indent:
            if not hide:
                result.append(line)
            continue
        header = configparser.ConfigParser.SECTCRE.match(stripped)
        if header:
            section = header["header"]
            indent, hide = None, False
            result.append(line)
            continue
        option = re.match(r"(\s*([^:=]+?)[ \t]*[:=][ \t]*)([^\r\n]*)(\r\n|\n|\r)?\Z", line)
        key = option[2].strip().lower() if option else None
        indent, hide = current_indent, (section, key) in targets
        if hide and option is not None:
            result.append(f"{option[1]}<{key}>{option[4] or ''}")
        else:
            result.append(line)
    redacted = "".join(result)
    parsed = read_ini(redacted)
    for section, key, name in entries:
        if parsed.get(section, key, fallback=None) != f"<{key}>":
            raise MigrationError(f"Cannot safely remove [{section}] {key} for {name}; source retained.")
    return redacted


def optional_text(path: Path) -> str:
    return (optional_bytes(path) or b"").decode("utf-8")


class ConfigMigrator:
    """General config migration with backups and interactive conflict confirmation."""

    def __init__(self, config_dir: Path | None = None) -> None:
        self.config_dir = Path(config_dir) if config_dir is not None else Path(__file__).parent
        self.config_file = self.config_dir / "config.txt"
        self.env_file = self.config_dir / ".env"
        self.env_template = self.config_dir / ".env.example"
        self.backup_dir = self.config_dir / "backups"
        self.key_mapping = {key: name for (_, key), name in key_mappings(include_endpoints=True).items()}
        self.extracted_keys: dict[str, str] = {}
        self.existing_env_keys: dict[str, str] = {}

    def backup_files(self) -> tuple[Path | None, Path | None]:
        def backup(path: Path) -> Path | None:
            return backup_file(path, self.backup_dir) if path.exists() else None

        return backup(self.config_file), backup(self.env_file)

    def extract_keys_from_config(self) -> dict[str, str]:
        config = read_ini(optional_text(self.config_file))
        sources = source_values(config, key_mappings(include_endpoints=True))
        self.extracted_keys, _ = planned_updates(sources, {}, False)
        return self.extracted_keys

    def read_existing_env(self) -> dict[str, str]:
        values = env_values(optional_text(self.env_file))
        self.existing_env_keys = {name: value for name, value in values.items() if value is not None}
        return self.existing_env_keys

    def write_env_file(self, keys: dict[str, str], preserve_existing: bool = True) -> None:
        base = self.env_file if preserve_existing and self.env_file.exists() else self.env_template
        rendered = render_env(optional_text(base), keys)
        private_write(self.env_file, rendered.encode("utf-8"))

    def migrate(
        self,
        dry_run: bool = False,
        backup: bool = True,
        *,
        general: bool = True,
        force: bool = False,
        remove: bool = False,
    ) -> bool:
        """Run an operator migration. Each file is published separately, with cleanup last."""
        directory = self.config_dir
        source, destination = self.config_file, self.env_file
        try:
            if not source.exists():
                if general:
                    print("No API keys found to migrate (config.txt is missing).")
                    return True
                raise MigrationError("config.txt is missing.")
            source_bytes = source.read_bytes()
            ini = source_bytes.decode("utf-8")
            sources = source_values(read_ini(ini), key_mappings(include_endpoints=general))
            self.extracted_keys = {entry[2]: value for entry, value in reversed(sources.items())}
            if not sources:
                print("No API keys found to migrate.")
                return True

            old_env = optional_bytes(destination)
            original = old_env.decode("utf-8") if old_env is not None else optional_text(directory / ".env.example")
            current = env_values(original) if old_env is not None else {}
            self.existing_env_keys = {k: v for k, v in current.items() if v is not None}
            conflicts = sorted(k for k, v in self.extracted_keys.items() if current.get(k) and current[k] != v)
            if general and conflicts:
                print("Conflicting values in .env: " + ", ".join(conflicts))
            if general and conflicts and not dry_run:
                if input("Overwrite existing values? (y/N): ").strip().lower() != "y":
                    print("Migration cancelled. Source and destination retained.")
                    return False
                force = True
            updates, eligible = planned_updates(sources, current, force or (general and dry_run))
            rendered = render_env(original, updates)
            expected = {entry[2]: sources[entry] for entry in eligible}
            for name, value in expected.items():
                encode_value(name, value)
            verify_env(rendered, expected)
            if dry_run:
                print(f"Dry run complete. Would copy {len(updates)} keys; no files changed.")
                return True

            if (updates or (remove and eligible)) and optional_bytes(source) != source_bytes:
                raise MigrationError("config.txt changed during migration; retry with the latest settings.")
            if backup and (updates or (remove and eligible)):
                folder = directory / "backups" if general else directory
                backup_file(source, folder)
                if old_env is not None and (general or (force and conflicts)):
                    backup_file(destination, folder)
            if updates:
                private_write(destination, rendered.encode("utf-8"), expected=old_env)
                print(f"Copied {len(updates)} keys to {destination}.")
            if remove and eligible:
                published = destination.read_bytes().decode("utf-8")
                verify_env(published, expected)
                persistent = file_only_values(published)
                cleanup = []
                for entry in eligible:
                    name = entry[2]
                    if persistent.get(name) != expected[name] or os.environ.get(name, expected[name]) != expected[name]:
                        print(f"{name} depends on a process override; retained its source in config.txt.")
                    else:
                        cleanup.append(entry)
                if cleanup:
                    private_write(source, redact_ini(ini, cleanup).encode("utf-8"), expected=source_bytes)
                    print(f"Removed {len(cleanup)} verified source entries from config.txt.")
            elif sources:
                print(
                    "The original config.txt and any backups still contain credentials. "
                    "Use migrate_api_keys.py --remove-from-config for verified cleanup."
                )
            return True
        except MigrationError as exc:
            print(f"Migration failed: {exc}")
        except (OSError, UnicodeError, EOFError) as exc:
            print(f"Migration failed ({type(exc).__name__}). Check file access and the backups; source retained.")
        return False
