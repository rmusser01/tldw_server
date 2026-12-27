"""
Audio_Custom_Vocabulary
-----------------------

Lightweight helpers to inject a custom vocabulary into STT flows.

Capabilities:
- Build an initial_prompt for faster-whisper from a terms list.
- Apply optional post-processing replacements ("misheard" -> "correct").

Configuration (Config_Files/config.txt under [STT-Settings]):
- custom_vocab_terms_file: path to a text/JSON file of terms (one per line or JSON list)
- custom_vocab_replacements_file: JSON object or lines of misheard=correct or misheard,correct
- custom_vocab_initial_prompt_enable: True/False (default True)
- custom_vocab_postprocess_enable: True/False (default True)
- custom_vocab_prompt_template: Optional template string with "{terms}" placeholder
- custom_vocab_case_sensitive: True/False (controls postprocess matching)

Notes:
- initial_prompt affects only faster-whisper; Nemo/Parakeet/Canary are post-processed.
- Replacements are applied conservatively with whole-word regex where possible.
- Each process caches up to eight file snapshots and eight matching rule sets.
  Edits and atomic replacements are detected via file metadata on each lookup.
"""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from threading import Lock

from loguru import logger

from tldw_Server_API.app.core.testing import is_truthy

try:
    # Lazy config mapping (avoids heavy imports at startup)
    from tldw_Server_API.app.core.config import loaded_config_data
except Exception:
    loaded_config_data = {}  # type: ignore


def _as_bool(val: object, default: bool) -> bool:
    if val is None:
        return default
    s = str(val).strip().lower()
    if is_truthy(s):
        return True
    if s in {"0", "false", "no", "off", "n"}:
        return False
    return default


def _read_text_lines(path: Path) -> list[str]:
    try:
        content = path.read_text(encoding="utf-8")
        lines = [ln.strip() for ln in content.splitlines() if ln.strip()]
        return lines
    except Exception as e:
        logger.warning(f"Custom vocab terms file read failed: path={path}, error={e}")
        return []


def _read_json(path: Path) -> object | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception as e:
        logger.warning(f"Custom vocab JSON read failed: path={path}, error={e}")
        return None


def _load_terms_from_file(path: Path) -> list[str]:
    if not path.exists():
        return []
    # Allow simple newline-delimited text or JSON list
    if path.suffix.lower() in {".txt", ""}:
        return _read_text_lines(path)
    data = _read_json(path)
    if isinstance(data, list):
        return [str(x).strip() for x in data if str(x).strip()]
    # JSON object with {"terms": [...]} also accepted
    if isinstance(data, dict):
        terms = data.get("terms")
        if isinstance(terms, list):
            return [str(x).strip() for x in terms if str(x).strip()]
    return []


_snapshot_lock = Lock()


@lru_cache(maxsize=8)
def _read_replacement_snapshot(path: Path, _identity: tuple[int, ...]) -> dict[str, str]:
    """Decode a file once per version. Only return copies to callers."""
    content = path.read_text(encoding="utf-8")
    is_json_file = path.suffix.lower() == ".json"
    if is_json_file or content.lstrip().startswith("{"):
        try:
            data = json.loads(content)
        except json.JSONDecodeError as exc:
            if is_json_file:
                logger.warning(
                    "Invalid JSON in custom vocabulary file path={} error_type={}",
                    path,
                    type(exc).__name__,
                )
                return {}
            # A literal replacement key in a non-JSON text file may itself start with a brace.
            data = None
        if isinstance(data, dict):
            return {key: str(value) for key, value in data.items() if key and value != ""}
        if is_json_file:
            logger.warning("Custom vocabulary JSON file must contain an object mapping path={}", path)
            return {}

    items: dict[str, str] = {}
    for line in content.splitlines():
        if "=" in line:
            wrong, correct = line.split("=", 1)
        elif "," in line:
            wrong, correct = line.split(",", 1)
        else:
            continue
        wrong, correct = wrong.strip(), correct.strip()
        if wrong and correct:
            items[wrong] = correct
    if not items and content.strip():
        logger.warning("No valid custom vocabulary replacements found")
    return items


def _load_replacements_from_file(path: Path) -> dict[str, str]:
    """Check freshness for each segment without caching missing or unreadable files."""
    path = path.absolute()
    try:
        # lru_cache alone allows concurrent first callers to read the same file.
        with _snapshot_lock:
            stat = path.stat()
            identity = (stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns)
            snapshot = _read_replacement_snapshot(path, identity)
        return snapshot.copy()
    except FileNotFoundError:
        return {}
    except (OSError, ValueError, RecursionError) as exc:
        logger.warning("Custom vocabulary replacements unavailable ({})", type(exc).__name__)
        return {}


@lru_cache(maxsize=8)
def _replacement_rules(
    pairs: tuple[tuple[str, str], ...], case_sensitive: bool
) -> tuple[tuple[re.Pattern[str], str, str], ...]:
    """Compile ordered whole-word rules, preserving exact-case acronym exemptions."""
    flags = 0 if case_sensitive else re.IGNORECASE
    return tuple(
        (re.compile(r"\b" + re.escape(wrong) + r"\b", flags), wrong, correct)
        for wrong, correct in pairs
        if wrong and not (case_sensitive and wrong.isupper())
    )


def _cfg_section() -> dict[str, object]:
    try:
        cfg = loaded_config_data.get("STT-Settings", {}) or {}
    except Exception:
        cfg = {}
    # Some callers use underscore variant
    if not cfg:
        try:
            cfg = loaded_config_data.get("STT_Settings", {}) or {}
        except Exception:
            cfg = {}
    return cfg  # type: ignore[return-value]


def load_terms() -> list[str]:
    cfg = _cfg_section()
    raw_path = str(cfg.get("custom_vocab_terms_file", "") or "").strip()
    if not raw_path:
        return []
    path = Path(raw_path).expanduser()
    terms = _load_terms_from_file(path)
    # Deduplicate and keep short; avoid bloating prompts
    uniq: list[str] = []
    seen = set()
    for t in terms:
        if t not in seen:
            uniq.append(t)
            seen.add(t)
        if len(uniq) >= 64:  # cap prompt size
            break
    return uniq


def load_replacements() -> dict[str, str]:
    cfg = _cfg_section()
    raw_path = str(cfg.get("custom_vocab_replacements_file", "") or "").strip()
    if not raw_path:
        return {}
    path = Path(raw_path).expanduser()
    return _load_replacements_from_file(path)


def build_initial_prompt(terms: list[str] | None = None) -> str | None:
    """Build an initial prompt for faster-whisper from terms list.

    Returns None when disabled or no terms.
    """
    cfg = _cfg_section()
    if not _as_bool(cfg.get("custom_vocab_initial_prompt_enable"), True):
        return None
    if terms is None:
        terms = load_terms()
    if not terms:
        return None
    template = str(cfg.get("custom_vocab_prompt_template") or "").strip() or "Domain terms: {terms}."
    # Join with commas; protect length
    joined = ", ".join(terms[:64])
    return template.replace("{terms}", joined)


def apply_replacements(text: str) -> str:
    """Apply configured replacements to a text string.

    Uses whole-word case-insensitive matching by default. If case sensitive,
    uses exact case provided in keys.
    """
    if not text:
        return text
    cfg = _cfg_section()
    if not _as_bool(cfg.get("custom_vocab_postprocess_enable"), True):
        return text
    repl = load_replacements()
    if not repl:
        return text
    case_sensitive = _as_bool(cfg.get("custom_vocab_case_sensitive"), False)
    out = text
    for pattern, wrong, correct in _replacement_rules(tuple(repl.items()), case_sensitive):
        try:
            out = pattern.sub(correct, out)
        except re.error:
            # Fallback to simple replace
            out = out.replace(wrong, correct)
    return out


def initial_prompt_if_enabled() -> str | None:
    return build_initial_prompt()


def postprocess_text_if_enabled(text: str) -> str:
    return apply_replacements(text)
