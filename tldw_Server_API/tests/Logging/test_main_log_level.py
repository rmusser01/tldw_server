"""Regression tests for the main application's startup log level."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit
REPO_ROOT = Path(__file__).resolve().parents[3]


@pytest.mark.parametrize(
    ("process_log_level", "dotenv_log_level", "config_log_level", "expected_log_level"),
    [
        pytest.param("WARNING", None, "DEBUG", "WARNING", id="process-environment"),
        pytest.param(None, "ERROR", "DEBUG", "ERROR", id="selected-dotenv-file"),
        pytest.param("CRITICAL", "DEBUG", "WARNING", "CRITICAL", id="process-environment-wins"),
        pytest.param(None, None, "debug", "DEBUG", id="config-debug"),
        pytest.param(None, None, "WARNING", "WARNING", id="config-warning"),
        pytest.param(None, None, "bad-level", "INFO", id="config-malformed"),
        pytest.param("bad-level", None, "DEBUG", "INFO", id="env-malformed"),
    ],
)
def test_main_uses_log_level_environment(
    tmp_path: Path,
    process_log_level: str | None,
    dotenv_log_level: str | None,
    config_log_level: str,
    expected_log_level: str,
) -> None:
    """Resolve LOG_LEVEL from the selected dotenv without overriding the process."""
    env_file = tmp_path / "runtime.env"
    dotenv_lines = [
        "AUTH_MODE=single_user",
        "SINGLE_USER_API_KEY=main-log-level-test-key-0123456789",
        f"MCP_JWT_SECRET={'m' * 32}",
        f"MCP_API_KEY_SALT={'s' * 32}",
    ]
    if dotenv_log_level is not None:
        dotenv_lines.append(f"LOG_LEVEL={dotenv_log_level}")
    env_file.write_text("\n".join(dotenv_lines) + "\n", encoding="utf-8")

    config_file = tmp_path / "config.txt"
    config_file.write_text(f"[Logging]\nlog_level = {config_log_level}\n", encoding="utf-8")
    env = os.environ.copy()
    env.pop("LOG_LOG_LEVEL", None)
    env.pop("LOG_LEVEL", None)
    env.update(
        {
            "DATABASE_URL": f"sqlite:///{tmp_path / 'users.db'}",
            "TLDW_CONFIG_FILE": str(config_file),
            "LOG_JSON": "true",
            "LOG_STREAM": "stderr",
            "LOG_COLOR": "0",
            "TEST_MODE": "1",
            "ULTRA_MINIMAL_APP": "1",
            "AUTO_DOWNLOAD_MODELS": "false",
            "DISABLE_NLTK_DOWNLOADS": "1",
            "TLDW_CAPTURE_STDERR": "0",
            "TLDW_ENV_FILE": str(env_file),
            "TLDW_ENV_FILE_EXCLUSIVE": "1",
            "PYTHONPATH": str(REPO_ROOT),
        }
    )
    if process_log_level is not None:
        env["LOG_LEVEL"] = process_log_level

    result = subprocess.run(  # nosec B603
        [
            sys.executable,
            "-c",
            """
import importlib
import logging
import os
import sys
from loguru import logger

class Probe:
    def find_spec(self, fullname, path=None, target=None):
        if fullname == "tldw_Server_API.app.core.AuthNZ.exceptions":
            for level in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
                logger.log(level, "import-marker-" + level)

probe = Probe()
sys.meta_path.insert(0, probe)
from tldw_Server_API.app import main
sys.meta_path.remove(probe)
from tldw_Server_API.app.core.config import load_settings
print(f'resolved_log_level={main._log_level}')
print('settings_log_level=' + load_settings()['LOG_LEVEL'])
for level in ('DEBUG', 'INFO', 'WARNING', 'ERROR', 'CRITICAL'):
    main.logger.log(level, 'probe-direct-' + level)
    logging.getLogger('log-level-test').log(getattr(logging, level), 'probe-intercept-' + level)
main.logger.complete()
if os.environ.get('LOG_LEVEL') == 'CRITICAL':
    os.environ['LOG_LEVEL'] = 'WARNING'
    importlib.reload(main)
    main.logger.info('reload-suppressed')
    main.logger.warning('reload-direct')
    logging.getLogger('log-level-test').warning('reload-intercept')
    main.logger.complete()
""",
        ],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )

    assert result.returncode == 0, result.stderr[-4000:]
    assert f"resolved_log_level={expected_log_level}" in result.stdout
    assert f"settings_log_level={expected_log_level}" in result.stdout
    json_messages = [
        json.loads(line)["record"]["message"]
        for line in result.stdout.splitlines()
        if line.startswith("{") and "probe-" in line
    ]
    levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
    for i, level in enumerate(levels):
        expected = int(i >= levels.index(expected_log_level))
        assert result.stderr.count(f"import-marker-{level}") == expected
        for source in ("direct", "intercept"):
            message = f"probe-{source}-{level}"
            assert result.stderr.count(message) == expected
            assert json_messages.count(message) == expected
    if process_log_level == "CRITICAL":
        for stream in (result.stdout, result.stderr):
            assert "reload-suppressed" not in stream
        assert result.stderr.count("reload-direct") == 1
        assert result.stderr.count("reload-intercept") == 1
        reloaded = [
            json.loads(line)["record"]["message"]
            for line in result.stdout.splitlines()
            if line.startswith("{") and "reload-" in line
        ]
        assert reloaded.count("reload-direct") == reloaded.count("reload-intercept") == 1
