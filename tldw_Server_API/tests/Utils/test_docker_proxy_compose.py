"""Check the documented Docker Compose overlay mounts from a clean checkout."""

from pathlib import Path

import pytest
import yaml

_ROOT = Path(__file__).resolve().parents[3]
_BASE = _ROOT / "Dockerfiles" / "docker-compose.yml"


@pytest.mark.parametrize(
    ("overlay", "service", "sample", "destination"),
    [
        ("proxy", "caddy", "Caddy/Caddyfile.compose", "/etc/caddy/Caddyfile"),
        ("proxy-nginx", "nginx", "Nginx/nginx.conf", "/etc/nginx/conf.d/default.conf"),
    ],
)
def test_proxy_mounts_the_tracked_sample_read_only(
    overlay: str, service: str, sample: str, destination: str
) -> None:
    """Compose resolves overlay bind sources relative to the first file."""
    path = _BASE.with_name(f"docker-compose.{overlay}.yml")
    # Only inspect literal bind strings. Compose may tag other fields with !reset.
    loader = yaml.BaseLoader(path.read_text(encoding="utf-8"))
    try:
        config = loader.get_single_data()
    finally:
        loader.dispose()
    volumes = config["services"][service]["volumes"]
    sources = [bind.split(":")[0] for bind in volumes if bind.endswith(f":{destination}:ro")]
    expected = _ROOT / "Helper_Scripts" / "Samples" / sample
    assert expected.is_file()
    assert [(_BASE.parent / source).resolve() for source in sources] == [expected]
    if service == "nginx":
        assert "/etc/letsencrypt:/etc/letsencrypt:ro" in volumes
