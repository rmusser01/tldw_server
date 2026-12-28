"""Check Sandbox inline file limits before any base64 payload is decoded."""

import base64

import pytest

from tldw_Server_API.app.core.Sandbox.inline_files import decode_inline_files
from tldw_Server_API.app.core.Sandbox.policy import SandboxPolicy, SandboxPolicyConfig
from tldw_Server_API.app.core.Sandbox.service import SandboxService

MIB = 1024 * 1024


def entry(size: int) -> dict[str, str]:
    return {"path": "dir/test.bin", "content_b64": base64.b64encode(b"x" * size).decode()}


@pytest.fixture
def service():
    return SandboxService(policy=SandboxPolicy(SandboxPolicyConfig()))


@pytest.mark.parametrize("size", [0, 1, 2, 3, MIB - 1, MIB])
def test_padded_sizes_preserve_exact_bytes(service, size):
    assert service.parse_inline_files([entry(size)]) == [("dir/test.bin", b"x" * size)]


@pytest.mark.parametrize("count", [0, 1, 31, 32])
def test_file_count_boundary(service, count):
    assert len(service.parse_inline_files([entry(1)] * count)) == count


@pytest.mark.parametrize("limit", ["workspace_cap_mb", "max_upload_mb"])
def test_lower_policy_cap_counts_padding_per_file(service, limit, monkeypatch):
    monkeypatch.setattr(service.policy.cfg, limit, 1)
    files = [entry(MIB - 1), entry(1)]
    assert sum(len(data) for _, data in service.parse_inline_files(files)) == MIB
    with pytest.raises(ValueError):
        service.parse_inline_files(files + [entry(1)])


@pytest.mark.parametrize("sizes", [[1] * 33, [MIB + 1], [MIB + 3], [MIB] * 4 + [1]])
def test_overflow_does_not_decode_even_the_first_entry(service, monkeypatch, sizes):
    def reject_decode(*args, **kwargs):
        pytest.fail("payload decoded before aggregate admission")

    files = [entry(size) for size in sizes]
    monkeypatch.setattr(base64, "b64decode", reject_decode)
    with pytest.raises(ValueError):
        service.parse_inline_files(files)


@pytest.mark.parametrize("tail", [0, 1])
def test_aggregate_boundary(service, tail):
    files = [entry(MIB)] * 3 + [entry(MIB - tail)]
    assert sum(len(data) for _, data in service.parse_inline_files(files)) == 4 * MIB - tail


@pytest.mark.parametrize(
    "bad_path",
    [
        "",
        ".",
        "./",
        "..",
        "a/../b",
        "/abs",
        "C:\\test",
        "./C:/evil.txt",
        "./C:\\evil.txt",
        "dir/C:/evil.txt",
        "dir/C:evil.txt",
        "a\x00b",
        "x" * 4097,
    ],
)
def test_invalid_path_is_rejected(service, bad_path):
    with pytest.raises(ValueError):
        service.parse_inline_files([{**entry(1), "path": bad_path}])


@pytest.mark.parametrize(("given", "written"), [("./main.py", "main.py"), ("src//a.py", "src/a.py"), ("dir/./x", "dir/x")])
def test_harmless_path_forms_are_normalized(service, given, written):
    assert service.parse_inline_files([{**entry(1), "path": given}]) == [(written, b"x")]


@pytest.mark.parametrize("limit", ["workspace_cap_mb", "max_upload_mb"])
@pytest.mark.parametrize("cap", [0, -1])
def test_non_positive_policy_cap_means_unset(service, monkeypatch, limit, cap):
    monkeypatch.setattr(service.policy.cfg, limit, cap)
    assert service.parse_inline_files([entry(MIB)]) == [("dir/test.bin", b"x" * MIB)]


@pytest.mark.parametrize("bad", ["a", "!@#$", "a===", "YQ==Zg==", "Y Q=", "é==="])
def test_bad_encoding_preserves_error_and_index(service, bad):
    with pytest.raises(ValueError, match="invalid inline file at index 1"):
        service.parse_inline_files([entry(1), {"path": "bad", "content_b64": bad}])


def test_mcp_accepts_empty_inline_file_and_rejects_null_content(service):
    assert decode_inline_files([entry(0)], service.policy.cfg, mcp=True) == [("dir/test.bin", b"")]
    with pytest.raises(ValueError, match=r"files\[0\] must include path and content_b64"):
        decode_inline_files([{"path": "dir/test.bin", "content_b64": None}], service.policy.cfg, mcp=True)
