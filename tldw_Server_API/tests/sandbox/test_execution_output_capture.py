"""Local sandbox output retention with live and inherited pipe writers."""

from __future__ import annotations

import os
import subprocess  # nosec B404
import sys

import pytest

from tldw_Server_API.app.core.Sandbox.runners.output_capture import capture_tail


@pytest.mark.parametrize("count", [0, 9, 10, 11, 65537, 2097152])
def test_host_capture_retains_separate_tails(count: int) -> None:
    """The last ten bytes survive even if both streams exceed pipe capacity."""
    with capture_tail(10) as stdout, capture_tail(10) as stderr:
        result = subprocess.run(  # nosec B603
            [
                sys.executable,
                "-c",
                "import sys\nn=int(sys.argv[1])\n"
                "sys.stdout.buffer.write(b'a'*n+b'end')\n"
                "sys.stderr.buffer.write(b'b'*n)\n"
                "sys.exit(7)",
                str(count),
            ],
            stdout=stdout.writer,
            stderr=stderr.writer,
            timeout=10,
            check=False,
        )
    assert result.returncode == 7
    assert stdout.data == b"a" * min(count, 7) + b"end"
    assert stderr.data == b"b" * min(count, 10)
    assert stdout.truncated == (count + 3 > 10)
    assert stderr.truncated == (count > 10)


def test_host_capture_closes_with_inherited_writer() -> None:
    """A child retaining a duplicate descriptor must not delay exit until EOF."""
    with capture_tail(10) as stream:
        inherited = os.dup(stream.writer.fileno())
        stream.writer.write(b"final")
    try:
        assert stream.data == b"final"
        assert stream.writer.closed
        with pytest.raises(BrokenPipeError):
            os.write(inherited, b"late")
    finally:
        os.close(inherited)
