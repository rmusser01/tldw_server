"""Server paths of either style stay out of the error text a chat client sees (TASK-18551)."""

import pytest

from tldw_Server_API.app.core.Chat.chat_orchestrator import _sanitize_error_for_client

pytestmark = pytest.mark.unit


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        pytest.param("cannot open /srv/jane/m.gguf: denied", "cannot open [PATH]: denied", id="posix"),
        pytest.param(r"cannot open C:\Users\jane\m.gguf: denied", "cannot open [PATH]: denied", id="drive"),
        pytest.param("cannot open C:/Users/jane/m.gguf: denied", "cannot open [PATH]: denied", id="drive-slash"),
        pytest.param(r"open 'C:\\Users\\Jane Doe\\m.gguf'", "open '[PATH]", id="escaped-with-space"),
        pytest.param(r'{"path": "D:\\Jane (x86), Inc\\a", "code": 5}', '{"path": "[PATH]", "code": 5}', id="json"),
        pytest.param(r"open \\nas01\jane\m.gguf: denied", "open [PATH]: denied", id="unc"),
        pytest.param(r"open \\\\nas01\\jane\\m.gguf: denied", "open [PATH]: denied", id="escaped-unc"),
        pytest.param(r"open \\?\C:\Users\jane\m.gguf: denied", "open [PATH]: denied", id="extended"),
        pytest.param(r"open \\?\UNC\nas01\jane\m.gguf: denied", "open [PATH]: denied", id="extended-unc"),
        pytest.param(r"open \\nas01@SSL\dav\jane: denied", "open [PATH]: denied", id="webdav"),
        pytest.param("open \\\\nas01/jane/m.gguf: denied", "open [PATH]: denied", id="unc-slash"),
        pytest.param(r"open model_C:\Users\jane\m.gguf: denied", "open model_[PATH]: denied", id="after-word"),
        pytest.param(r"copy C:\jane\a to D:\jane\b: denied", "copy [PATH][PATH]: denied", id="two-paths"),
    ],
)
def test_server_paths_are_hidden(raw: str, expected: str) -> None:
    assert _sanitize_error_for_client(raw) == expected


def test_url_scheme_ending_like_a_drive_letter_hides_only_the_url() -> None:
    assert _sanitize_error_for_client("s3a://bucket/key is not reachable") == "s3a:[PATH] is not reachable"


@pytest.mark.parametrize("text", ["ratio 3:4 is invalid", r"unknown escape \d in pattern", "field a: required"])
def test_text_without_a_path_is_unchanged(text: str) -> None:
    assert _sanitize_error_for_client(text) == text
