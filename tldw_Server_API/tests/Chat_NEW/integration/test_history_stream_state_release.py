"""A history-admitted stream keeps working after the handler releases its call state (TASK-13950.26 PR F1).

The stream body emits the admission frame from the call state after the handler has returned, so the release
must keep plain data slots such as ``history_admission``.
"""

import pytest

from tldw_Server_API.tests.Chat.integration.test_chat_completion_state_release import (  # noqa: F401 -- pytest discovers the imported fixtures in this module
    _closure_slots_still_set,
    seen_states,
)
from tldw_Server_API.tests.Chat_NEW.integration.test_history_branch_admission_api import (  # noqa: F401 -- pytest discovers the imported fixtures in this module
    history_api,
    select,
)
from tldw_Server_API.tests.Chat_NEW.integration.test_history_continuation_api import answered, continue_reply, events

pytestmark = pytest.mark.integration


def test_a_history_admitted_stream_still_emits_its_frame_before_release(history_api, seen_states):
    client, db, cid, headers = history_api
    original = answered(client, cid, headers)
    response = continue_reply(client, cid, headers, select(client, cid, headers, after="a1"), stream=True)

    assert response.status_code == 200, response.text
    frames = events(response, True)
    assert next(f["tldw_history_admission_v1"] for f in frames if "tldw_history_admission_v1" in f) == original
    (state,) = seen_states
    assert _closure_slots_still_set(state) == []
