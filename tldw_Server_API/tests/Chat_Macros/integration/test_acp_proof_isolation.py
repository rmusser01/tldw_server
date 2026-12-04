"""Offline guardrails for the ACP Landlock proof launcher."""

import errno

import pytest


def _isolation():
    from tldw_Server_API.tests.Chat_Macros import acp_proof_isolation

    return acp_proof_isolation


def test_only_eacces_qualifies_as_a_denial():
    isolation = _isolation()

    def fail(code):
        raise OSError(code, "synthetic canary")

    isolation.require_denied("read", lambda: fail(errno.EACCES))
    for code in (errno.ENOENT, errno.EPERM, errno.ECONNREFUSED, errno.ENETUNREACH):
        with pytest.raises(OSError) as error:
            isolation.require_denied("read", lambda: fail(code))
        assert error.value.errno == code
    with pytest.raises(RuntimeError, match="read was not denied"):
        isolation.require_denied("read", lambda: None)


def test_minimum_abi_handles_mutations_and_tcp_or_refuses_to_launch():
    isolation = _isolation()

    with pytest.raises(RuntimeError, match="ABI 4"):
        isolation.access_masks(3)

    fs, net = isolation.access_masks(4)
    assert fs == (1 << 15) - 1  # includes REFER and TRUNCATE
    assert net == 0b11  # TCP bind and connect
    assert isolation.access_masks(5) == (fs | (1 << 15), net)  # device ioctl
