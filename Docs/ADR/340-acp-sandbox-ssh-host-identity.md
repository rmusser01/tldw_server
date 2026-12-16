# ADR-340 — Bind ACP SSH host identity to the provisioned sandbox run

**Status:** Proposed
**Date:** 2026-12-16
**Backfilled from:** not backfilled
**Decision owner:** ACP transport maintenance session
**Related task:** TASK-15721.2971
**Related spec/plan:** [ACP sandbox SSH](../Design/ACP_Sandbox_SSH.md)

## Decision

The ACP SSH proxy must verify the peer against the Ed25519 public key reported by the trusted sandbox entrypoint during startup of that run.

## Context

An authorized ACP session can outlive the service at a particular loopback port. The client's SSH key proves the server's right to log in. The proxy also needs to establish which sandbox it is connecting to before opening a terminal.

The trusted image and run stream are part of provisioning. When requested, the entrypoint derives the public key from the file configured for sshd and writes it on the first stdout line before launching the agent. The server consumes this one line during creation and saves the public key with the run ID in the sandbox control record. A restored session uses the stored identity. Later agent output cannot replace it. Existing client key persistence remains opt-in.

## Alternatives considered

| Option | Why rejected |
| --- | --- |
| Learn the key during the first proxy connection | The port could already belong to another run. |
| Keep permanent host entries by address | Ephemeral runs reuse addresses and rotate keys independently. |

## Consequences

Both AsyncSSH and OpenSSH check the same key. Missing metadata disables SSH while leaving ACP messaging available. A changed identity ends the SSH connection. Operators rebuild the image and create a fresh sandbox session to provision a new identity. Existing runs cannot enroll through a reconnect. Deploy only trusted sandbox images that control startup stdout before the agent starts.
