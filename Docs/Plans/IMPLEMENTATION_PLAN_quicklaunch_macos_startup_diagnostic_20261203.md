# Frozen macOS quick-launch startup diagnostic

Task: TASK-13260.278.18.83.95. Historical startup cause remains unknown.

ADR assessment: no new durable architecture rule. This observes the existing launcher
and readiness contracts without changing them; task changes follow ADR-059.

## Stage 1: Characterize the observer
**Goal**: Prove delegation and metadata bounds without sockets or application processes.
**Success Criteria**: Original call arguments, return/error identity and exec remain intact;
closed metadata rejects arbitrary text, invalid numbers and unowned files.
**Tests**: Pure import/method/probe/exec controls, schema and file-boundary controls.
**Status**: Complete

## Stage 2: Add the temporary hosted diagnostic
**Goal**: Observe the exact frozen test on macOS Python 3.12 and 3.13.
**Success Criteria**: Application checkout remains 5ed9317ce0a8b82dd20a65cf2ecff777718ca963;
only the original proxy-health case runs, preserving 5s/2s/90s/300s limits and all
assertions. Runtime fixture observation delegates rather than replacing operations.
Existing UAT390/391 paths, workflow and runtime are untouched.
**Tests**: Workflow admission/source/test/budget contracts and injection inversion.
**Status**: Complete

## Stage 3: Verify and hand off
**Goal**: Hand frozen source to independent review and root-owned publication.
**Success Criteria**: Pure controls, scoped static/security checks and independent review
are recorded honestly. No local runtime or network actions. Missing/incomplete observer
evidence cannot support a causal conclusion. A successful diagnostic does not explain
the historical failures or qualify the full native suite.
**Tests**: Ruff, Black, actionlint, baseline/current Bandit and source guard comparisons.
**Status**: In Progress

Local evidence: 48 pure controls pass with three inherited warnings, natural exit 0,
0.91 pytest seconds. These include the serialized child/probe under fake imports,
exec and HTTP boundaries, original error identity, private metadata leaves, incomplete
records, source/observer admission, failure retention and timing excluding each
wrapper's own surrounding record IO. No local application process, socket, thread, sampler, frame inspection or signal
instrumentation runs in these controls. The original generated API body and health
snippet remain exact beneath the observation prefix.

The frozen project's default watchdog is thread, but both actual frozen Mac owners
override it: ci.yml lines5475-5476 select signal for Mac312, and lines8415-8416 select
signal on the Mac313 release axis. The workflow therefore retains its existing
300/signal profile. The plugin now verifies effective CLI/environment/ini timeout
precedence and signal method before creating metadata. One pure contract reads both
immutable owner commands, and five actual configuration controls cover the admitted
profile and method/budget drift. The initial targeted result was five failures and
two passes: four missing-profile refusals were real causal failures; the positive
control also compared sampled elapsed time with zero, a fixture error corrected by
normalizing only that already-schema-validated elapsed field. The final full module
passes. The new-section Black correction was whole-module AST-identical.

Ruff, Black, cached actionlint and whitespace checks pass. Raw Bandit exits1 with
63 LOW findings (59 B101, two B404 and two B603) plus four MEDIUM B102, zero HIGH
findings and zero scan errors. Growth from the earlier 54 LOW is seven new assertion
sites and the read-only frozen-owner Git import/call. Root independently reviewed
the four unchanged trusted execution boundaries: final test lines457/467/473/540
(formerly393/403/409/476). They execute checked-in serialized observation code plus
fixed literal health/fixture source under fake imports, exec and HTTP boundaries;
the fixture hash is verified, paths are repr-quoted data, and URL input remains argv
data. Root's disposition is test-only trusted-code-execution false positives, not
arbitrary user code or product vulnerabilities. All four remain UNSUPPRESSED: no
nosec, alternate loader, threshold or baseline change, and no Bandit-green claim.
No native diagnostic has run. The original pytest watchdog is unchanged and adds no
diagnostic signal mechanism. Completed paired durations exclude their own surrounding writes; event
ordering and bootstrap still have observer effects. A composite bind duration includes
nested socket-bind/FQDN record overhead; use leaf durations for those operations.
An unpaired fqdn_begin never proves DNS
causality, and a passing diagnostic cannot explain the historical failures.

Final source freeze: workflow5d134a199997a0d819eb6bd179ac8ebc3878b19ce919ee30196fcfa91b78189c;
plugin8235b134c2f13204a67b3e61355763970442b531bd8614169adc66d937d476bd;
tests9c3c9ec44f14c5a5123bd8892d590b8953bef360f505d67b8cf89fb589417798.
Root independently cleared the final delta, source and security disposition at these
hashes. Final index review, root-owned publication and actual hosted qualification
remain pending; Stage3/AC3 stay open. All Task95 files are frozen after recording this
clearance.
