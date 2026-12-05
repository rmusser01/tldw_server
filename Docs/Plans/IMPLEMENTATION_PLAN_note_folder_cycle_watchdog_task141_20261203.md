# Keep the existing note-folder cycle watchdog portable

Task: TASK-13260.278.18.83.141. Original application: 5ed9317ce0a8b82dd20a65cf2ecff777718ca963.

## Stage 1: Bind the failure and reproduce the timer boundary
**Goal:** Separate Windows-incompatible timer setup from cycle behavior.
**Success Criteria:** Preserve original job/log provenance and identify a genuine failure with missing POSIX timer APIs in an isolated Python test process.
**Tests:** The unchanged real descendant-cycle test with Windows-style timer absence; no real signal delivery or native instrumentation.
**Status:** Complete

Original Win313 job144555934297/run47175053907/dispatch/attempt1/ci.yml ran on runner1000985404. Its once-consumed log242927B/2037lines/SHAcd66bef58d915b73c3c54befeb5cce0175ce67cfd826c63d65cad9fc793ed7f0 ends with1FAILED126PASS9SKIP and an INTERNALERROR calling missing signal.setitimer. Complete annotation binding8f1b46013c7d1e4bdfce55feea239ab43de10e1ce80f6a2f5de9f9fb0742fb05 is retained in RAM. Progress ends at test_note_folders.py after eight dots. Source places an explicit2second signal-method marker next; this is a strong source candidate, not an observed failing node or proof its body ran. Historical original cause remains bounded to observed evidence.

## Stage 2: Preserve the guard with the supported timer
**Goal:** Select the existing thread timer without changing the test's behavior.
**Success Criteria:** Only the marker method changes. Exact2second deadline, func_only, real cycle operation, transaction and original assertions remain.
**Tests:** Same isolated actual target GREEN, complete note-folder module, and an isolated synthetic hang terminated by the original deadline.
**Status:** Complete

## Stage 3: Review and publish
**Goal:** Make a minimal, independently reviewed repair available in PR4264.
**Success Criteria:** Syntax and scoped baseline/current Ruff/Black/Bandit checks; exact source inverse; independent actual and staged review; normal commit/push. Actual native Windows execution remains separate and open.
**Tests:** Exact original body/AST assertions unchanged, no new findings or suppressed controls, and ordinary configured cached hooks.
**Status:** In Progress

ADR required: no. No production, persistence, ownership or timer-budget rule changes. This test adopts the repository's existing Windows-supported thread method while preserving its stricter deadline. ADR059/084 govern tracking; accepted rationale is unchanged.

RootTask141TDD: unchangedrealcyclecase withWindows-stylemissingPOSIXtimers =>1FAIL/INTERNALERROR/natural3/2.88pytest5.519outer/56031B SHA6779a55d8009197e7d1b0a83601c67ffacac5c0ab26e7a6018b4ce7eb756235b. ONLYmarker methodsignal→thread. Samecase1PASS/natural0/2.55pytest5.468outer/7080B SHAbb676d7357dda1f9b69837d62556ce3aee4a2d6b2c5fc061c17a766582580176. Whole18case module18PASS6warn16.17s/natural0; targetsubsetnotextra. Exact2secASTmarker/func_only syntheticblockedbody underrealpytest-timeoutthread/noPOSIXAPIs rejectednatural1 at2.249outer/6630B SHAbf7b5cd379ff63dbf98edbef8155dd2daf639099c1603ab3abbce98da94c6752. Firstcontrol'sover-specificoutputmatcherfailed andwasinvalidated; correctedactualTimeoutbanner/blockedcase/noINTERNALERROR/elapsed-boundcontrolpassed. RootwholeBYTEinverseexact3331/body+allassertsunchanged. Source25326B SHAe2945ec1116a18948d1232c397ceeb803c41f0090b16fa1347159b584cb7be5f. Ruff0baseline=current,Blacksameinheriteddrift1,noformatgrowth;rawBandit66LOWB101baseline=current/0M/H/errors/no suppression. No nativeWindowsqualification/noobservedoriginalnodeidentity/fullownerclaim. Independentactualreview/publicationpending.
