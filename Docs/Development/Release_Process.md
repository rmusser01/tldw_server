# Release Process

This is the authoritative local operator path for cutting a release. Use [Docs/Release_Checklist.md](../Release_Checklist.md) for the broad readiness checklist before you start, but run the release from this document.

## Supported Commands

- `make release` runs the default patch flow.
- `make release-patch` cuts the next patch release.
- `make release-minor` cuts the next minor release.

All three commands call `Helper_Scripts/release.py`, which:

1. fetches `origin/main`
2. requires the local branch to be `main` and exactly aligned with pre-bump `origin/main`
3. reads required checks from `Docs/Development/CI_REQUIRED_GATES.md`
4. verifies the reviewed PR tree and full release qualification on the exact pre-bump `origin/main` commit
5. updates release metadata and source docs, creates the release commit, tags it, pushes `main`, then creates the GitHub Release

## Verify a promotion

Before merging, confirm that the PR is up to date with `main`. Check the PR head with
`gh pr checks <number>` and require success for `All required checks pass (v1)`,
`Main PR release qualification` and `frontend-license-policy/trusted/main` even during rollout.
The latter two remain independent protections. Confirm all container matrix images built.

After the main push finishes, run this from the reviewed checkout with an authenticated GitHub CLI.

```bash
python Helper_Scripts/release.py --verify-main
```

This fetches main and prints the verified SHA. Git may also fetch existing remote tags.
Verification leaves version files unchanged and never creates or pushes a new release tag
or publishes a release. Compare the verified SHA with the PR merge SHA before proceeding.
If the release PR already includes the version bump, do not bump it again.

- One merged PR must match both parents of the main tip. Its head tree must equal the merge tree.
- The latest matching pull request run of `required-checks.yml` must contain a successful aggregate
  for that PR, head and base. The seven compatibility jobs can skip while they remain in the list.
- The latest `publish-pypi.yml` main push for the merge SHA must have succeeded at
  `Qualify the publication commit / Full release qualification`. A manual dispatch cannot substitute.
- A missing job or an incomplete attempt stops the check. Inspect the original run and rerun it
  in full if necessary. Old merges predating the evidence contract cannot be certified this way.

The fresh bump path also rechecks the checkout before writing metadata. Existing recovery paths
resume an earlier operation. Verify the original promotion independently before using those paths.
See [ADR-335](../ADR/335-main-merge-release-evidence.md).

## Branch Rule

`main` is the only supported source branch for this rollout. The helper aborts on any other branch because the required-check gate is defined against `origin/main`, the release commit is meant to land directly on `main`, and pushing that release commit republishes `main` snapshots before the GitHub Release drives formal publication.

## Artifact Boundary

Treat main snapshots republish as a first-class side effect of the release command.

- Formal release artifacts are the `app`, `worker`, and `audio-worker` images published by the GitHub Release workflow with versioned release tags.
- During the frontend licensing freeze, the only `main` snapshot is the rolling
  GHCR GPL backend `app` image. WebUI and Admin UI remain build-checked but are
  not published.
- Pushing the release commit republishes `main` snapshots before GitHub Release publication triggers the formal Docker release artifacts.
- `Docs/_site/` is generated documentation-site output, not release source material. It remains ignored and is not staged by the release helper.

## Retry And Recovery

First record the intended version, verified SHA and any existing local and remote tags.
The bump command computes the **next** version from the checkout. Running it from a
checkout that already contains 0.1.48 selects 0.1.49, even if publishing 0.1.48 failed.

- If the push to `origin/main` fails with non-fast-forward, stop, fetch and reconcile with the new tip. Never force-push.
- If the version is already committed or tagged, do not run another bump. Verify the
  exact promotion commit and inspect `git ls-remote origin refs/tags/v0.1.48` and
  `gh release view v0.1.48` (substitute the intended version).
- If a remote tag exists without a GitHub Release, verify its peeled commit against
  the approved SHA and recover the GitHub Release from that existing tag after approval.
  Stop on any mismatch. Never move a published tag.
- If the GitHub Release already exists, verify its artifacts and publication workflows.

## PyPI Boundary

PyPI is outside the automatic GitHub Release path in this rollout. The release command only handles the local release commit, tag push, snapshot republish, and GitHub Release publication that drives Docker release images. PyPI publishing is handled by `publish-pypi.yml`: manual dispatch remains available, and pushes to `main` that change `pyproject.toml` may publish only when the version is missing from PyPI and the workflow test gate passes.
