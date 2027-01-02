// @vitest-environment jsdom
import React from "react"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { ReviewChanges } from "../StudioPane/ReviewChanges"
import { bindWorkspaceArtifactOrigin } from "@/store/workspace-artifact-codec"
import { exampleReview } from "./review-changes-fixture"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (_: string, fallback: string) => fallback })
}))

const accept = () => fireEvent.click(screen.getByRole("button", { name: "Accept into draft" }))
const stale = /This suggestion is no longer current/
afterEach(cleanup)

describe("Review changes · private Studio prototype", () => {
  it("compares literal citations and builds the full revised draft only after explicit acceptance", async () => {
    const input = exampleReview()
    const { review, proposal } = input
    const original = review.content!
    Object.freeze(review)
    const recheck = vi.fn(async () => exampleReview())
    render(<ReviewChanges {...input} recheck={recheck} />)
    expect(screen.getByText(proposal.target.text)).toBeVisible()
    expect(screen.getByText(proposal.replacement)).toBeVisible()
    for (const source of proposal.passages) {
      expect(screen.getByText(source.snippet)).toBeVisible()
      expect(screen.getByText(source.title)).toBeVisible()
      expect(screen.getByText(source.locator)).toBeVisible()
    }
    expect(screen.queryByRole("heading", { name: "Unsaved draft" })).toBeNull()
    expect(recheck).not.toHaveBeenCalled()
    accept()
    expect(await screen.findByRole("heading", { name: "Unsaved draft" })).toHaveFocus()
    expect(screen.getByTestId("review-draft").textContent).toBe(original.replace(proposal.target.text, proposal.replacement))
    expect(recheck).toHaveBeenCalledTimes(1)
    expect(screen.queryByRole("button", { name: "Accept into draft" })).toBeNull()
    expect(review.content).toBe(original)
    fireEvent.click(screen.getByRole("button", { name: "Discard draft" }))
    expect(screen.queryByTestId("review-draft")).toBeNull()
    expect(review.content).toBe(original)
  })

  it("withholds an old account's proposal even when report and version identifiers collide", () => {
    const input = exampleReview()
    const review = bindWorkspaceArtifactOrigin(JSON.parse(JSON.stringify(input.review)), "other", input.workspaceId)
    render(<ReviewChanges {...input} scopeKey="other" review={review} recheck={vi.fn()} />)
    expect(screen.queryByText(input.proposal.passages[0].snippet)).toBeNull()
    expect(screen.getByRole("alert")).toHaveTextContent(stale)
  })

  it("does not offer two versions of the same source under whitespace aliases", () => {
    const input = exampleReview()
    input.proposal.passages[1].sourceId = " " + input.proposal.passages[0].sourceId
    render(<ReviewChanges {...input} recheck={vi.fn()} />)
    expect(screen.queryByRole("button")).toBeNull()
    expect(screen.getByRole("alert")).toHaveTextContent(stale)
  })

  it("dismisses without rechecking or changing the selected review", () => {
    const input = exampleReview()
    const recheck = vi.fn()
    render(<ReviewChanges {...input} recheck={recheck} />)
    fireEvent.click(screen.getByRole("button", { name: "Dismiss" }))
    expect(recheck).not.toHaveBeenCalled()
    expect(screen.queryByText(input.proposal.passages[1].snippet)).toBeNull()
    expect(input.review.content).toBe(exampleReview().review.content)
  })

  it.each(["saved version", "restored version", "body", "first source", "second source", "run", "approval",
    "locator", "quote", "occurrence", "replacement", "ledger", "workspace", "revoked", "offline"])(
    "withdraws both passages on a stale or unavailable recheck · %s", async reason => {
      const input = exampleReview()
      const fresh = exampleReview()
      const [first, second] = fresh.proposal.passages
      switch (reason) {
        case "saved version": fresh.review.workspaceArtifactVersion = 4; break
        case "restored version": fresh.review.artifactVersionId = "restored"; break
        case "body": fresh.review.content += "Changed elsewhere."; break
        case "first source": first.sourceVersion = "2"; break
        case "second source": second.sourceVersion = "2"; break
        case "run": first.runId = "new-run"; break
        case "approval": second.reviewVersion++; break
        case "locator": second.start++; second.end++; break
        case "quote": second.snippet = second.snippet.replace("20", "22"); break
        case "occurrence": first.occurrenceId = "other"; break
        case "replacement": fresh.proposal.replacement += " More."; break
        case "ledger": first.revision++; break
        case "workspace": fresh.proposal.workspaceId = "other"; break
      }
      const recheck = async () => {
        if (reason === "offline") throw new Error("private marker")
        return reason === "revoked" ? null : fresh
      }
      render(<ReviewChanges {...input} recheck={recheck} />)
      accept()
      expect(await screen.findByRole("alert")).toHaveTextContent(stale)
      expect(screen.queryByText(/private marker/)).toBeNull()
      expect(screen.queryByTestId("review-draft")).toBeNull()
      expect(screen.queryByText(input.proposal.passages[0].snippet)).toBeNull()
      expect(screen.queryByText(input.proposal.passages[1].snippet)).toBeNull()
      expect(input.review.content).toBe(exampleReview().review.content)
    }
  )

  it.each(["other account", "other workspace", "restored JSON", "shared", "redacted", "removed", "wrong kind",
    "pending", "unverified", "rejected", "missing approval", "bad span", "same source", "same occurrence",
    "missing citation", "unknown citation", "target mismatch", "superseded"])(
    "never displays unauthorized or ambiguous input · %s", reason => {
      const input = exampleReview()
      const { review, proposal } = input
      const [first, second] = proposal.passages
      switch (reason) {
        case "other account": input.scopeKey = "other"; break
        case "other workspace": input.workspaceId = "other"; break
        case "restored JSON": input.review = JSON.parse(JSON.stringify(review)); break
        case "shared": review.ownerScope = "shared"; break
        case "redacted": Object.assign(review, { redaction: { supportSafe: false } }); break
        case "removed": review.removedFromStudio = true; break
        case "wrong kind": review.type = "data_table"; break
        case "pending": Object.assign(proposal, { state: "pending" }); break
        case "unverified": Object.assign(first, { machineStatus: "unverified" }); break
        case "rejected": Object.assign(second, { action: "reject" }); break
        case "missing approval": second.reviewVersion = 0; break
        case "bad span": first.end++; break
        case "same source": second.sourceId = first.sourceId; break
        case "same occurrence": second.occurrenceId = first.occurrenceId; break
        case "missing citation": proposal.replacement = "Only [R1]."; break
        case "unknown citation": proposal.replacement += " [R3]"; break
        case "target mismatch": proposal.target.start++; break
        case "superseded": proposal.artifactRevision++; break
      }
      render(<ReviewChanges {...input} recheck={vi.fn()} />)
      expect(screen.queryByText(review.title)).toBeNull()
      expect(screen.queryByText(first.snippet)).toBeNull()
      expect(screen.queryByRole("button")).toBeNull()
    }
  )

  it("uses Unicode point offsets to replace exactly the selected occurrence and never renders HTML", async () => {
    const input = exampleReview()
    const { review, proposal } = input
    const prefix = "🌿 " + proposal.target.text + " "
    review.content = prefix + proposal.target.text
    proposal.target.start = Array.from(prefix).length
    proposal.target.end = Array.from(review.content).length
    proposal.replacement = "<b>$&</b> [R1] [R2]"
    const { container } = render(<ReviewChanges {...input} recheck={async () => input} />)
    accept()
    expect((await screen.findByTestId("review-draft")).textContent).toBe(prefix + proposal.replacement)
    expect(container.querySelector("b")).toBeNull()
  })

  it("revokes an accepted in-memory draft when either live passage changes", async () => {
    const input = exampleReview()
    const recheck = async () => input
    const view = render(<ReviewChanges {...input} recheck={recheck} />)
    accept()
    await screen.findByTestId("review-draft")
    input.proposal.passages[0].reviewVersion++
    view.rerender(<ReviewChanges {...input} recheck={recheck} />)
    expect(screen.queryByTestId("review-draft")).toBeNull()
    expect(screen.getByRole("alert")).toHaveTextContent(stale)
  })

  it("prevents double acceptance and discards late results after an account change", async () => {
    const input = exampleReview()
    let finish!: (value: typeof input) => void
    const recheck = vi.fn((_signal: AbortSignal) => new Promise<typeof input>(resolve => { finish = resolve }))
    const view = render(<ReviewChanges {...input} recheck={recheck} />)
    accept()
    accept()
    expect(recheck).toHaveBeenCalledTimes(1)
    view.rerender(<ReviewChanges {...input} scopeKey="new-owner" recheck={recheck} />)
    await waitFor(() => expect(recheck.mock.calls[0][0].aborted).toBe(true))
    await act(async () => { finish(input) })
    expect(screen.queryByTestId("review-draft")).toBeNull()
    expect(screen.queryByText(input.review.title)).toBeNull()
  })
})
