// @vitest-environment jsdom
import React from "react"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { usePersonalContextInspector } from "@/hooks/chat/usePersonalContextInspector"
import commonEn from "@/assets/locale/en/common.json"
import { PersonalContextInspectorSection } from "../PersonalContextInspectorSection"

const lookupLocale = (obj: Record<string, unknown>, path: string): unknown =>
  path.split(".").reduce<unknown>((acc, key) => {
    if (acc && typeof acc === "object" && key in acc) {
      return (acc as Record<string, unknown>)[key]
    }
    return undefined
  }, obj)

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, defaultValueOrOptions?: unknown) => {
      if (key.startsWith("common:")) {
        const resolved = lookupLocale(
          commonEn as unknown as Record<string, unknown>,
          key.slice("common:".length)
        )
        if (resolved !== undefined) return resolved
      }
      return typeof defaultValueOrOptions === "string"
        ? defaultValueOrOptions
        : typeof defaultValueOrOptions === "object" &&
            defaultValueOrOptions !== null &&
            "defaultValue" in defaultValueOrOptions
          ? String(
              (defaultValueOrOptions as { defaultValue?: unknown })
                .defaultValue || key
            )
          : key
    }
  })
}))

describe("Horizon 2.1: PersonalContextInspectorSection (X04, X07-X08)", () => {
  afterEach(() => {
    cleanup()
  })

  it("renders agent-visible snapshot, excluded provenance counts, pending proposal edit-and-accept, and workspace project instructions", async () => {
    const onToggleRuntime = vi.fn(async () => {})
    const onReviewProposal = vi.fn(async () => {})

    render(
      <PersonalContextInspectorSection
        snapshot={{
          state: "available",
          runtime_enabled: true,
          runtime_policy_version: "rp-1",
          manifest_version: "mv-3",
          snapshot_version: "snap-abc12345",
          workspace_id: "ws-1",
          pending_proposal_count: 1,
          excluded_counts: {
            user_only: 2,
            expired: 1,
            inactive_or_deleted: 0,
            other_scope: 0,
            runtime_disabled: 0
          },
          items: [
            {
              record_id: "rec-1",
              scope_id: "scope-global",
              kind: "preference",
              payload: {
                schema_version: 1,
                kind: "preference",
                subject: "response.style",
                polarity: "like",
                value: "Direct bullet points"
              }
            }
          ]
        }}
        proposals={[
          {
            proposal_id: "prop-1",
            operation: "create",
            rationale: "Detected preference for Rust examples",
            proposed_record: {
              record_id: "rec-new",
              kind: "preference",
              payload: {
                schema_version: 1,
                kind: "preference",
                subject: "code.examples",
                polarity: "like",
                value: "Rust"
              }
            }
          }
        ]}
        workspaceInstructions={{
          workspace_id: "ws-1",
          root_id: "root-1",
          root_kind: "host_local",
          root_path: "/repo/tldw",
          authority: "workspace_primary_root",
          items: [
            {
              filename: "AGENTS.md",
              relative_path: "AGENTS.md",
              sha256: "abcdef1234567890",
              bytes: 1200,
              excerpt: "Use backlog-py for task tracking.",
              truncated: false
            }
          ]
        }}
        onToggleRuntime={onToggleRuntime}
        onReviewProposal={onReviewProposal}
      />
    )

    // Snapshot visible + excluded provenance count
    expect(screen.getByTestId("inspector-personal-context")).toBeInTheDocument()
    expect(screen.getByText(/Direct bullet points/)).toBeInTheDocument()
    expect(screen.getByText(/2 user-only/i)).toBeInTheDocument()

    // Workspace Project Instructions provenance visible (X04)
    expect(screen.getByTestId("inspector-project-instructions")).toBeInTheDocument()
    expect(screen.getByText("AGENTS.md")).toBeInTheDocument()
    expect(screen.getByText(/abcdef12/)).toBeInTheDocument()

    const runtimeToggle = screen.getByTestId("personal-context-runtime-toggle")
    expect(runtimeToggle).toHaveClass("text-primary")
    const captions = [
      runtimeToggle,
      screen.getByTestId("personal-context-excluded-summary"),
      screen.getByText("scope-global"),
      screen.getByText("Detected preference for Rust examples"),
      screen.getByRole("button", { name: "Accept" }),
      screen.getByText("Read-only"),
      screen.getByText("Use backlog-py for task tracking.")
    ]
    for (const caption of captions) {
      expect(caption.closest(".text-caption")).toBeInTheDocument()
    }

    // Edit & Accept pending proposal (X08)
    fireEvent.click(screen.getByTestId("proposal-edit-prop-1"))
    const input = screen.getByTestId("proposal-edit-input-prop-1")
    expect(input).toHaveClass("text-caption")
    fireEvent.change(input, { target: { value: "Rust and TypeScript" } })
    fireEvent.click(screen.getByTestId("proposal-accept-prop-1"))

    await waitFor(() => {
      expect(onReviewProposal).toHaveBeenCalledWith("prop-1", "accept", {
        schema_version: 1,
        kind: "preference",
        subject: "code.examples",
        polarity: "like",
        value: "Rust and TypeScript"
      })
    })
  })

  it("renders loading state using string-valued common:loading.title without React child object crash", () => {
    render(
      <PersonalContextInspectorSection
        snapshot={null}
        proposals={[]}
        loading
      />
    )
    expect(screen.getByTestId("inspector-personal-context")).toBeInTheDocument()
    expect(screen.getByText(/loading/i)).toBeInTheDocument()
  })
})

const client = vi.hoisted(() => ({
  getPersonalContextSnapshot: vi.fn(),
  listPersonalContextProposals: vi.fn(),
  getWorkspaceInstructions: vi.fn(),
  updatePersonalContextRuntime: vi.fn(),
  reviewPersonalContextProposal: vi.fn()
}))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: client }))

function ConnectedInspector() {
  const state = usePersonalContextInspector({ enabled: true, workspaceId: "ws" })
  return <PersonalContextInspectorSection {...state}
    onToggleRuntime={state.toggleRuntime} onReviewProposal={state.reviewProposal} />
}

describe("Personal Context request recovery", () => {
  afterEach(() => {
    cleanup()
    vi.resetAllMocks()
  })

  it("retains loaded context and reports failed reads, prioritizing a changed account", async () => {
    client.getPersonalContextSnapshot.mockResolvedValue({ runtime_enabled: true, items: [] })
    client.listPersonalContextProposals.mockRejectedValue(new Error("internal_error"))
    client.getWorkspaceInstructions.mockRejectedValue(new Error("request_config_scope_changed"))
    render(<ConnectedInspector />)
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not load all Personal Context details. The active server or account changed. Reopen the page and try again."
    )
    expect(screen.getByTestId("personal-context-runtime-toggle")).toHaveAttribute("aria-pressed", "true")
  })

  it("distinguishes a failed load from a server with no saved context", async () => {
    client.getPersonalContextSnapshot.mockRejectedValue({ status: 403 })
    render(<ConnectedInspector />)
    expect(await screen.findByRole("alert")).toHaveTextContent("does not have permission")
    expect(screen.queryByText(/not initialized/)).toBeNull()
  })

  it("reports an unconfirmed change without showing server text or flipping the switch", async () => {
    client.getPersonalContextSnapshot.mockResolvedValue({ runtime_enabled: false, items: [] })
    client.updatePersonalContextRuntime.mockRejectedValue(new Error("internal_error"))
    render(<ConnectedInspector />)
    const toggle = await screen.findByTestId("personal-context-runtime-toggle")
    fireEvent.click(toggle)
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not confirm the Personal Context setting. Check Personal Context before trying again."
    )
    expect(toggle).toHaveAttribute("aria-pressed", "false")
    expect(screen.queryByText(/internal_error/)).toBeNull()
  })

  it("keeps an edited proposal open on failure and clears the alert after a successful retry", async () => {
    client.listPersonalContextProposals.mockResolvedValue({ items: [{
      proposal_id: "a", operation: "create", proposed_record: { payload: { value: "Rust" } }
    }] })
    client.reviewPersonalContextProposal.mockRejectedValueOnce({ status: 429 })
    render(<ConnectedInspector />)
    fireEvent.click(await screen.findByTestId("proposal-edit-a"))
    fireEvent.change(screen.getByRole("textbox"), { target: { value: "TypeScript" } })
    fireEvent.click(screen.getByTestId("proposal-accept-a"))
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not confirm the proposal review. Wait a moment and try again."
    )
    expect(screen.getByRole("textbox")).toHaveValue("TypeScript")
    client.listPersonalContextProposals.mockResolvedValue({ items: [] })
    fireEvent.click(screen.getByTestId("proposal-accept-a"))
    await waitFor(() => expect(screen.queryByTestId("proposal-accept-a")).toBeNull())
    expect(client.reviewPersonalContextProposal).toHaveBeenLastCalledWith("a", {
      action: "accept", payload: { value: "TypeScript" }
    })
    expect(screen.queryByRole("alert")).toBeNull()
  })
})
