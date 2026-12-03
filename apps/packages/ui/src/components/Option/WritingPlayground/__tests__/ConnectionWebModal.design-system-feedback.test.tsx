// @vitest-environment jsdom
import { render, screen } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

type QueryResult = {
  data?: unknown
  isFetching?: boolean
}

const mockState = vi.hoisted(() => ({
  activeProjectId: null as string | null,
  queryResults: [] as QueryResult[],
}))

vi.mock("@/hooks/useChatDraftOwner", () => ({
  useChatDraftOwner: () => ({
    ownerKey: "test-owner", verificationState: "ready",
    requestScope: { config: { serverUrl: "https://manuscript.test", authMode: "single-user" }, userId: null }
  })
}))
vi.mock("@/store/writing-playground", () => ({
  useWritingPlaygroundStore: () => ({
    activeProjectId: mockState.activeProjectId,
  }),
}))

vi.mock("@tanstack/react-query", () => ({
  useQuery: vi.fn(
    () =>
      mockState.queryResults.shift() ?? {
        data: undefined,
        isFetching: false,
      },
  ),
}))

import { ConnectionWebModal } from "../modals/ConnectionWebModal"

const CLOSED_HANDLER = vi.fn()

const setQueryResults = (results: QueryResult[]) => {
  mockState.queryResults = results
}

const renderModal = () => {
  render(<ConnectionWebModal open onClose={CLOSED_HANDLER} />)
}

describe("ConnectionWebModal design-system feedback states", () => {
  beforeEach(() => {
    CLOSED_HANDLER.mockReset()
    mockState.activeProjectId = null
    setQueryResults([])
  })

  it("renders the project-required state through EmptyState", () => {
    renderModal()

    expect(screen.getByText("Select a project first")).toBeInTheDocument()
    expect(
      screen
        .getByText("Select a project first")
        .closest('[data-ds-component="EmptyState"]'),
    ).toBeInTheDocument()
  })

  it("renders the loading branch through LoadingState", () => {
    mockState.activeProjectId = "project-1"
    setQueryResults([
      { data: undefined, isFetching: true },
      { data: undefined, isFetching: false },
      { data: undefined, isFetching: false },
    ])

    renderModal()

    expect(
      document.body.querySelector('[data-ds-component="LoadingState"]'),
    ).toBeInTheDocument()
  })

  it("renders the no-data state through EmptyState", () => {
    mockState.activeProjectId = "project-1"
    setQueryResults([
      { data: { characters: [] }, isFetching: false },
      { data: { relationships: [] }, isFetching: false },
      { data: { items: [] }, isFetching: false },
    ])

    renderModal()

    expect(
      screen.getByText("Add characters or world info to visualize connections"),
    ).toBeInTheDocument()
    expect(
      screen
        .getByText("Add characters or world info to visualize connections")
        .closest('[data-ds-component="EmptyState"]'),
    ).toBeInTheDocument()
  })
})
