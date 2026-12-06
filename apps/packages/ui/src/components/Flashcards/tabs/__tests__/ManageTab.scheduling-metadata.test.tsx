import { ConfigProvider } from "antd"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { ManageTab, buildFlashcardsWorkspaceVisibilityOptions } from "../ManageTab"
import { clearSetting } from "@/services/settings/registry"
import { FLASHCARDS_SHORTCUT_HINT_DENSITY_SETTING } from "@/services/settings/ui-settings"
import type { Flashcard } from "@/services/flashcards"
import type { ServicePromptSnapshot } from "@/services/service-prompts"
import { DEFAULT_SCHEDULER_SETTINGS_ENVELOPE } from "../../utils/scheduler-settings"
import {
  useUpdateFlashcardsBulkMutation,
  useDecksQuery,
  useFlashcardDocumentQuery,
  useManageQuery,
  useTagSuggestionsQuery,
  useUpdateFlashcardMutation,
  useUpdateDeckMutation,
  useResetFlashcardSchedulingMutation,
  useDeleteFlashcardMutation,
  useCardsKeyboardNav,
  getManageServerOrderBy
} from "../../hooks"

const {
  createDrawerMock,
  trackShortcutHintTelemetryMock,
  markdownSnippetMock,
  markdownWithBoundaryMock
} = vi.hoisted(() => ({
  createDrawerMock: vi.fn(
    (props: {
      open?: boolean
      initialDeckId?: number | null
      includeWorkspaceItems?: boolean
      workspaceId?: string | null
    }) =>
      props.open ? (
        <div data-testid="mock-create-drawer">
          <span data-testid="mock-create-drawer-initial-deck-id">
            {String(props.initialDeckId ?? "")}
          </span>
          <span data-testid="mock-create-drawer-include-workspace">
            {String(props.includeWorkspaceItems ?? false)}
          </span>
          <span data-testid="mock-create-drawer-workspace-id">
            {String(props.workspaceId ?? "")}
          </span>
        </div>
      ) : null
  ),
  trackShortcutHintTelemetryMock: vi.fn().mockResolvedValue(undefined),
  markdownSnippetMock: vi.fn(({ content }: { content: string }) => (
    <div data-testid="markdown-snippet">{content}</div>
  )),
  markdownWithBoundaryMock: vi.fn(({ content }: { content: string }) => (
    <div data-testid="markdown-with-boundary">{content}</div>
  ))
}))

vi.mock("react-i18next", async () => {
  const { createInstance } = await import("i18next")
  const { default: ICU } = await import("@/i18n/icu-format")
  const instance = createInstance().use(ICU)
  await instance.init({ lng: "en", fallbackLng: false, resources: {} })
  const t = instance.t.bind(instance)
  return { useTranslation: () => ({ t }) }
})

vi.mock("@tanstack/react-query", async () => {
  const actual = await vi.importActual<typeof import("@tanstack/react-query")>("@tanstack/react-query")
  return {
    ...actual,
    useQueryClient: () => ({
      invalidateQueries: vi.fn()
    })
  }
})

vi.mock("@/hooks/useAntdMessage", () => ({
  useAntdMessage: () => ({
    success: vi.fn(),
    error: vi.fn(),
    info: vi.fn(),
    warning: vi.fn(),
    loading: vi.fn(),
    open: vi.fn(),
    destroy: vi.fn()
  })
}))

vi.mock("@/components/Common/confirm-danger", () => ({
  useConfirmDanger: () => vi.fn().mockResolvedValue(true)
}))

vi.mock("@/hooks/useUndoNotification", () => ({
  useUndoNotification: () => ({
    showUndoNotification: vi.fn()
  })
}))

vi.mock("@/utils/flashcards-shortcut-hint-telemetry", () => ({
  trackFlashcardsShortcutHintTelemetry: trackShortcutHintTelemetryMock
}))

vi.mock("../../hooks", () => ({
  useCreateDeckMutation: () => ({ mutateAsync: vi.fn(), isPending: false }),
  useDeleteDeckMutation: () => ({ mutateAsync: vi.fn(), isPending: false }),
  useFlashcardStateMutation: () => ({ mutateAsync: vi.fn(), isPending: false }),
  useRestoreFlashcardMutation: () => ({ mutateAsync: vi.fn(), isPending: false }),
  useTrashedFlashcardsQuery: () => ({ data: { items: [], total: 0, count: 0 }, isLoading: false, isFetching: false }),

  DOCUMENT_VIEW_SUPPORTED_SORTS: ["due", "created"],
  getFlashcardDocumentQueryKey: vi.fn(() => ["flashcards:document", 1]),
  useDecksQuery: vi.fn(),
  useFlashcardDocumentQuery: vi.fn(),
  useManageQuery: vi.fn(),
  useTagSuggestionsQuery: vi.fn(),
  useUpdateFlashcardMutation: vi.fn(),
  useUpdateDeckMutation: vi.fn(),
  useUpdateFlashcardsBulkMutation: vi.fn(),
  useResetFlashcardSchedulingMutation: vi.fn(),
  useDeleteFlashcardMutation: vi.fn(),
  useCardsKeyboardNav: vi.fn(),
  getManageServerOrderBy: vi.fn(() => "due_at")
}))

vi.mock("../../components", () => ({
  FlashcardMarkdownSnippet: (props: { content: string }) => markdownSnippetMock(props),
  MarkdownWithBoundary: (props: { content: string }) => markdownWithBoundaryMock(props),
  FlashcardActionsMenu: () => <div />,
  FlashcardEditDrawer: () => null,
  FlashcardCreateDrawer: (props: {
    open?: boolean
    initialDeckId?: number | null
    includeWorkspaceItems?: boolean
    workspaceId?: string | null
  }) => createDrawerMock(props)
}))

if (!(globalThis as any).ResizeObserver) {
  ;(globalThis as any).ResizeObserver = class ResizeObserver {
    observe() {}
    unobserve() {}
    disconnect() {}
  }
}

if (typeof window !== "undefined" && typeof window.matchMedia !== "function") {
  Object.defineProperty(window, "matchMedia", {
    writable: true,
    value: vi.fn().mockImplementation((query: string) => ({
      matches: false,
      media: query,
      onchange: null,
      addListener: vi.fn(),
      removeListener: vi.fn(),
      addEventListener: vi.fn(),
      removeEventListener: vi.fn(),
      dispatchEvent: vi.fn()
    }))
  })
}

if (typeof window !== "undefined" && !window.localStorage) {
  const storage = new Map<string, string>()
  Object.defineProperty(window, "localStorage", {
    configurable: true,
    value: {
      getItem: (key: string) => storage.get(key) ?? null,
      setItem: (key: string, value: string) => {
        storage.set(key, value)
      },
      removeItem: (key: string) => {
        storage.delete(key)
      },
      clear: () => {
        storage.clear()
      }
    }
  })
}

const sampleCard: Flashcard = {
  uuid: "card-meta-1",
  deck_id: 1,
  front: "Front prompt",
  back: "Back answer",
  notes: null,
  extra: null,
  is_cloze: false,
  tags: ["biology"],
  ef: 2.7,
  interval_days: 5,
  repetitions: 3,
  lapses: 1,
  queue_state: "review",
  due_at: null,
  last_reviewed_at: null,
  last_modified: null,
  deleted: false,
  client_id: "test",
  version: 4,
  model_type: "basic",
  reverse: false,
  source_ref_type: "media",
  source_ref_id: "42"
}

describe("ManageTab scheduling metadata visibility", () => {
  const updateDeckMutateAsync = vi.fn(async () => undefined)

  beforeEach(async () => {
    vi.clearAllMocks()
    createDrawerMock.mockClear()
    markdownSnippetMock.mockClear()
    markdownWithBoundaryMock.mockClear()
    await clearSetting(FLASHCARDS_SHORTCUT_HINT_DENSITY_SETTING)
    vi.mocked(useDecksQuery).mockReturnValue({
      data: [
        {
          id: 1,
          name: "Biology",
          description: null,
          deleted: false,
          client_id: "test",
          version: 1,
          scheduler_type: "sm2_plus",
          scheduler_settings: DEFAULT_SCHEDULER_SETTINGS_ENVELOPE
        }
      ],
      isLoading: false
    } as any)
    vi.mocked(useManageQuery).mockReturnValue({
      data: {
        items: [sampleCard],
        count: 1,
        total: 1
      },
      isFetching: false
    } as any)
    vi.mocked(useFlashcardDocumentQuery).mockReturnValue({
      items: [sampleCard],
      isFetching: false,
      isLoading: false,
      isTruncated: false,
      hasNextPage: false,
      isFetchingNextPage: false,
      fetchNextPage: vi.fn(),
      supportedSorts: ["due", "created"],
      data: {
        pages: [
          {
            items: [sampleCard],
            isTruncated: false,
            total: 1
          }
        ]
      }
    } as any)
    vi.mocked(useTagSuggestionsQuery).mockReturnValue({
      data: ["biology", "chemistry", "physics"],
      isLoading: false
    } as any)
    vi.mocked(useUpdateFlashcardMutation).mockReturnValue({
      mutateAsync: vi.fn(),
      isPending: false
    } as any)
    vi.mocked(useUpdateDeckMutation).mockReturnValue({
      mutateAsync: updateDeckMutateAsync,
      isPending: false
    } as any)
    vi.mocked(useUpdateFlashcardsBulkMutation).mockReturnValue({
      mutateAsync: vi.fn().mockResolvedValue({ results: [] }),
      isPending: false
    } as any)
    vi.mocked(useResetFlashcardSchedulingMutation).mockReturnValue({
      mutateAsync: vi.fn(),
      isPending: false
    } as any)
    vi.mocked(useDeleteFlashcardMutation).mockReturnValue({
      mutateAsync: vi.fn(),
      isPending: false
    } as any)
    vi.mocked(useCardsKeyboardNav).mockImplementation(() => undefined)
    vi.mocked(getManageServerOrderBy).mockReturnValue("due_at")
  })

  it.each([
    { queue: "learning", days: 0, expanded: false },
    { queue: "learning", days: 0, expanded: true },
    { queue: "relearning", days: 7, expanded: false },
    { queue: "relearning", days: 7, expanded: true }
  ])("Manage $queue expanded=$expanded reports the saved ten-minute gap", ({ queue, days, expanded }) => {
    const scheduledCard = { ...sampleCard, interval_days: days, queue_state: queue,
      last_reviewed_at: "2026-09-17T06:26:35.074Z", due_at: "2026-09-17T06:36:35.074Z" }
    vi.mocked(useManageQuery).mockReturnValue({ data: { items: [scheduledCard], count: 1, total: 1 }, isFetching: false } as ReturnType<typeof useManageQuery>)
    render(<ManageTab onNavigateToImport={() => {}} onReviewCard={() => {}} isActive={false} />)
    if (expanded) fireEvent.click(screen.getByTestId("flashcards-density-toggle"))
    expect(screen.getByText(expanded ? "Next review gap 10 min" : "Next gap 10 min")).toBeVisible()
  })

  it("updates the saved gap in the same mounted Manage view", () => {
    let card = { ...sampleCard, interval_days: 1 }
    vi.mocked(useManageQuery).mockImplementation(() => ({
      data: { items: [card], count: 1, total: 1 }, isFetching: false
    } as ReturnType<typeof useManageQuery>))
    const props = { onNavigateToImport: vi.fn(), onReviewCard: vi.fn(), isActive: false }
    const view = render(<ManageTab {...props} />)
    expect(screen.getByText("Next gap 1d")).toBeInTheDocument()
    card = { ...card, interval_days: 0, queue_state: "learning",
      last_reviewed_at: "2026-09-17T06:26:35.074Z", due_at: "2026-09-17T06:36:35.074Z" }
    view.rerender(<ManageTab {...props} />)
    expect(screen.getByText("Next gap 10 min")).toBeInTheDocument()
  })

  it("keeps compact and expanded card controls without deprecated List warnings", () => {
    const errors = vi.spyOn(console, "error").mockImplementation(() => {})
    render(<ManageTab onNavigateToImport={() => {}} onReviewCard={() => {}} isActive />)
    const selection = screen.getByTestId(`flashcard-item-${sampleCard.uuid}-select`)
    fireEvent.click(selection)
    expect(selection).toBeChecked()
    fireEvent.click(screen.getByTestId("flashcards-density-toggle"))
    expect(screen.getByTestId(`flashcard-item-${sampleCard.uuid}-select`)).toBeChecked()
    expect(screen.getByText("Memory strength 2.70")).toBeInTheDocument()
    expect(errors.mock.calls.flat().map(String).join("\n")).not.toMatch(/\[antd: List\]/)
  })

  it("preserves the pending-delete countdown and Undo without deprecated List warnings", async () => {
    const errors = vi.spyOn(console, "error").mockImplementation(() => {})
    render(<ManageTab onNavigateToImport={() => {}} onReviewCard={() => {}} isActive />)
    fireEvent.click(screen.getByTestId(`flashcard-item-${sampleCard.uuid}-select`))
    fireEvent.click(screen.getByRole("button", { name: "Delete" }))
    await waitFor(() => expect(screen.queryByTestId(`flashcard-item-${sampleCard.uuid}`)).not.toBeInTheDocument())
    fireEvent.click(screen.getByRole("radio", { name: /Trash/ }))
    const deleted = await screen.findByTestId(`flashcard-trash-${sampleCard.uuid}`)
    expect(within(deleted).getByRole("timer")).toHaveAccessibleName(/Moves to server Trash in \d+ seconds/)
    fireEvent.click(within(deleted).getByRole("button", { name: "Undo" }))
    expect(screen.queryByTestId(`flashcard-trash-${sampleCard.uuid}`)).not.toBeInTheDocument()
    fireEvent.click(screen.getByRole("radio", { name: "Cards" }))
    expect(screen.getByTestId(`flashcard-item-${sampleCard.uuid}`)).toBeInTheDocument()
    expect(errors.mock.calls.flat().map(String).join("\n")).not.toMatch(/\[antd: List\]/)
  })

  it("shows scheduling metadata in compact list rows", () => {
    render(
      <ManageTab
        onNavigateToImport={() => {}}
        onReviewCard={() => {}}
        isActive
      />
    )

    expect(screen.getByText("Memory 2.70")).toBeInTheDocument()
    expect(screen.getByText("Next gap 5d")).toBeInTheDocument()
    expect(screen.getByText("Recall runs 3")).toBeInTheDocument()
    expect(screen.getByText("Relearns 1")).toBeInTheDocument()
    expect(screen.getByText("Media #42")).toBeInTheDocument()
    expect(screen.getByTestId("flashcards-manage-shortcut-chips")).toBeInTheDocument()
    expect(screen.getByText("Sort: Due date")).toBeInTheDocument()
  }, 15000)

  it("prioritizes first-run actions and hides expert card filters when no cards exist", () => {
    vi.mocked(useManageQuery).mockReturnValue({
      data: {
        items: [],
        count: 0,
        total: 0
      },
      isFetching: false
    } as any)

    render(
      <ManageTab
        onNavigateToImport={() => {}}
        onReviewCard={() => {}}
        isActive
      />
    )

    expect(screen.getByText("No flashcards yet")).toBeInTheDocument()
    expect(screen.queryByTestId("flashcards-manage-shortcut-chips")).not.toBeInTheDocument()
    expect(screen.getByTestId("flashcards-manage-search")).toBeInTheDocument()
    expect(screen.getByTestId("flashcards-manage-deck-select")).toBeInTheDocument()
    expect(screen.queryByTestId("flashcards-manage-selection-summary")).not.toBeInTheDocument()
    expect(screen.getByTestId("flashcards-manage-empty-create-cta")).toBeInTheDocument()
    expect(screen.getByTestId("flashcards-manage-empty-import-cta")).toBeInTheDocument()
    expect(screen.getByTestId("flashcards-manage-empty-generate-cta")).toBeInTheDocument()
  })

  it("uses the markdown renderer for compact flashcard snippets", () => {
    const markdownFront = "**Important** concept"
    vi.mocked(useManageQuery).mockReturnValue({
      data: {
        items: [
          {
            ...sampleCard,
            front: markdownFront
          }
        ],
        count: 1,
        total: 1
      },
      isFetching: false
    } as any)

    render(
      <ManageTab
        onNavigateToImport={() => {}}
        onReviewCard={() => {}}
        isActive
      />
    )

    expect(
      markdownSnippetMock.mock.calls.some(
        ([props]) => (props as { content?: string }).content === markdownFront
      )
    ).toBe(true)
  })

  it("shows scheduling metadata in expanded list rows", () => {
    render(
      <ManageTab
        onNavigateToImport={() => {}}
        onReviewCard={() => {}}
        isActive={false}
      />
    )

    fireEvent.click(screen.getByTestId("flashcards-density-toggle"))

    expect(screen.getByText("Memory strength 2.70")).toBeInTheDocument()
    expect(screen.getByText("Next review gap 5d")).toBeInTheDocument()
    expect(screen.getByText("Recall runs 3")).toBeInTheDocument()
    expect(screen.getByText("Relearns 1")).toBeInTheDocument()
    expect(screen.getByText("Media #42")).toBeInTheDocument()
  }, 15000)

  it("uses lightweight snippets in expanded rows and the full renderer for the answer preview", () => {
    const markdownFront = "## Heading"
    const markdownBack = "*Answer* details"
    vi.mocked(useManageQuery).mockReturnValue({
      data: {
        items: [
          {
            ...sampleCard,
            front: markdownFront,
            back: markdownBack
          }
        ],
        count: 1,
        total: 1
      },
      isFetching: false
    } as any)

    render(
      <ManageTab
        onNavigateToImport={() => {}}
        onReviewCard={() => {}}
        isActive={false}
      />
    )

    fireEvent.click(screen.getByTestId("flashcards-density-toggle"))
    fireEvent.click(screen.getByTestId(`flashcard-item-${sampleCard.uuid}`))

    expect(
      markdownSnippetMock.mock.calls.some(
        ([props]) => (props as { content?: string }).content === markdownFront
      )
    ).toBe(true)
    expect(
      markdownSnippetMock.mock.calls.some(
        ([props]) => (props as { content?: string }).content === markdownBack
      )
    ).toBe(true)
    expect(
      markdownWithBoundaryMock.mock.calls.some(
        ([props]) => (props as { content?: string }).content === markdownBack
      )
    ).toBe(true)
  })

  it("does not render source badges for manual cards", () => {
    vi.mocked(useManageQuery).mockReturnValue({
      data: {
        items: [
          {
            ...sampleCard,
            uuid: "card-manual-1",
            source_ref_type: "manual",
            source_ref_id: null
          }
        ],
        count: 1,
        total: 1
      },
      isFetching: false
    } as any)

    render(
      <ManageTab
        onNavigateToImport={() => {}}
        onReviewCard={() => {}}
        isActive={false}
      />
    )

    expect(screen.queryByText(/Media #/)).not.toBeInTheDocument()
    expect(screen.queryByText(/Note #/)).not.toBeInTheDocument()
    expect(screen.queryByText(/Message #/)).not.toBeInTheDocument()
    expect(screen.queryByText(/source unavailable/i)).not.toBeInTheDocument()
  }, 15000)

  it("cycles shortcut hint density and persists the choice", async () => {
    render(
      <ManageTab
        onNavigateToImport={() => {}}
        onReviewCard={() => {}}
        isActive={false}
      />
    )

    const toggle = screen.getByTestId("flashcards-manage-shortcut-hints-toggle")
    expect(toggle).toHaveTextContent("Compact hints")
    expect(screen.getByText("J/K Navigate")).toBeInTheDocument()

    fireEvent.click(toggle)
    await waitFor(() => {
      expect(screen.getByText("J/K · Enter · Space · Delete")).toBeInTheDocument()
    })
    expect(screen.getByTestId("flashcards-manage-shortcut-hints-toggle")).toHaveTextContent(
      "Hide hints"
    )

    fireEvent.click(screen.getByTestId("flashcards-manage-shortcut-hints-toggle"))
    await waitFor(() => {
      expect(screen.getByTestId("flashcards-manage-shortcut-hints-toggle")).toHaveTextContent(
        "Show hints"
      )
    })
    expect(trackShortcutHintTelemetryMock).toHaveBeenCalledWith({
      type: "flashcards_shortcut_hints_dismissed",
      surface: "cards",
      from_density: "compact"
    })
    expect(screen.queryByText("J/K · Enter · Space · Delete")).not.toBeInTheDocument()
    expect(screen.queryByText("J/K Navigate")).not.toBeInTheDocument()
    await waitFor(() => {
      expect(window.localStorage.getItem("tldw:flashcards:shortcutHintDensity")).toBe(
        "hidden"
      )
    })
  }, 15000)

  it("supports multi-tag filter chips with suggestions", async () => {
    render(
      <ManageTab
        onNavigateToImport={() => {}}
        onReviewCard={() => {}}
        isActive={false}
      />
    )

    fireEvent.click(screen.getByRole("button", { name: "More" }))
    const input = screen.getByTestId("flashcards-manage-tag-input")
    fireEvent.change(input, { target: { value: "chemistry" } })
    fireEvent.keyDown(input, { key: "Enter", code: "Enter" })

    await waitFor(() => {
      expect(screen.getByTestId("flashcards-manage-active-tag-filters")).toHaveTextContent(
        "chemistry"
      )
    })

    fireEvent.click(screen.getByRole("button", { name: "biology" }))

    await waitFor(() => {
      const lastManageCall = vi.mocked(useManageQuery).mock.calls.at(-1)
      expect(lastManageCall?.[0]).toMatchObject({
        tags: ["chemistry", "biology"]
      })
    })
  }, 15000)

  it("hides workspace decks by default and reveals them when the toggle is enabled", async () => {
    vi.mocked(useDecksQuery).mockImplementation((params: any) => ({
      data: params?.include_workspace_items
        ? [
            {
              id: 1,
              name: "Biology",
              description: null,
              deleted: false,
              client_id: "test",
              version: 1,
              scheduler_type: "sm2_plus",
              scheduler_settings: DEFAULT_SCHEDULER_SETTINGS_ENVELOPE
            },
            {
              id: 9,
              name: "Biology",
              description: "Scoped deck",
              workspace_id: "workspace-77",
              deleted: false,
              client_id: "test",
              version: 1,
              scheduler_type: "sm2_plus",
              scheduler_settings: DEFAULT_SCHEDULER_SETTINGS_ENVELOPE
            }
          ]
        : [
            {
              id: 1,
              name: "Biology",
              description: null,
              deleted: false,
              client_id: "test",
              version: 1,
              scheduler_type: "sm2_plus",
              scheduler_settings: DEFAULT_SCHEDULER_SETTINGS_ENVELOPE
            }
          ],
      isLoading: false
    } as any))
    vi.mocked(useManageQuery).mockReturnValue({
      data: {
        items: [
          {
            ...sampleCard,
            deck_id: 9
          }
        ],
        count: 1
      },
      isFetching: false
    } as any)

    render(
      <ManageTab
        onNavigateToImport={() => {}}
        onReviewCard={() => {}}
        isActive
      />
    )

    expect(screen.getByText("Biology · workspace-77")).toBeInTheDocument()
    expect(vi.mocked(useDecksQuery)).toHaveBeenLastCalledWith(
      expect.objectContaining({
        include_workspace_items: true
      })
    )

    const deckSelect = within(
      screen.getByTestId("flashcards-manage-deck-select")
    ).getByRole("combobox")
    fireEvent.mouseDown(deckSelect)
    expect(screen.getAllByText("Biology · workspace-77").length).toBeGreaterThan(1)

    fireEvent.click(screen.getByRole("checkbox", { name: /Show workspace decks/i }))

    await waitFor(() => {
      expect(screen.getByText("Deck 9")).toBeInTheDocument()
    })
  })

  it("filters decks and card queries to a selected workspace", async () => {
    render(
      <ManageTab
        onNavigateToImport={() => {}}
        onReviewCard={() => {}}
        isActive
      />
    )

    expect(screen.getByTestId("flashcards-manage-workspace-filter")).toBeInTheDocument()
    expect(
      buildFlashcardsWorkspaceVisibilityOptions(true, "workspace-77")
    ).toEqual(
      expect.objectContaining({
        workspaceId: "workspace-77",
        includeWorkspaceItems: false
      })
    )
  })

  it("resets workspace filters for a non-workspace create handoff", async () => {
    vi.mocked(useDecksQuery).mockImplementation((params: any) => ({
      data:
        params?.include_workspace_items || params?.workspace_id === "workspace-77"
          ? [
              {
                id: 1,
                name: "Biology",
                description: null,
                deleted: false,
                client_id: "test",
                version: 1,
                scheduler_type: "sm2_plus",
                scheduler_settings: DEFAULT_SCHEDULER_SETTINGS_ENVELOPE
              },
              {
                id: 9,
                name: "Workspace Biology",
                description: null,
                workspace_id: "workspace-77",
                deleted: false,
                client_id: "test",
                version: 1,
                scheduler_type: "sm2_plus",
                scheduler_settings: DEFAULT_SCHEDULER_SETTINGS_ENVELOPE
              }
            ]
          : [
              {
                id: 1,
                name: "Biology",
                description: null,
                deleted: false,
                client_id: "test",
                version: 1,
                scheduler_type: "sm2_plus",
                scheduler_settings: DEFAULT_SCHEDULER_SETTINGS_ENVELOPE
              }
            ],
      isLoading: false
    } as any))

    const baseProps = {
      onNavigateToImport: () => {},
      onReviewCard: () => {},
      isActive: true
    }
    const onCreateHandoffConsumed = vi.fn()
    const { rerender } = render(<ManageTab {...baseProps} />)

    const workspaceSelect = within(
      screen.getByTestId("flashcards-manage-workspace-filter")
    ).getByRole("combobox")
    fireEvent.mouseDown(workspaceSelect)
    fireEvent.click(
      await screen.findByText("workspace-77", {
        selector: ".ant-select-item-option-content"
      })
    )

    rerender(
      <ManageTab
        {...baseProps}
        openCreateSignal={1}
        createInitialDeckId={12}
        createInitialShowWorkspaceDecks={false}
        onCreateHandoffConsumed={onCreateHandoffConsumed}
      />
    )

    await waitFor(() => {
      expect(screen.getByTestId("mock-create-drawer")).toBeInTheDocument()
    })
    expect(screen.getByTestId("mock-create-drawer-initial-deck-id")).toHaveTextContent("12")
    expect(screen.getByTestId("mock-create-drawer-include-workspace")).toHaveTextContent("false")
    expect(screen.getByTestId("mock-create-drawer-workspace-id")).toBeEmptyDOMElement()
    expect(onCreateHandoffConsumed).toHaveBeenCalledTimes(1)
  })

  it("preselects the active Manage deck when opening the create drawer", async () => {
    render(
      <ManageTab
        onNavigateToImport={() => {}}
        onReviewCard={() => {}}
        isActive
        initialDeckId={1}
      />
    )

    fireEvent.click(screen.getByTestId("flashcards-fab-create"))

    await waitFor(() => {
      expect(screen.getByTestId("mock-create-drawer")).toBeInTheDocument()
    })
    expect(screen.getByTestId("mock-create-drawer-initial-deck-id")).toHaveTextContent("1")
  })

  it("moves deck scope by patching workspace_id in the update payload", async () => {
    render(
      <ManageTab
        onNavigateToImport={() => {}}
        onReviewCard={() => {}}
        isActive
      />
    )

    const deckSelect = within(
      screen.getByTestId("flashcards-manage-deck-select")
    ).getByRole("combobox")
    fireEvent.mouseDown(deckSelect)
    fireEvent.keyDown(deckSelect, { key: "ArrowDown", code: "ArrowDown" })
    fireEvent.keyDown(deckSelect, { key: "Enter", code: "Enter" })

    await waitFor(() => {
      expect(screen.getByTestId("flashcards-manage-move-scope")).not.toBeDisabled()
    })
    fireEvent.click(screen.getByTestId("flashcards-manage-move-scope"))

    fireEvent.change(screen.getByPlaceholderText("Leave blank for personal scope"), {
      target: { value: "workspace-77" }
    })
    fireEvent.click(screen.getByRole("button", { name: /Save/i }))

    await waitFor(() => {
      expect(updateDeckMutateAsync).toHaveBeenCalledWith({
        deckId: 1,
        update: {
          workspace_id: "workspace-77",
          parent_deck_id: null,
          expected_version: 1
        }
      })
    })
  })

  const openSelectedDeckEditor = async (scope?: ServicePromptSnapshot | null) => {
    // Match existing real-AntD fixtures: jsdom never finishes CSS transitions.
    const view = render(<ManageTab onNavigateToImport={() => {}} onReviewCard={() => {}} isActive scope={scope} />, {
      wrapper: ({ children }) => <ConfigProvider theme={{ token: { motion: false } }}>{children}</ConfigProvider>
    })
    const select = within(screen.getByTestId("flashcards-manage-deck-select")).getByRole("combobox")
    fireEvent.mouseDown(select)
    fireEvent.keyDown(select, { key: "ArrowDown", code: "ArrowDown" })
    fireEvent.keyDown(select, { key: "Enter", code: "Enter" })
    const edit = screen.getByTestId("flashcards-manage-move-scope")
    await waitFor(() => expect(edit).not.toBeDisabled())
    fireEvent.click(edit)
    return { name: screen.getByRole("textbox", { name: "Deck name" }), rerender: view.rerender, unmount: view.unmount }
  }

  it("renames the selected deck with its version and preserves scope", async () => {
    const { name } = await openSelectedDeckEditor()
    expect(name).toHaveValue("Biology")
    fireEvent.change(name, { target: { value: "  Biology reviewed  " } })
    fireEvent.click(screen.getByRole("button", { name: /^Save$/i }))
    await waitFor(() => expect(updateDeckMutateAsync).toHaveBeenCalledTimes(1))
    expect(updateDeckMutateAsync).toHaveBeenCalledWith({
      deckId: 1,
      update: { name: "Biology reviewed", workspace_id: null, parent_deck_id: null, expected_version: 1 }
    })
  }, 15000)

  it("rejects a whitespace-only deck name before any update", async () => {
    const { name } = await openSelectedDeckEditor()
    fireEvent.change(name, { target: { value: "   " } })
    fireEvent.click(screen.getByRole("button", { name: /^Save$/i }))
    await waitFor(() => expect(screen.getByText("Enter a deck name.")).toBeVisible())
    expect(updateDeckMutateAsync).not.toHaveBeenCalled()
  }, 15000)

  it("keeps the deck rename draft when the version-checked update fails", async () => {
    updateDeckMutateAsync.mockRejectedValueOnce(new Error("version conflict"))
    const { name } = await openSelectedDeckEditor()
    fireEvent.change(name, { target: { value: "Biology retry draft" } })
    fireEvent.click(screen.getByRole("button", { name: /^Save$/i }))
    await waitFor(() => expect(updateDeckMutateAsync).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(screen.getByRole("dialog")).toBeVisible())
    expect(name).toHaveValue("Biology retry draft")
  }, 15000)

  it("retains the opening version when the deck query refreshes during editing", async () => {
    const { name, rerender } = await openSelectedDeckEditor()
    const current = vi.mocked(useDecksQuery).mock.results.at(-1)!
    if (current.type !== "return") throw new Error("Deck query did not return")
    vi.mocked(useDecksQuery).mockReturnValue({
      ...current.value,
      data: current.value.data?.map(deck => ({ ...deck, name: "Concurrent rename", version: 2 }))
    })
    rerender(<ManageTab onNavigateToImport={() => {}} onReviewCard={() => {}} isActive />)
    expect(name).toHaveValue("Biology")
    fireEvent.click(screen.getByRole("button", { name: /^Save$/i }))
    await waitFor(() => expect(updateDeckMutateAsync).toHaveBeenCalledTimes(1))
    expect(updateDeckMutateAsync).toHaveBeenCalledWith({
      deckId: 1,
      update: { workspace_id: null, parent_deck_id: null, expected_version: 1 }
    })
  }, 15000)

  it("refuses to send the open deck draft to a changed owner", async () => {
    const warning = vi.spyOn(console, "warn").mockImplementation(() => undefined)
    const { name, rerender } = await openSelectedDeckEditor()
    fireEvent.change(name, { target: { value: "Private pending name" } })
    const current = vi.mocked(useDecksQuery).mock.results.at(-1)!
    if (current.type !== "return") throw new Error("Deck query did not return")
    vi.mocked(useDecksQuery).mockReturnValue({
      ...current.value,
      data: current.value.data?.map(deck => ({ ...deck, client_id: "another-owner" }))
    })
    rerender(<ManageTab onNavigateToImport={() => {}} onReviewCard={() => {}} isActive />)
    fireEvent.click(screen.getByRole("button", { name: /^Save$/i }))
    await waitFor(() => expect(warning).toHaveBeenCalledWith("[flashcards:error]",
      expect.objectContaining({ raw: "Deck selection changed. Reopen the editor." })))
    expect(updateDeckMutateAsync).not.toHaveBeenCalled()
    expect(name).toHaveValue("Private pending name")
  }, 15000)

  it("sends a bound editor save through its opening account and cancellation signal", async () => {
    const controller = new AbortController()
    const scope: ServicePromptSnapshot = {
      scopeKey: "rename-owner-a",
      requestScope: { config: { serverUrl: "https://source.test", authMode: "multi-user" }, userId: 1 },
      capability: "supported", definitions: {}, scopeSignal: controller.signal,
      scopeInvalidatedSignal: controller.signal, release: vi.fn()
    }
    const { name } = await openSelectedDeckEditor(scope)
    fireEvent.change(name, { target: { value: "Bound rename" } })
    fireEvent.click(screen.getByRole("button", { name: /^Save$/i }))
    await waitFor(() => expect(updateDeckMutateAsync).toHaveBeenCalledWith({
      deckId: 1,
      requestOptions: { signal: controller.signal, requestScope: scope.requestScope },
      update: { name: "Bound rename", workspace_id: null, parent_deck_id: null, expected_version: 1 }
    }))
    expect(useDecksQuery).toHaveBeenLastCalledWith(expect.objectContaining({ scope }))
  }, 15000)

  it("does not open a deck editor while account scope is unresolved", async () => {
    render(<ManageTab onNavigateToImport={() => {}} onReviewCard={() => {}} isActive scope={null} />)
    const select = within(screen.getByTestId("flashcards-manage-deck-select")).getByRole("combobox")
    fireEvent.mouseDown(select)
    fireEvent.keyDown(select, { key: "ArrowDown", code: "ArrowDown" })
    fireEvent.keyDown(select, { key: "Enter", code: "Enter" })
    fireEvent.click(screen.getByTestId("flashcards-manage-move-scope"))
    expect(screen.queryByRole("textbox", { name: "Deck name" })).not.toBeInTheDocument()
    expect(useDecksQuery).toHaveBeenLastCalledWith(expect.objectContaining({ scope: null }))
    expect(updateDeckMutateAsync).not.toHaveBeenCalled()
  })

  it("blocks a retired editor scope after asynchronous form validation", async () => {
    const controller = new AbortController()
    const scope: ServicePromptSnapshot = {
      scopeKey: "rename-owner-a",
      requestScope: { config: { serverUrl: "https://source.test", authMode: "multi-user" }, userId: 1 },
      capability: "supported", definitions: {}, scopeSignal: controller.signal,
      scopeInvalidatedSignal: controller.signal, release: vi.fn()
    }
    const warning = vi.spyOn(console, "warn").mockImplementation(() => undefined)
    const { name } = await openSelectedDeckEditor(scope)
    fireEvent.change(name, { target: { value: "Private rename draft" } })
    fireEvent.click(screen.getByRole("button", { name: /^Save$/i }))
    controller.abort()
    await waitFor(() => expect(warning).toHaveBeenCalledWith("[flashcards:error]",
      expect.objectContaining({ raw: "Deck selection changed. Reopen the editor." })))
    expect(updateDeckMutateAsync).not.toHaveBeenCalled()
    expect(name).toHaveValue("Private rename draft")
  }, 15000)

  it("does not let an old save completion close a reopened deck editor", async () => {
    let finish!: () => void
    updateDeckMutateAsync.mockReturnValueOnce(new Promise<void>(resolve => { finish = resolve }))
    const { name } = await openSelectedDeckEditor()
    fireEvent.change(name, { target: { value: "First saved name" } })
    fireEvent.click(screen.getByRole("button", { name: /^Save$/i }))
    await waitFor(() => expect(updateDeckMutateAsync).toHaveBeenCalledTimes(1))
    fireEvent.click(screen.getByRole("button", { name: /^Cancel$/i }))
    fireEvent.click(screen.getByTestId("flashcards-manage-move-scope"))
    const nextName = screen.getByRole("textbox", { name: "Deck name" })
    fireEvent.change(nextName, { target: { value: "Second pending name" } })
    await act(async () => { finish() })
    await waitFor(() => {
      expect(screen.getByRole("textbox", { name: "Deck name" })).toBeVisible()
      expect(nextName).toHaveValue("Second pending name")
    })
  }, 15000)

  it("does not dispatch an editor save after unmount during validation", async () => {
    const warning = vi.spyOn(console, "warn").mockImplementation(() => undefined)
    const { name, unmount } = await openSelectedDeckEditor()
    fireEvent.change(name, { target: { value: "Leaving page draft" } })
    fireEvent.click(screen.getByRole("button", { name: /^Save$/i }))
    unmount()
    await waitFor(() => expect(warning).toHaveBeenCalledWith("[flashcards:error]",
      expect.objectContaining({ raw: "Deck selection changed. Reopen the editor." })))
    expect(updateDeckMutateAsync).not.toHaveBeenCalled()
  }, 15000)
})
