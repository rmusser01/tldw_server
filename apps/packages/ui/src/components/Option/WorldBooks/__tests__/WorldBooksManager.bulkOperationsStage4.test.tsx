import React from "react"
import { ConfigProvider } from "antd"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { WorldBooksManager } from "../Manager"

const {
  useQueryMock,
  useMutationMock,
  useQueryClientMock,
  notificationMock,
  undoNotificationMock,
  confirmDangerMock,
  tldwClientMock
} = vi.hoisted(() => ({
  useQueryMock: vi.fn(),
  useMutationMock: vi.fn(),
  useQueryClientMock: vi.fn(),
  notificationMock: {
    success: vi.fn(),
    info: vi.fn(),
    warning: vi.fn(),
    error: vi.fn(),
    open: vi.fn(),
    destroy: vi.fn()
  },
  undoNotificationMock: {
    showUndoNotification: vi.fn()
  },
  confirmDangerMock: vi.fn(async () => true),
  tldwClientMock: {
    initialize: vi.fn(async () => undefined),
    createWorldBook: vi.fn(async () => ({ id: 1 })),
    updateWorldBook: vi.fn(async () => ({})),
    deleteWorldBook: vi.fn(async () => ({})),
    listCharacters: vi.fn(async () => []),
    listCharacterWorldBooks: vi.fn(async () => []),
    listWorldBookEntries: vi.fn(async () => ({ entries: [] })),
    addWorldBookEntry: vi.fn(async () => ({})),
    updateWorldBookEntry: vi.fn(async () => ({})),
    deleteWorldBookEntry: vi.fn(async () => ({})),
    bulkWorldBookEntries: vi.fn(async () => ({ success: true, affected_count: 0, failed_ids: [] })),
    exportWorldBook: vi.fn(async () => ({})),
    worldBookStatistics: vi.fn(async () => ({})),
    importWorldBook: vi.fn(async () => ({ world_book_id: 99, name: "ST Lore", entries_imported: 1, merged: false })),
    attachWorldBookToCharacter: vi.fn(async () => ({})),
    detachWorldBookFromCharacter: vi.fn(async () => ({}))
  }
}))

vi.mock("@tanstack/react-query", () => ({
  useQuery: useQueryMock,
  useMutation: useMutationMock,
  useQueryClient: useQueryClientMock
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (
      key: string,
      fallbackOrOptions?: string | { defaultValue?: string }
    ) => {
      if (typeof fallbackOrOptions === "string") return fallbackOrOptions
      if (fallbackOrOptions && typeof fallbackOrOptions === "object") {
        return fallbackOrOptions.defaultValue || key
      }
      return key
    }
  })
}))

vi.mock("@/hooks/useServerOnline", () => ({
  useServerOnline: () => true
}))

vi.mock("@/hooks/useAntdNotification", () => ({
  useAntdNotification: () => notificationMock
}))

vi.mock("@/hooks/useUndoNotification", () => ({
  useUndoNotification: () => undoNotificationMock
}))

vi.mock("@/components/Common/confirm-danger", () => ({
  useConfirmDanger: () => confirmDangerMock
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: tldwClientMock
}))

const makeUseQueryResult = (value: Record<string, any>) => ({
  data: null,
  status: "success",
  isLoading: false,
  isFetching: false,
  isPending: false,
  error: null,
  refetch: vi.fn(),
  ...value
})

const makeUseMutationResult = (opts: any) => ({
  mutate: async (variables: any) => {
    try {
      const result = await opts?.mutationFn?.(variables)
      opts?.onSuccess?.(result, variables, undefined)
      return result
    } catch (error) {
      opts?.onError?.(error, variables, undefined)
      throw error
    }
  },
  mutateAsync: async (variables: any) => {
    try {
      const result = await opts?.mutationFn?.(variables)
      opts?.onSuccess?.(result, variables, undefined)
      return result
    } catch (error) {
      opts?.onError?.(error, variables, undefined)
      throw error
    }
  },
  isPending: false
})

describe("WorldBooksManager bulk operations stage-4 format interop import", () => {
  beforeEach(() => {
    vi.clearAllMocks()

    useQueryClientMock.mockReturnValue({
      invalidateQueries: vi.fn()
    })
    useMutationMock.mockImplementation((opts: any) => makeUseMutationResult(opts))
    useQueryMock.mockImplementation((opts: any) => {
      const queryKey = Array.isArray(opts?.queryKey) ? opts.queryKey : []
      const key = queryKey[0]

      if (key === "tldw:listWorldBooks") {
        return makeUseQueryResult({
          data: [
            {
              id: 1,
              name: "Arcana",
              description: "Main lore",
              enabled: true,
              entry_count: 2
            }
          ],
          status: "success"
        })
      }
      if (key === "tldw:listCharactersForWB") {
        return makeUseQueryResult({ data: [] })
      }
      if (key === "tldw:worldBookAttachments") {
        return makeUseQueryResult({ data: {}, isLoading: false })
      }
      return makeUseQueryResult({})
    })
  })

  afterEach(() => {
    vi.clearAllMocks()
  })

  it("detects and converts SillyTavern imports with warning preview", async () => {
    const user = userEvent.setup()
    render(<ConfigProvider theme={{ token: { motion: false } }}><WorldBooksManager /></ConfigProvider>)

    // Open Tools dropdown then click Import JSON
    await user.click(screen.getByRole("button", { name: "Tools" }))
    await user.click(await screen.findByText("Import JSON"))
    const titles = await screen.findAllByText("Import World Book (JSON)")
    const modalTitle = titles[titles.length - 1]
    const modal = modalTitle.closest(".ant-modal") as HTMLElement | null
    expect(modal).not.toBeNull()
    const scoped = within(modal as HTMLElement)
    const input = modal?.querySelector('input[type="file"]')
    expect(input).not.toBeNull()
    const sillyPayload = JSON.stringify({
      data: {
        character_book: {
          name: "ST Lore",
          entries: [
            {
              comment: "Night crossing",
              key: ["alpha"],
              keysecondary: ["beta"],
              content: "Imported Silly content",
              selective: true,
              order: 61
            },
            ...Array.from({ length: 7 }, (_, index) => ({
              name: "Missing lore " + index, keys: [], content: "Empty"
            }))
          ]
        }
      }
    })
    const file = new File([sillyPayload], "silly.json", { type: "application/json" })
    ;(file as any).text = async () => sillyPayload
    await user.upload(input as HTMLInputElement, file)

    await waitFor(() => {
      expect(scoped.getByText(/Detected format:/)).toBeInTheDocument()
    })
    expect(scoped.getByText("SillyTavern")).toBeInTheDocument()
    expect(scoped.getByText("Conversion warnings:")).toBeInTheDocument()
    await waitFor(() => {
      expect(scoped.getByText(/Night crossing.*secondary/i)).toBeVisible()
      expect(scoped.getByText(/Skipped.*Missing lore 6/i)).toBeVisible()
    })
    expect(scoped.getByRole("button", { name: "Import" })).toBeDisabled()
    await user.click(scoped.getByRole("checkbox", { name: /reviewed/i }))
    await user.click(scoped.getByRole("button", { name: "Import" }))

    await waitFor(() => {
      expect(tldwClientMock.importWorldBook).toHaveBeenCalledWith(
        expect.objectContaining({
          world_book: expect.objectContaining({ name: "ST Lore" }),
          entries: [
            expect.objectContaining({
              keywords: ["alpha"],
              enabled: false,
              content: "Imported Silly content",
              priority: 61
            })
          ],
          merge_on_conflict: false
        })
      )
    })
  }, 15000)
})
