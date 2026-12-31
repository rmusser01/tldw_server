// @vitest-environment jsdom

import React from "react"
import { act, cleanup, fireEvent, screen, waitFor } from "@testing-library/react"
import { render } from "../../shared/__tests__/render-with-watchlists-query"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { useWatchlistsQuery } from "@/hooks/useWatchlistsQuery"
import { tldwRequest, type TldwRequestPayload } from "@/services/tldw/request-core"
import type { RunDetailResponse } from "@/types/watchlists"
import { RunDetailDrawer } from "../RunDetailDrawer"

const mocks = vi.hoisted(() => ({
  getConfigMock: vi.fn(),
  getRunDetailsMock: vi.fn(),
  fetchScrapedItemsMock: vi.fn(),
  fetchWatchlistSourcesMock: vi.fn(),
  fetchWatchlistOutputsMock: vi.fn(),
  getWatchlistRunAudioMock: vi.fn(),
  getWatchlistRunBriefingMock: vi.fn(),
  getWatchlistRunDiagnosticsMock: vi.fn(),
  retryWatchlistBriefingStageMock: vi.fn(),
  retryWatchlistRunAudioMock: vi.fn(),
  retryWatchlistRunDeliveryMock: vi.fn(),
  updateWatchlistSourceMock: vi.fn(),
  fetchWatchlistArtifactBlobMock: vi.fn(),
  createWatchlistArtifactObjectUrlMock: vi.fn(),
  revokeWatchlistArtifactObjectUrlMock: vi.fn(),
  updateScrapedItemMock: vi.fn(),
  exportRunTalliesCsvMock: vi.fn(),
  triggerWatchlistRunMock: vi.fn(),
  cancelWatchlistRunMock: vi.fn(),
  setActiveTabMock: vi.fn(),
  setOutputsJobFilterMock: vi.fn(),
  setOutputsRunFilterMock: vi.fn(),
  openJobFormMock: vi.fn(),
  messageErrorMock: vi.fn(),
  messageSuccessMock: vi.fn(),
  messageWarningMock: vi.fn(),
  translateMock: vi.fn(
    (key: string, defaultValue?: unknown, options?: Record<string, unknown>) => {
      if (typeof defaultValue !== "string") return key
      if (!options) return defaultValue
      return defaultValue.replace(/\{\{\s*([.\w-]+)\s*\}\}/g, (_match, token) => {
        const value = options[token]
        return value == null ? "" : String(value)
      })
    }
  )
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: mocks.translateMock
  })
}))

vi.mock("antd", () => {
  const Drawer = ({ open, children, title, extra, onClose, afterOpenChange }: any) => {
    const closeRef = React.useRef<HTMLButtonElement | null>(null)
    React.useEffect(() => {
      afterOpenChange?.(open)
      if (open) {
        closeRef.current?.focus()
      }
    }, [afterOpenChange, open])

    if (!open) return null
    return (
      <div>
        <div>{title}</div>
        {extra}
        <button type="button" ref={closeRef} onClick={() => onClose?.()}>
          Close drawer
        </button>
        {children}
      </div>
    )
  }

  const Tabs = ({ items = [] }: any) => (
    <div>
      {items.map((item: any) => (
        <section key={item.key}>
          <h2>{item.label}</h2>
          {item.children}
        </section>
      ))}
    </div>
  )

  const Table = ({ dataSource = [], columns = [], pagination }: any) => (
    <table>
      <tbody>
        {dataSource.map((record: any, rowIndex: number) => (
          <tr key={record.id ?? rowIndex}>
            {columns.map((column: any, columnIndex: number) => {
              const key = String(column.key ?? column.dataIndex ?? columnIndex)
              const value = column.dataIndex ? record[column.dataIndex] : undefined
              const content = column.render
                ? column.render(value, record, rowIndex)
                : value
              return <td key={key}>{content}</td>
            })}
          </tr>
        ))}
      </tbody>
      {pagination && pagination.total > pagination.pageSize && (
        <tfoot>
          <tr><td>
            <button type="button" onClick={() => pagination.onChange(2, pagination.pageSize)}>
              Next scraped items page
            </button>
          </td></tr>
        </tfoot>
      )}
    </table>
  )

  const DescriptionsComponent = ({ children }: any) => <div>{children}</div>
  ;(DescriptionsComponent as any).Item = ({ children }: any) => <div>{children}</div>

  const Button = ({ children, onClick, disabled, loading: _loading, danger: _danger, icon: _icon, ...rest }: any) => (
    <button type="button" disabled={Boolean(disabled)} onClick={() => onClick?.()} {...rest}>
      {children}
    </button>
  )
  const Tag = ({ children }: any) => <span>{children}</span>
  const Tooltip = ({ children, title }: any) => (
    <span>
      {children}
      {title ? <span>{title}</span> : null}
    </span>
  )
  const Switch = ({ checked, onChange, checkedChildren, unCheckedChildren }: any) => (
    <button type="button" onClick={() => onChange?.(!checked)}>
      {checked ? checkedChildren || "on" : unCheckedChildren || "off"}
    </button>
  )

  return {
    Alert: ({ title, message, description, action, children }: any) => (
      <div>
        {title ? <div>{title}</div> : null}
        {message ? <div>{message}</div> : null}
        {description ? <div>{description}</div> : null}
        {action}
        {children}
      </div>
    ),
    Button,
    Descriptions: DescriptionsComponent,
    Drawer,
    Empty: ({ description }: any) => <div>{description}</div>,
    Popconfirm: ({ children, onConfirm }: any) =>
      React.cloneElement(React.Children.only(children), {
        onClick: () => onConfirm?.()
      }),
    Spin: ({ children }: any) => <>{children}</>,
    Switch,
    Table,
    Tabs,
    Tag,
    Tooltip,
    message: {
      error: mocks.messageErrorMock,
      success: mocks.messageSuccessMock,
      warning: mocks.messageWarningMock
    }
  }
})

vi.mock("@/store/watchlists", () => ({
  useWatchlistsStore: (selector: (state: Record<string, unknown>) => unknown) =>
    selector({
      setActiveTab: mocks.setActiveTabMock,
      setOutputsJobFilter: mocks.setOutputsJobFilterMock,
      setOutputsRunFilter: mocks.setOutputsRunFilterMock,
      openJobForm: mocks.openJobFormMock
    })
}))

vi.mock("@/services/watchlists", () => ({
  cancelWatchlistRun: (...args: any[]) => mocks.cancelWatchlistRunMock(...args),
  exportRunTalliesCsv: (...args: any[]) => mocks.exportRunTalliesCsvMock(...args),
  fetchScrapedItems: (...args: any[]) => mocks.fetchScrapedItemsMock(...args),
  fetchWatchlistOutputs: (...args: any[]) => mocks.fetchWatchlistOutputsMock(...args),
  fetchWatchlistSources: (...args: any[]) => mocks.fetchWatchlistSourcesMock(...args),
  getWatchlistRunDiagnostics: (...args: any[]) => mocks.getWatchlistRunDiagnosticsMock(...args),
  getWatchlistRunAudio: (...args: any[]) => mocks.getWatchlistRunAudioMock(...args),
  getWatchlistRunBriefing: (...args: any[]) => mocks.getWatchlistRunBriefingMock(...args),
  retryWatchlistBriefingStage: (...args: any[]) => mocks.retryWatchlistBriefingStageMock(...args),
  retryWatchlistRunAudio: (...args: any[]) => mocks.retryWatchlistRunAudioMock(...args),
  retryWatchlistRunDelivery: (...args: any[]) => mocks.retryWatchlistRunDeliveryMock(...args),
  updateWatchlistSource: (...args: any[]) => mocks.updateWatchlistSourceMock(...args),
  getRunDetails: (...args: any[]) => mocks.getRunDetailsMock(...args),
  triggerWatchlistRun: (...args: any[]) => mocks.triggerWatchlistRunMock(...args),
  updateScrapedItem: (...args: any[]) => mocks.updateScrapedItemMock(...args)
}))

vi.mock("@/services/watchlists-artifacts", () => ({
  fetchWatchlistArtifactBlob: (...args: any[]) => mocks.fetchWatchlistArtifactBlobMock(...args),
  createWatchlistArtifactObjectUrl: (...args: any[]) => mocks.createWatchlistArtifactObjectUrlMock(...args),
  revokeWatchlistArtifactObjectUrl: (...args: any[]) => mocks.revokeWatchlistArtifactObjectUrlMock(...args)
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    getConfig: mocks.getConfigMock
  }
}))

vi.mock("@/utils/dateFormatters", () => ({
  formatRelativeTime: () => "just now"
}))

type MessageHandler = ((event: { data: string }) => void) | null
type OpenHandler = (() => void) | null
type CloseHandler = (() => void) | null
type ErrorHandler = (() => void) | null

class MockWebSocket {
  static readonly CONNECTING = 0
  static readonly OPEN = 1
  static readonly CLOSING = 2
  static readonly CLOSED = 3
  static instances: MockWebSocket[] = []

  readyState = MockWebSocket.CONNECTING
  onopen: OpenHandler = null
  onmessage: MessageHandler = null
  onclose: CloseHandler = null
  onerror: ErrorHandler = null
  close = vi.fn(() => {
    this.readyState = MockWebSocket.CLOSED
    this.onclose?.()
  })

  constructor(
    public readonly url: string,
    public readonly protocols?: string | string[]
  ) {
    MockWebSocket.instances.push(this)
  }

  emitOpen() {
    this.readyState = MockWebSocket.OPEN
    this.onopen?.()
  }

  emitMessage(payload: unknown) {
    this.onmessage?.({ data: JSON.stringify(payload) })
  }

  emitClose() {
    this.readyState = MockWebSocket.CLOSED
    this.onclose?.()
  }

  emitError() {
    this.onerror?.()
  }

  static reset() {
    MockWebSocket.instances = []
  }
}

const baseRunDetails = {
  id: 10,
  job_id: 1,
  status: "running",
  started_at: "2026-02-18T10:00:00Z",
  finished_at: null,
  stats: {
    items_found: 0,
    items_ingested: 0,
    items_filtered: 0,
    items_errored: 0
  },
  filter_tallies: {},
  error_msg: null,
  log_text: null,
  log_path: null,
  truncated: false,
  filtered_sample: null
}

const CachedRunStatus = () => {
  const { data } = useWatchlistsQuery("runs", { page: 1, size: 20 }, async () => ({
    items: [{ id: 10, status: "running", job_id: 1 }],
    total: 1
  }))
  return <span data-testid="cached-run-status">{data?.items[0]?.status}</span>
}

describe("RunDetailDrawer stream lifecycle", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    MockWebSocket.reset()
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "self_host")
    vi.stubGlobal("WebSocket", MockWebSocket as unknown as typeof WebSocket)
    vi.spyOn(HTMLAnchorElement.prototype, "click").mockImplementation(() => undefined)
    mocks.translateMock.mockImplementation(
      (key: string, defaultValue?: unknown, options?: Record<string, unknown>) => {
        if (typeof defaultValue !== "string") return key
        if (!options) return defaultValue
        return defaultValue.replace(/\{\{\s*([.\w-]+)\s*\}\}/g, (_match, token) => {
          const value = options[token]
          return value == null ? "" : String(value)
        })
      }
    )

    mocks.getConfigMock.mockResolvedValue({
      serverUrl: "http://127.0.0.1:8000",
      authMode: "single-user",
      apiKey: "test-key"
    })
    mocks.getRunDetailsMock.mockReset().mockResolvedValue(baseRunDetails)
    mocks.fetchScrapedItemsMock.mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      size: 20,
      has_more: false
    })
    mocks.fetchWatchlistSourcesMock.mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      size: 200,
      has_more: false
    })
    mocks.fetchWatchlistOutputsMock.mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      size: 1,
      has_more: false
    })
    mocks.getWatchlistRunAudioMock.mockResolvedValue({
      run_id: 10,
      task_id: null,
      status: "unknown",
      download_url: null
    })
    mocks.getWatchlistRunBriefingMock.mockResolvedValue(null)
    mocks.getWatchlistRunDiagnosticsMock.mockResolvedValue({
      run_id: 10,
      generated_at: "2026-05-19T04:00:00Z",
      run: { id: 10, status: "completed" }
    })
    mocks.retryWatchlistBriefingStageMock.mockImplementation(
      async (_runId: number, stage: string) => {
        if (stage === "generate_audio") {
          return {
            run_id: 10,
            stages: {
              generate_audio: { status: "queued", task_id: "retry-audio-10" }
            },
            audio: {
              run_id: 10,
              task_id: "retry-audio-10",
              status: "pending",
              download_url: null
            }
          }
        }
        return {
          run_id: 10,
          output: { id: 55 },
          stages: {
            [stage]: { status: "completed", outcome: "sent" }
          }
        }
      }
    )
    mocks.retryWatchlistRunAudioMock.mockResolvedValue({
      run_id: 10,
      stage: "audio",
      retried: true,
      task_id: "retry-audio-10"
    })
    mocks.retryWatchlistRunDeliveryMock.mockResolvedValue({
      run_id: 10,
      stage: "delivery",
      retried: true,
      output_id: 55,
      delivery_results: [{ channel: "email", status: "sent" }]
    })
    mocks.updateWatchlistSourceMock.mockResolvedValue({ id: 1, active: true })
    mocks.fetchWatchlistArtifactBlobMock.mockResolvedValue(new Blob(["audio-bytes"], { type: "audio/mpeg" }))
    mocks.createWatchlistArtifactObjectUrlMock.mockReturnValue("blob:http://127.0.0.1/audio-artifact")
    mocks.revokeWatchlistArtifactObjectUrlMock.mockImplementation(() => undefined)
    mocks.updateScrapedItemMock.mockResolvedValue({})
    mocks.exportRunTalliesCsvMock.mockResolvedValue("")
    mocks.triggerWatchlistRunMock.mockResolvedValue({ id: 999, status: "pending", job_id: 1 })
    mocks.cancelWatchlistRunMock.mockResolvedValue({ cancelled: true })
  })

  afterEach(() => {
    cleanup()
    vi.useRealTimers()
    vi.unstubAllEnvs()
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
    vi.doUnmock("@/services/background-proxy")
  })

  const waitForFirstSocket = async (): Promise<MockWebSocket> => {
    await waitFor(() => {
      expect(MockWebSocket.instances.length).toBeGreaterThan(0)
    })
    return MockWebSocket.instances[0]!
  }

  const flushMicrotasks = async (count = 3): Promise<void> => {
    for (let i = 0; i < count; i += 1) {
      await Promise.resolve()
    }
  }

  it("polls hosted run details with a session cookie and no browser access token", async () => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "hosted")
    const hostedConfig = { serverUrl: window.location.origin, authMode: "multi-user" }
    mocks.getConfigMock.mockResolvedValue(hostedConfig)
    mocks.fetchScrapedItemsMock.mockResolvedValueOnce({ items: [], total: 0 })
      .mockResolvedValueOnce({
        items: [{ id: 1, title: "Fresh scraped item", url: "https://example.org/article", source_id: 1 }],
        total: 1
      })

    const completedRun = {
      ...baseRunDetails,
      status: "completed",
      finished_at: "2026-02-18T10:01:00Z",
      log_text: "Morning Brief generated"
    }
    const snapshots = [
      baseRunDetails,
      { ...baseRunDetails, log_text: "Collected two items" },
      null,
      completedRun
    ]
    const cookies = new Map([[window.location.origin, "tldw_session=test-session"]])
    const fetchRunDetails = vi.fn<typeof fetch>(async (input, init) => {
      // Model the browser attaching the session cookie to a same-origin fetch.
      const origin = new URL(String(input), window.location.origin).origin
      const cookie = init?.credentials === "omit" ? undefined : cookies.get(origin)
      if (!cookie || new Headers(init?.headers).has("Authorization")) {
        return Response.json({ detail: "Not authenticated" }, { status: 401 })
      }
      expect(input).toBe("/api/proxy/watchlists/runs/10/details?include_tallies=true")
      expect(init?.method).toBe("GET")
      const snapshot = snapshots.shift()
      if (snapshot === null) return Response.json({ detail: "Unavailable" }, { status: 503 })
      return Response.json(snapshot ?? completedRun)
    })

    vi.doMock("@/services/background-proxy", () => ({
      bgRequest: async (payload: TldwRequestPayload) => {
        const response = await tldwRequest(payload, {
          getConfig: mocks.getConfigMock,
          fetchFn: fetchRunDetails
        })
        if (!response.ok) throw new Error(response.error)
        return response.data
      }
    }))
    const { getRunDetails } = await vi.importActual<typeof import("@/services/watchlists")>(
      "@/services/watchlists"
    )
    mocks.getRunDetailsMock.mockImplementation(getRunDetails)
    vi.useFakeTimers()

    await act(async () => {
      render(
        <>
          <CachedRunStatus />
          <RunDetailDrawer open runId={10} onClose={vi.fn()} />
        </>
      )
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1)
    })
    expect(screen.getByText("Running")).toBeInTheDocument()

    expect(screen.getByText("No items found")).toBeInTheDocument()

    await act(async () => {
      await vi.advanceTimersByTimeAsync(5_001)
    })
    expect(screen.getByText("Collected two items")).toBeInTheDocument()

    await act(async () => {
      await vi.advanceTimersByTimeAsync(5_001)
    })
    expect(screen.getByText("Collected two items")).toBeInTheDocument()

    await act(async () => {
      await vi.advanceTimersByTimeAsync(5_001)
    })
    expect(screen.getByText("Completed")).toBeInTheDocument()
    expect(screen.getByText("Morning Brief generated")).toBeInTheDocument()
    expect(screen.queryByText("Stream error")).not.toBeInTheDocument()
    expect(MockWebSocket.instances).toHaveLength(0)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(15_000)
    })
    expect(screen.getByTestId("cached-run-status")).toHaveTextContent("completed")
    expect(screen.getByText("Fresh scraped item")).toBeInTheDocument()
    expect(mocks.fetchScrapedItemsMock).toHaveBeenCalledTimes(2)
    expect(fetchRunDetails).toHaveBeenCalledTimes(4)
  })

  it.each([
    ["global", (status: string) => ({ q: status })],
    ["job-scoped", (status: string) => ({ job_id: 1, status })]
  ] as const)("refreshes %s status-filtered pages when a hosted run completes", async (_label, filter) => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "hosted")
    vi.useFakeTimers()
    let persistedRun = baseRunDetails
    mocks.getRunDetailsMock.mockResolvedValueOnce(baseRunDetails).mockImplementationOnce(async () => {
      persistedRun = { ...baseRunDetails, status: "succeeded" }
      return persistedRun
    })

    const FilteredRunList = ({ status }: { status: string }) => {
      const { data } = useWatchlistsQuery("runs", { page: 1, size: 20, ...filter(status) }, async () => {
        const matches = persistedRun.status === status
        return { items: matches ? [persistedRun] : [], total: matches ? 1 : 0 }
      })
      return <span data-testid={`filtered-${status}`}>{data?.total}:{data?.items[0]?.status}</span>
    }

    render(
      <>
        <FilteredRunList status="running" />
        <FilteredRunList status="succeeded" />
        <RunDetailDrawer open runId={10} onClose={vi.fn()} />
      </>
    )
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1)
    })
    expect(screen.getByTestId("filtered-running")).toHaveTextContent("1:running")
    expect(screen.getByTestId("filtered-succeeded")).toHaveTextContent("0:")

    await act(async () => {
      await vi.advanceTimersByTimeAsync(5_001)
    })
    expect(screen.getByText("Completed")).toBeInTheDocument()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1)
    })
    expect(screen.getByTestId("filtered-running")).toHaveTextContent("0:")
    expect(screen.getByTestId("filtered-succeeded")).toHaveTextContent("1:succeeded")
  })

  it.each(["closing the drawer", "turning off Live"])(
    "ignores an in-flight hosted refresh after %s",
    async (action) => {
      vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "hosted")
      vi.useFakeTimers()
      let finishRefresh!: (details: typeof baseRunDetails) => void
      const inFlight = new Promise<typeof baseRunDetails>((resolve) => {
        finishRefresh = resolve
      })
      mocks.getRunDetailsMock.mockResolvedValueOnce(baseRunDetails).mockReturnValueOnce(inFlight)
      const onClose = vi.fn()
      const { rerender } = render(<RunDetailDrawer open runId={10} onClose={onClose} />)

      await act(async () => {
        await flushMicrotasks()
      })
      await act(async () => {
        await vi.advanceTimersByTimeAsync(15_000)
      })
      expect(mocks.getRunDetailsMock).toHaveBeenCalledTimes(2)

      if (action === "closing the drawer") {
        rerender(<RunDetailDrawer open={false} runId={10} onClose={onClose} />)
      } else {
        fireEvent.click(screen.getByRole("button", { name: "Live" }))
      }
      await act(async () => {
        finishRefresh({ ...baseRunDetails, status: "completed" })
        await vi.advanceTimersByTimeAsync(15_000)
      })

      expect(screen.queryByText("Completed")).not.toBeInTheDocument()
      expect(mocks.getRunDetailsMock).toHaveBeenCalledTimes(2)
    }
  )

  it("keeps polling the current hosted run when an earlier run loads late", async () => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "hosted")
    vi.useFakeTimers()
    let finishEarlierRun!: (details: typeof baseRunDetails) => void
    const earlierRun = new Promise<typeof baseRunDetails>((resolve) => {
      finishEarlierRun = resolve
    })
    const currentRun = { ...baseRunDetails, id: 11, log_text: "Current run started" }
    mocks.getRunDetailsMock
      .mockReturnValueOnce(earlierRun)
      .mockResolvedValueOnce(currentRun)
      .mockResolvedValueOnce({
        ...currentRun,
        status: "completed",
        log_text: "Current run finished"
      })
    const onClose = vi.fn()
    const { rerender } = render(<RunDetailDrawer open runId={10} onClose={onClose} />)

    await act(async () => {
      rerender(<RunDetailDrawer open runId={11} onClose={onClose} />)
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1)
    })
    expect(screen.getByText("Current run started")).toBeInTheDocument()

    await act(async () => {
      finishEarlierRun(baseRunDetails)
      await vi.advanceTimersByTimeAsync(0)
    })
    expect(screen.getByText("Current run started")).toBeInTheDocument()

    await act(async () => {
      await vi.advanceTimersByTimeAsync(5_001)
    })
    expect(screen.getByText("Current run finished")).toBeInTheDocument()
    expect(mocks.getRunDetailsMock).toHaveBeenLastCalledWith(11, expect.any(AbortSignal))
  })

  it("keeps polling the current hosted run when a previous cancellation finishes", async () => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "hosted")
    vi.useFakeTimers()
    let finishCancellation!: (result: { cancelled: boolean }) => void
    const cancellation = new Promise<{ cancelled: boolean }>((resolve) => {
      finishCancellation = resolve
    })
    mocks.cancelWatchlistRunMock.mockReturnValueOnce(cancellation)
    const currentRun = { ...baseRunDetails, id: 11 }
    let finishCurrentRun!: (details: typeof currentRun) => void
    const currentDetails = new Promise<typeof currentRun>((resolve) => {
      finishCurrentRun = resolve
    })
    mocks.getRunDetailsMock
      .mockResolvedValueOnce(baseRunDetails)
      .mockReturnValueOnce(currentDetails)
      .mockResolvedValueOnce({ ...currentRun, status: "completed" })
    const onClose = vi.fn()
    const { rerender } = render(<RunDetailDrawer open runId={10} onClose={onClose} />)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1)
    })
    fireEvent.click(screen.getByRole("button", { name: "Cancel run" }))
    expect(mocks.cancelWatchlistRunMock).toHaveBeenCalledWith(10)
    await act(async () => {
      rerender(<RunDetailDrawer open runId={11} onClose={onClose} />)
    })
    expect(screen.queryByRole("button", { name: "Cancel run" })).not.toBeInTheDocument()

    await act(async () => {
      finishCurrentRun(currentRun)
      finishCancellation({ cancelled: true })
      await vi.advanceTimersByTimeAsync(1)
    })
    expect(screen.getByText("Running")).toBeInTheDocument()

    await act(async () => {
      await vi.advanceTimersByTimeAsync(5_001)
    })
    expect(screen.getByText("Completed")).toBeInTheDocument()
  })

  it("refreshes the persisted hosted snapshot and items after cancelling the open run", async () => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "hosted")
    mocks.getRunDetailsMock.mockResolvedValueOnce(baseRunDetails)
      .mockResolvedValueOnce({ ...baseRunDetails, status: "cancelled", log_text: "Collection cancelled after the first item" })
    mocks.fetchScrapedItemsMock.mockResolvedValueOnce({ items: [], total: 0 })
      .mockResolvedValue({
        items: [{ id: 1, title: "Item collected before cancel", url: "https://example.org/article", source_id: 1 }],
        total: 1
      })
    render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)
    expect(await screen.findByText("No items found")).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: "Cancel run" }))

    expect(await screen.findByText("Collection cancelled after the first item")).toBeInTheDocument()
    expect(await screen.findByText("Item collected before cancel")).toBeInTheDocument()
    expect(mocks.getRunDetailsMock).toHaveBeenCalledTimes(2)
  })

  it("refreshes the worker's final details and items after a hosted cancellation acknowledgement", async () => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "hosted")
    vi.useFakeTimers()
    const acknowledged = {
      ...baseRunDetails,
      status: "cancelled",
      finished_at: new Date().toISOString(),
      error_msg: "cancelled_by_user",
      log_text: "Cancellation acknowledged"
    }
    mocks.getRunDetailsMock.mockResolvedValueOnce(baseRunDetails)
      .mockResolvedValueOnce(acknowledged)
      .mockRejectedValueOnce(new Error("Temporarily unavailable"))
      .mockResolvedValue({
        ...acknowledged,
        stats: { ...acknowledged.stats, source_statuses: [] },
        log_text: "Worker saved the final run"
      })
    mocks.fetchScrapedItemsMock.mockResolvedValueOnce({ items: [], total: 0 })
      .mockResolvedValueOnce({ items: [], total: 0 })
      .mockResolvedValue({
        items: [{ id: 2, title: "Final scraped item", url: "https://example.org/article", source_id: 1 }],
        total: 1
      })

    render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)
    await act(async () => { await vi.advanceTimersByTimeAsync(1) })
    fireEvent.click(screen.getByRole("button", { name: "Cancel run" }))
    await act(async () => { await vi.advanceTimersByTimeAsync(1) })
    expect(screen.getByText("Cancellation acknowledged")).toBeInTheDocument()

    await act(async () => { await vi.advanceTimersByTimeAsync(20_000) })
    await act(async () => { await vi.advanceTimersByTimeAsync(1) })
    expect(screen.getByText("Worker saved the final run")).toBeInTheDocument()
    expect(screen.getByText("Final scraped item")).toBeInTheDocument()
    expect(mocks.getRunDetailsMock).toHaveBeenCalledTimes(4)
  })

  it("stops retrying an unfinished cancellation and leaves a manual refresh", async () => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "hosted")
    vi.useFakeTimers()
    const acknowledged = {
      ...baseRunDetails,
      status: "cancelled",
      finished_at: new Date().toISOString(),
      error_msg: "cancelled_by_user"
    }
    mocks.getRunDetailsMock.mockResolvedValue(acknowledged)
    render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)

    await act(async () => { await vi.advanceTimersByTimeAsync(125_000) })
    const count = mocks.getRunDetailsMock.mock.calls.length
    expect(count).toBeGreaterThan(1)
    await act(async () => { await vi.advanceTimersByTimeAsync(15_000) })
    expect(mocks.getRunDetailsMock).toHaveBeenCalledTimes(count)

    mocks.getRunDetailsMock.mockResolvedValue({
      ...acknowledged, stats: { ...acknowledged.stats, source_statuses: [] }, log_text: "Final run log"
    })
    fireEvent.click(screen.getByRole("button", { name: "Refresh" }))
    await act(async () => { await vi.advanceTimersByTimeAsync(1) })
    expect(screen.getByText("Final run log")).toBeInTheDocument()
  })

  it("keeps the terminal Activity row when an in-flight list read returns old status", async () => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "hosted")
    vi.useFakeTimers()
    let finishListRead!: (run: RunDetailResponse) => void
    const staleListRead = new Promise<RunDetailResponse>((resolve) => {
      finishListRead = resolve
    })
    const completed = { ...baseRunDetails, status: "succeeded" }
    mocks.getRunDetailsMock.mockResolvedValueOnce(baseRunDetails).mockResolvedValue(completed)
    const readList = vi.fn().mockResolvedValueOnce(baseRunDetails).mockReturnValueOnce(staleListRead)
    const Activity = () => {
      const list = useWatchlistsQuery("runs", { page: 1, size: 20 }, async ({ signal }) => ({
        items: [await readList(signal)], total: 1
      }))
      return <>
        <button onClick={() => void list.refetch()}>Refresh activity</button>
        <span data-testid="activity-status">{list.data?.items[0]?.status}</span>
        {list.error && <span data-testid="activity-error">{list.error.message}</span>}
      </>
    }

    render(<><Activity /><RunDetailDrawer open runId={10} onClose={vi.fn()} /></>)
    await act(async () => { await vi.advanceTimersByTimeAsync(1) })
    fireEvent.click(screen.getByRole("button", { name: "Refresh activity" }))
    await act(async () => { await vi.advanceTimersByTimeAsync(5_002) })
    await act(async () => { await vi.advanceTimersByTimeAsync(1) })
    expect(screen.getByTestId("activity-status")).toHaveTextContent("succeeded")
    await act(async () => {
      finishListRead(baseRunDetails)
      await vi.advanceTimersByTimeAsync(1)
    })
    expect(screen.getByTestId("activity-status")).toHaveTextContent("succeeded")
    expect(screen.queryByTestId("activity-error")).not.toBeInTheDocument()
  })

  it("preserves a terminal list row when an older active hosted snapshot arrives", async () => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "hosted")
    vi.useFakeTimers()
    let finishDetails!: (details: RunDetailResponse) => void
    const delayed = new Promise<RunDetailResponse>((resolve) => {
      finishDetails = resolve
    })
    const completed = { ...baseRunDetails, status: "succeeded", finished_at: "2026-02-18T10:03:00Z" }
    let persisted: RunDetailResponse = baseRunDetails
    mocks.getRunDetailsMock.mockResolvedValueOnce(baseRunDetails).mockReturnValueOnce(delayed)

    const Runs = () => {
      const { data } = useWatchlistsQuery("runs", { page: 1, size: 20 },
        async () => ({ items: [persisted], total: 1 }),
        { refetchInterval: (query) => query.state.data?.items[0]?.status === "running" ? 2_000 : false })
      return <span data-testid="unfiltered-status">{data?.items[0]?.status}</span>
    }

    render(<><Runs /><RunDetailDrawer open runId={10} onClose={vi.fn()} /></>)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5_002)
    })
    expect(mocks.getRunDetailsMock).toHaveBeenCalledTimes(2)
    expect(screen.getByTestId("unfiltered-status")).toHaveTextContent("running")

    persisted = completed
    await act(async () => {
      await vi.advanceTimersByTimeAsync(2_001)
    })
    expect(screen.getByTestId("unfiltered-status")).toHaveTextContent("succeeded")

    await act(async () => {
      finishDetails({ ...baseRunDetails, log_text: "Delayed active snapshot" })
      await vi.advanceTimersByTimeAsync(1)
    })
    expect(screen.getByText("Delayed active snapshot")).toBeInTheDocument()
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1)
    })
    expect(screen.getByTestId("unfiltered-status")).toHaveTextContent("succeeded")
  })

  it("reconciles persisted hosted details after reopening the run during cancellation", async () => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "hosted")
    vi.useFakeTimers()
    let finishCancellation!: (result: { cancelled: boolean }) => void
    const cancellation = new Promise<{ cancelled: boolean }>((resolve) => {
      finishCancellation = resolve
    })
    let finishReopenedPoll!: (details: RunDetailResponse) => void
    const reopenedPoll = new Promise<RunDetailResponse>((resolve) => {
      finishReopenedPoll = resolve
    })
    const cancelled = { ...baseRunDetails, status: "cancelled", log_text: "Persisted cancellation details" }
    mocks.cancelWatchlistRunMock.mockReturnValueOnce(cancellation)
    mocks.getRunDetailsMock.mockResolvedValueOnce(baseRunDetails)
      .mockReturnValueOnce(reopenedPoll).mockResolvedValue(cancelled)
    const onClose = vi.fn()
    const { rerender } = render(<RunDetailDrawer open runId={10} onClose={onClose} />)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1)
    })
    fireEvent.click(screen.getByRole("button", { name: "Cancel run" }))
    rerender(<RunDetailDrawer open={false} runId={null} onClose={onClose} />)
    rerender(<RunDetailDrawer open runId={10} onClose={onClose} />)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(5_002)
    })
    expect(mocks.getRunDetailsMock).toHaveBeenCalledTimes(2)

    await act(async () => {
      finishCancellation({ cancelled: true })
      await vi.advanceTimersByTimeAsync(1)
    })
    await act(async () => {
      finishReopenedPoll({ ...baseRunDetails, log_text: "Pre-cancellation log" })
      await vi.advanceTimersByTimeAsync(10_001)
    })
    expect(mocks.getRunDetailsMock).toHaveBeenCalledTimes(3)
    expect(screen.getByText("Persisted cancellation details")).toBeInTheDocument()
    expect(screen.queryByText("Pre-cancellation log")).not.toBeInTheDocument()
  })

  it("refreshes the hosted items page selected during cancellation", async () => {
    vi.stubEnv("NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE", "hosted")
    vi.useFakeTimers()
    let finishCancellation!: (result: { cancelled: boolean }) => void
    const cancellation = new Promise<{ cancelled: boolean }>((resolve) => {
      finishCancellation = resolve
    })
    let persistedCancellation = false
    mocks.cancelWatchlistRunMock.mockReturnValueOnce(cancellation)
    mocks.getRunDetailsMock.mockResolvedValueOnce(baseRunDetails)
      .mockResolvedValue({ ...baseRunDetails, status: "cancelled" })
    mocks.fetchScrapedItemsMock.mockImplementation(async ({ page }) => {
      const title = page === 1 ? "First items page"
        : persistedCancellation ? "Second items page after cancel" : "Old second items page"
      return { items: [{ id: 1, title, url: "https://example.org/article", source_id: 1 }], total: 21 }
    })

    render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1)
    })
    fireEvent.click(screen.getByRole("button", { name: "Cancel run" }))
    fireEvent.click(screen.getByRole("button", { name: "Next scraped items page" }))
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1)
    })
    expect(screen.getByText("Old second items page")).toBeInTheDocument()

    persistedCancellation = true
    await act(async () => {
      finishCancellation({ cancelled: true })
      await vi.advanceTimersByTimeAsync(1)
    })
    await act(async () => {
      await vi.advanceTimersByTimeAsync(1)
    })
    expect(screen.getByText("Second items page after cancel")).toBeInTheDocument()
    expect(mocks.fetchScrapedItemsMock).toHaveBeenLastCalledWith(
      { run_id: 10, page: 2, size: 20 },
      expect.any(AbortSignal)
    )
  })

  it("applies stream updates and transitions active run to completed without refetch", async () => {
    render(
      <>
        <CachedRunStatus />
        <RunDetailDrawer open runId={10} onClose={vi.fn()} />
      </>
    )
    await waitFor(() => expect(screen.getByTestId("cached-run-status")).toHaveTextContent("running"))

    const ws = await waitForFirstSocket()
    ws.emitOpen()

    ws.emitMessage({
      type: "snapshot",
      run: {
        id: 10,
        job_id: 1,
        status: "running",
        started_at: "2026-02-18T10:00:00Z",
        finished_at: null
      },
      stats: {
        items_found: 1,
        items_ingested: 0
      },
      log_tail: "initial line\n",
      log_truncated: false
    })

    await waitFor(() => {
      expect(screen.getByText(/initial line/)).toBeInTheDocument()
      expect(screen.getByText(/Live stream: Connected/)).toBeInTheDocument()
    })

    ws.emitMessage({
      type: "run_update",
      run: {
        id: 10,
        job_id: 1,
        status: "completed",
        started_at: "2026-02-18T10:00:00Z",
        finished_at: "2026-02-18T10:01:00Z"
      },
      stats: {
        items_found: 2,
        items_ingested: 2
      }
    })

    await waitFor(() => {
      expect(screen.getByText("Completed")).toBeInTheDocument()
    })
    expect(mocks.getRunDetailsMock).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(screen.getByTestId("cached-run-status")).toHaveTextContent("completed"))
  })

  it("loads and displays pending audio status when the run has an audio task", async () => {
    mocks.getRunDetailsMock.mockResolvedValue({
      ...baseRunDetails,
      stats: {
        ...baseRunDetails.stats,
        audio_briefing_task_id: "audio-task-10"
      }
    })
    mocks.getWatchlistRunAudioMock.mockResolvedValue({
      run_id: 10,
      task_id: "audio-task-10",
      status: "pending",
      download_url: null
    })

    render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)

    await waitFor(() => {
      expect(mocks.getWatchlistRunAudioMock).toHaveBeenCalledWith(10, expect.any(AbortSignal))
    })
    expect(screen.getByText("Audio briefing")).toBeInTheDocument()
    await waitFor(() => {
      expect(screen.getByText("Queued")).toBeInTheDocument()
    })
  })

  it("displays requested audio status from run stats when no task was created", async () => {
    mocks.getRunDetailsMock.mockResolvedValue({
      ...baseRunDetails,
      status: "completed",
      finished_at: "2026-02-18T10:01:00Z",
      stats: {
        ...baseRunDetails.stats,
        audio_briefing_requested: true,
        audio_briefing_status: "configuration_required",
        audio_briefing_reason: "tts_defaults_unavailable",
        audio_request_id: "wla_no_task"
      }
    })

    render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)

    await waitFor(() => {
      expect(screen.getByText("Audio briefing")).toBeInTheDocument()
      expect(screen.getByText("Configuration required")).toBeInTheDocument()
      expect(screen.getByText("Reason: tts_defaults_unavailable")).toBeInTheDocument()
      expect(mocks.getWatchlistRunAudioMock).not.toHaveBeenCalled()
    })
  })

  it("shows a retry-created audio task before persisted run stats refresh", async () => {
    mocks.getRunDetailsMock.mockResolvedValue({
      ...baseRunDetails,
      status: "completed",
      finished_at: "2026-02-18T10:01:00Z",
      stats: {
        ...baseRunDetails.stats,
        audio_briefing_requested: true,
        audio_briefing_status: "queue_unavailable",
        audio_briefing_reason: "audio_queue_unavailable"
      }
    })

    render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)

    await waitFor(() => {
      expect(screen.getByText("No audio task created")).toBeInTheDocument()
      expect(screen.getByRole("button", { name: "Retry audio" })).toBeInTheDocument()
    })

    fireEvent.click(screen.getByRole("button", { name: "Retry audio" }))

    await waitFor(() => {
      expect(mocks.retryWatchlistBriefingStageMock).toHaveBeenCalledWith(10, "generate_audio")
      expect(screen.getByText("Task retry-audio-10")).toBeInTheDocument()
    })
  })

  it("displays completed audio with authenticated blob download buttons", async () => {
    mocks.getRunDetailsMock.mockResolvedValue({
      ...baseRunDetails,
      status: "completed",
      finished_at: "2026-02-18T10:01:00Z",
      stats: {
        ...baseRunDetails.stats,
        audio_briefing_task_id: "audio-task-10"
      }
    })
    mocks.getWatchlistRunAudioMock.mockResolvedValue({
      run_id: 10,
      task_id: "audio-task-10",
      status: "completed",
      download_url: "/api/v1/watchlists/runs/10/audio/download",
      script_artifact: {
        title: "Briefing script",
        uri: "file:///srv/tldw/watchlists/runs/10/script.md",
        download_url: "/api/v1/watchlists/runs/10/audio/script/download"
      },
      speaker_artifacts: [
        {
          speaker_id: "host",
          label: "Host",
          uri: "file:///srv/tldw/watchlists/runs/10/host.mp3"
        },
        {
          speaker_id: "analyst",
          label: "Analyst",
          uri: "file:///srv/tldw/watchlists/runs/10/analyst.mp3",
          download_url: "/api/v1/watchlists/runs/10/audio/speakers/analyst/download"
        }
      ],
      final_artifact: {
        title: "Final mix",
        uri: "file:///srv/tldw/watchlists/runs/10/final.mp3",
        download_url: "/api/v1/watchlists/runs/10/audio/final/download",
        mime_type: "audio/mpeg"
      }
    })

    render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)

    await waitFor(() => {
      expect(screen.getByText("Final audio available")).toBeInTheDocument()
    })
    const downloadFinalBtn = screen.getByRole("button", { name: "Download final audio" })
    fireEvent.click(downloadFinalBtn)
    await waitFor(() => {
      expect(mocks.fetchWatchlistArtifactBlobMock).toHaveBeenCalledWith(
        "/api/v1/watchlists/runs/10/audio/download",
        expect.objectContaining({ mimeType: "audio/mpeg" })
      )
      expect(mocks.createWatchlistArtifactObjectUrlMock).toHaveBeenCalled()
      expect(mocks.revokeWatchlistArtifactObjectUrlMock).toHaveBeenCalled()
    })

    expect(screen.getByText("Audio artifacts")).toBeInTheDocument()
    expect(screen.getByText("Briefing script")).toBeInTheDocument()
    expect(screen.getByText("Host")).toBeInTheDocument()
    expect(screen.getByText("Analyst")).toBeInTheDocument()
    expect(screen.getByText("Final mix")).toBeInTheDocument()
    expect(screen.getByText("script.md")).toBeInTheDocument()
    expect(screen.getByText("host.mp3")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Open Briefing script" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Open Analyst" })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Open Final mix" })).toBeInTheDocument()
    expect(screen.queryByText(/file:\/\//)).not.toBeInTheDocument()
    expect(screen.queryByText(/srv\/tldw/)).not.toBeInTheDocument()
  })

  it("offers stage-specific retry and diagnostics controls without triggering a full rerun", async () => {
    mocks.getRunDetailsMock.mockResolvedValue({
      ...baseRunDetails,
      status: "completed",
      finished_at: "2026-02-18T10:01:00Z",
      stats: {
        ...baseRunDetails.stats,
        audio_briefing_task_id: "audio-task-10"
      }
    })
    mocks.fetchWatchlistOutputsMock.mockResolvedValue({
      items: [{ id: 55 }],
      total: 1,
      page: 1,
      size: 1,
      has_more: false
    })
    mocks.getWatchlistRunAudioMock.mockResolvedValue({
      run_id: 10,
      task_id: "audio-task-10",
      status: "failed",
      download_url: null,
      error: "tts_failed"
    })

    render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)

    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Retry delivery" })).toBeInTheDocument()
      expect(screen.getByRole("button", { name: "Retry audio" })).toBeInTheDocument()
      expect(screen.getByRole("button", { name: "Download diagnostics" })).toBeInTheDocument()
    })

    fireEvent.click(screen.getByRole("button", { name: "Retry delivery" }))
    fireEvent.click(screen.getByRole("button", { name: "Retry audio" }))
    fireEvent.click(screen.getByRole("button", { name: "Download diagnostics" }))

    await waitFor(() => {
      expect(mocks.retryWatchlistBriefingStageMock).toHaveBeenCalledWith(10, "deliver:email", {})
      expect(mocks.retryWatchlistBriefingStageMock).toHaveBeenCalledWith(10, "generate_audio")
      expect(mocks.getWatchlistRunDiagnosticsMock).toHaveBeenCalledWith(10)
    })
    expect(mocks.triggerWatchlistRunMock).not.toHaveBeenCalled()
  })

  it("asks before repeating a completed delivery even after reopening Activity", async () => {
    mocks.getRunDetailsMock.mockResolvedValue({ ...baseRunDetails, status: "completed" })
    mocks.fetchWatchlistOutputsMock.mockResolvedValue({ items: [{ id: 55 }], total: 1 })
    const view = render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)
    const retry = () => screen.getByRole("button", { name: "Retry delivery" })
    await waitFor(() => expect(retry()).toBeEnabled())
    fireEvent.click(retry())
    await waitFor(() => expect(mocks.retryWatchlistBriefingStageMock).toHaveBeenCalledTimes(1))
    await waitFor(() => expect(retry()).toBeEnabled())
    view.rerender(<div>Closed</div>)
    view.rerender(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)
    await waitFor(() => expect(retry()).toBeEnabled())
    fireEvent.click(retry())
    expect(await screen.findByText("Request delivery again?")).toBeVisible()
    expect(mocks.retryWatchlistBriefingStageMock).toHaveBeenCalledTimes(1)
    fireEvent.click(screen.getByRole("button", { name: "Retry anyway" }))
    await waitFor(() => expect(mocks.retryWatchlistBriefingStageMock).toHaveBeenCalledTimes(2))
  })

  it("requires explicit confirmation before retrying an unknown delivery outcome", async () => {
    mocks.getRunDetailsMock.mockResolvedValue({
      ...baseRunDetails,
      status: "completed",
      finished_at: "2026-02-18T10:01:00Z"
    })
    mocks.fetchWatchlistOutputsMock.mockResolvedValue({
      items: [{ id: 55 }],
      total: 1,
      page: 1,
      size: 1,
      has_more: false
    })
    mocks.getWatchlistRunBriefingMock.mockResolvedValue({
      run_id: 10,
      delivery_status: "unknown",
      stages: {
        "deliver:email": { status: "failed", outcome: "unknown", retryable: true }
      }
    })

    render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)

    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Retry delivery" })).toBeInTheDocument()
    })

    fireEvent.click(screen.getByRole("button", { name: "Retry delivery" }))
    expect(mocks.retryWatchlistBriefingStageMock).not.toHaveBeenCalled()
    expect(await screen.findByText("Previous delivery outcome is unknown")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: "Retry anyway" }))
    await waitFor(() => {
      expect(mocks.retryWatchlistBriefingStageMock).toHaveBeenCalledWith(10, "deliver:email", {
        confirm_unknown_delivery_retry: true
      })
    })
  })

  it("does not report success when stage-specific retries are skipped", async () => {
    mocks.getRunDetailsMock.mockResolvedValue({
      ...baseRunDetails,
      status: "completed",
      finished_at: "2026-02-18T10:01:00Z",
      stats: {
        ...baseRunDetails.stats,
        audio_briefing_task_id: "audio-task-10"
      }
    })
    mocks.fetchWatchlistOutputsMock.mockResolvedValue({
      items: [{ id: 55 }],
      total: 1,
      page: 1,
      size: 1,
      has_more: false
    })
    mocks.getWatchlistRunAudioMock.mockResolvedValue({
      run_id: 10,
      task_id: "audio-task-10",
      status: "failed",
      download_url: null,
      error: "tts_failed"
    })
    mocks.retryWatchlistBriefingStageMock.mockImplementation(async (_runId: number, stage: string) => ({
      run_id: 10,
      stages: {
        [stage]: { status: "skipped" }
      }
    }))

    render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)

    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Retry delivery" })).toBeInTheDocument()
      expect(screen.getByRole("button", { name: "Retry audio" })).toBeInTheDocument()
    })

    fireEvent.click(screen.getByRole("button", { name: "Retry delivery" }))
    fireEvent.click(screen.getByRole("button", { name: "Retry audio" }))

    await waitFor(() => {
      expect(mocks.retryWatchlistBriefingStageMock).toHaveBeenCalledWith(10, "deliver:email", {})
      expect(mocks.retryWatchlistBriefingStageMock).toHaveBeenCalledWith(10, "generate_audio")
    })
    expect(mocks.messageWarningMock).toHaveBeenCalledWith("Delivery retry was not started.")
    expect(mocks.messageWarningMock).toHaveBeenCalledWith("Audio retry was not started.")
    expect(mocks.messageSuccessMock).not.toHaveBeenCalled()
    expect(mocks.triggerWatchlistRunMock).not.toHaveBeenCalled()
  })

  it("sends confirm_unknown_delivery_retry after a server 409 when local briefing is stale or absent", async () => {
    mocks.getRunDetailsMock.mockResolvedValue({
      ...baseRunDetails,
      status: "completed",
      finished_at: "2026-02-18T10:01:00Z"
    })
    mocks.fetchWatchlistOutputsMock.mockResolvedValue({
      items: [{ id: 55 }],
      total: 1,
      page: 1,
      size: 1,
      has_more: false
    })
    mocks.getWatchlistRunBriefingMock.mockResolvedValue(null)
    mocks.retryWatchlistBriefingStageMock
      .mockRejectedValueOnce(new Error("unknown_delivery_confirmation_required"))
      .mockResolvedValueOnce({
        run_id: 10,
        output: { id: 55 },
        stages: {
          "deliver:email": { status: "completed", outcome: "sent" }
        }
      })

    render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)

    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Retry delivery" })).toBeInTheDocument()
    })

    fireEvent.click(screen.getByRole("button", { name: "Retry delivery" }))

    await waitFor(() => {
      expect(screen.getByTestId("unknown-delivery-confirm-alert")).toBeInTheDocument()
      expect(screen.getByText("Previous delivery outcome is unknown")).toBeInTheDocument()
    })

    fireEvent.click(screen.getByRole("button", { name: "Retry anyway" }))

    await waitFor(() => {
      expect(mocks.retryWatchlistBriefingStageMock).toHaveBeenNthCalledWith(
        2,
        10,
        "deliver:email",
        { confirm_unknown_delivery_retry: true }
      )
    })
    expect(screen.queryByTestId("unknown-delivery-confirm-alert")).not.toBeInTheDocument()
  })

  it("preserves existing source_statuses on partial run_update and refetches run details on complete", async () => {
    mocks.getRunDetailsMock.mockResolvedValue({
      ...baseRunDetails,
      status: "running",
      stats: {
        items_found: 5,
        items_ingested: 2,
        source_statuses: [
          {
            source_id: 42,
            name: "Security Blog",
            status: "ok",
            items_found: 5,
            items_ingested: 2
          }
        ]
      }
    })

    render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)

    await waitFor(() => {
      expect(screen.getByText("Security Blog")).toBeInTheDocument()
    })
    const initialFetches = mocks.getRunDetailsMock.mock.calls.length

    const ws = await waitForFirstSocket()
    ws.emitOpen()
    ws.emitMessage({
      type: "run_update",
      run: {
        id: 10,
        job_id: 1,
        status: "running",
        started_at: "2026-02-18T10:00:00Z",
        finished_at: null
      },
      stats: {
        items_found: 8,
        items_ingested: 6
      }
    })

    await waitFor(() => {
      // Partial run_update stats without source_statuses must NOT erase Security Blog
      expect(screen.getByText("Security Blog")).toBeInTheDocument()
    })

    ws.emitMessage({
      type: "complete",
      status: "completed"
    })

    await waitFor(() => {
      expect(mocks.getRunDetailsMock.mock.calls.length).toBeGreaterThan(initialFetches)
    })
  })

  it("reconnects after unexpected close when run is non-terminal", async () => {
    vi.useFakeTimers()
    render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1)
      await flushMicrotasks(5)
    })
    expect(MockWebSocket.instances.length).toBeGreaterThan(0)
    const ws = MockWebSocket.instances[0]!
    await act(async () => {
      ws.emitOpen()
      await flushMicrotasks()
    })
    expect(screen.getByText(/Live stream: Connected/)).toBeInTheDocument()

    await act(async () => {
      ws.emitClose()
      await flushMicrotasks()
    })
    expect(screen.getByText(/Live stream: Reconnecting/)).toBeInTheDocument()

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1_000)
      await flushMicrotasks()
    })
    expect(MockWebSocket.instances.length).toBe(2)

    const ws2 = MockWebSocket.instances[1]!
    await act(async () => {
      ws2.emitOpen()
      await flushMicrotasks()
    })
    expect(screen.getByText(/Live stream: Connected/)).toBeInTheDocument()
  })

  it("shows stream errors and handles complete events by disconnecting", async () => {
    render(
      <>
        <CachedRunStatus />
        <RunDetailDrawer open runId={10} onClose={vi.fn()} />
      </>
    )
    await waitFor(() => expect(screen.getByTestId("cached-run-status")).toHaveTextContent("running"))

    const ws = await waitForFirstSocket()
    ws.emitOpen()
    ws.emitError()

    await waitFor(() => {
      expect(screen.getByText("Stream error")).toBeInTheDocument()
      expect(screen.getByText("Stream error").closest('[data-ds-component="Alert"]')).toBeInTheDocument()
      expect(screen.getByText("Live stream error")).toBeInTheDocument()
    })

    ws.emitMessage({
      type: "complete",
      status: "completed"
    })

    await waitFor(() => {
      // A finished run has nothing left to stream.
      expect(screen.queryByText(/Live stream:/)).not.toBeInTheDocument()
    })
    await waitFor(() => expect(screen.getByTestId("cached-run-status")).toHaveTextContent("completed"))
  })

  it("supports manual stream disable without scheduling reconnects", async () => {
    vi.useFakeTimers()
    render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)

    await act(async () => {
      await vi.advanceTimersByTimeAsync(1)
      await flushMicrotasks(5)
    })
    expect(MockWebSocket.instances.length).toBeGreaterThan(0)
    const ws = MockWebSocket.instances[0]!
    await act(async () => {
      ws.emitOpen()
      await flushMicrotasks()
    })
    expect(screen.getByText(/Live stream: Connected/)).toBeInTheDocument()

    await act(async () => {
      fireEvent.click(screen.getByRole("button", { name: "Live" }))
      await flushMicrotasks()
    })
    expect(ws.close).toHaveBeenCalled()
    expect(screen.getByText(/Live stream: Disconnected/)).toBeInTheDocument()

    await act(async () => {
      ws.emitClose()
      await vi.advanceTimersByTimeAsync(20_000)
      await flushMicrotasks()
    })
    expect(MockWebSocket.instances.length).toBe(1)
  })

  it("appends logs and truncates to bounded buffer size", async () => {
    render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)

    const ws = await waitForFirstSocket()
    ws.emitOpen()
    ws.emitMessage({
      type: "snapshot",
      run: {
        id: 10,
        job_id: 1,
        status: "running",
        started_at: "2026-02-18T10:00:00Z",
        finished_at: null
      },
      stats: {},
      log_tail: "start\n",
      log_truncated: false
    })

    const oversizedLog = "a".repeat(210_000)
    ws.emitMessage({
      type: "log",
      text: oversizedLog
    })

    await waitFor(() => {
      expect(screen.getByText("Logs truncated")).toBeInTheDocument()
      expect(screen.getByText("Logs truncated").closest('[data-ds-component="Alert"]')).toBeInTheDocument()
    })

    const pre = document.querySelector("pre")
    expect(pre).not.toBeNull()
    const logText = pre?.textContent || ""
    expect(logText.length).toBe(200_000)
    expect(logText.endsWith("a")).toBe(true)
  })

  it("restores focus to the launch control after drawer closes", async () => {
    const trigger = document.createElement("button")
    trigger.type = "button"
    trigger.textContent = "Open run detail"
    document.body.appendChild(trigger)
    trigger.focus()

    const { rerender } = render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)

    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Close drawer" })).toHaveFocus()
    })

    rerender(<RunDetailDrawer open={false} runId={10} onClose={vi.fn()} />)

    await waitFor(() => {
      expect(trigger).toHaveFocus()
    })

    trigger.remove()
  })

  it("connects live stream via WebSocket subprotocol auth without leaking credentials in the URL", async () => {
    render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)
    const ws = await waitForFirstSocket()
    expect(ws.url).not.toContain("api_key=")
    expect(ws.url).not.toContain("token=")
    expect(ws.protocols).toEqual(["bearer", "test-key"])
  })

  it("does not open a WebSocket connection for an already-terminal run", async () => {
    mocks.getRunDetailsMock.mockResolvedValue({
      ...baseRunDetails,
      status: "succeeded",
      finished_at: "2026-02-01T00:05:00Z"
    })
    render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)
    await screen.findByText("Completed")
    expect(MockWebSocket.instances).toHaveLength(0)
  })

  it("renders briefing pipeline stages and lets users retry render_text even when zero outputs exist", async () => {
    mocks.getRunDetailsMock.mockResolvedValue({
      ...baseRunDetails,
      status: "partial",
      finished_at: "2026-02-01T00:05:00Z"
    })
    mocks.fetchWatchlistOutputsMock.mockResolvedValue({
      items: [],
      total: 0,
      page: 1,
      size: 1,
      has_more: false
    })
    mocks.getWatchlistRunBriefingMock.mockResolvedValue({
      occurrence_id: 1,
      run_id: 10,
      job_id: 1,
      artifact_status: "failed",
      delivery_status: "failed",
      stages: {
        render_text: { status: "failed", retryable: true, code: "template_timeout" },
        persist_text: { status: "skipped", retryable: false },
        "deliver:email": { status: "failed", retryable: true, code: "smtp_unavailable" }
      }
    })
    mocks.retryWatchlistBriefingStageMock.mockResolvedValue({
      occurrence_id: 1,
      run_id: 10,
      job_id: 1,
      artifact_status: "running",
      delivery_status: "waiting_for_artifacts",
      stages: {
        render_text: { status: "running", retryable: false }
      }
    })

    render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)

    expect(await screen.findByTestId("watchlists-run-briefing-stages")).toBeInTheDocument()
    expect(screen.getByText("Generate report")).toBeInTheDocument()
    expect(screen.getByText("template_timeout")).toBeInTheDocument()
    fireEvent.click(screen.getByTestId("run-detail-retry-stage-render_text"))

    await waitFor(() => {
      expect(mocks.retryWatchlistBriefingStageMock).toHaveBeenCalledWith(10, "render_text")
    })
  })

  it("renders a user-cancelled run neutrally without red error recovery callouts", async () => {
    mocks.getRunDetailsMock.mockResolvedValue({
      ...baseRunDetails,
      status: "cancelled",
      finished_at: "2026-02-01T00:05:00Z",
      error_msg: "cancelled_by_user"
    })
    render(<RunDetailDrawer open runId={10} onClose={vi.fn()} />)
    await screen.findByText("Cancelled")
    expect(screen.queryByText("Suggested recovery steps")).not.toBeInTheDocument()
    expect(screen.queryByText("cancelled_by_user")).not.toBeInTheDocument()
    expect(screen.getByText(/cancelled by user/i)).toBeInTheDocument()
  })
})
