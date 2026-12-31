import React from "react"
import { act, fireEvent, screen, waitFor } from "@testing-library/react"
import { render } from "../../shared/__tests__/render-with-watchlists-query"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { SourceSeenDrawer } from "../SourceSeenDrawer"

const mockState = vi.hoisted(() => ({
  getSourceSeenStatsMock: vi.fn(),
  clearSourceSeenMock: vi.fn(),
  getFeedWebSubStatusMock: vi.fn(),
  subscribeFeedWebSubMock: vi.fn(),
  unsubscribeFeedWebSubMock: vi.fn(),
  messageSuccessMock: vi.fn(),
  messageErrorMock: vi.fn(),
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, defaultValue?: unknown, opts?: unknown) => {
      let text: string | undefined
      let vars: Record<string, unknown> = {}
      if (typeof defaultValue === "string") {
        text = defaultValue
        if (opts && typeof opts === "object") vars = opts as Record<string, unknown>
      } else if (
        defaultValue &&
        typeof defaultValue === "object" &&
        "defaultValue" in (defaultValue as Record<string, unknown>)
      ) {
        const dv = (defaultValue as Record<string, unknown>).defaultValue
        if (typeof dv === "string") text = dv
        vars = defaultValue as Record<string, unknown>
      }
      if (!text) return _key
      return text.replace(/\{\{(\w+)\}\}/g, (_, k) =>
        vars[k] != null ? String(vars[k]) : `{{${k}}}`
      )
    }
  })
}))

vi.mock("antd", () => {
  const Drawer = ({ open, children, title }: any) =>
    open ? (
      <div data-testid="drawer">
        <div data-testid="drawer-title">{title}</div>
        {children}
      </div>
    ) : null

  const Button = ({ children, onClick, loading, danger, ...rest }: any) => (
    <button
      type="button"
      disabled={Boolean(loading)}
      onClick={() => onClick?.()}
      data-testid={rest["data-testid"]}
      data-danger={danger ? "true" : undefined}
    >
      {children}
    </button>
  )

  const Descriptions = ({ children, title }: any) => (
    <div data-testid="descriptions">
      {title && <div data-testid="descriptions-title">{title}</div>}
      {children}
    </div>
  )
  Descriptions.Item = ({ children, label }: any) => (
    <div data-testid={`desc-item-${label}`}>
      <span>{label}</span>
      <span data-testid={`desc-value-${label}`}>{children}</span>
    </div>
  )

  const Spin = () => <div data-testid="loading-spinner" />
  const Tag = ({ children, color }: any) => (
    <span data-testid="tag" data-color={color}>
      {children}
    </span>
  )
  const Alert = ({ message: msg, title }: any) => (
    <div data-testid="alert-error">{title ?? msg}</div>
  )
  const Space = ({ children }: any) => <>{children}</>
  const InputNumber = ({ value, onChange, ...rest }: any) => (
    <input
      type="number"
      data-testid={rest["data-testid"] || "input-number"}
      value={value ?? ""}
      onChange={(e) => onChange?.(e.target.value ? Number(e.target.value) : null)}
    />
  )
  const Popconfirm = ({ children, onConfirm }: any) => {
    // Render children with click triggering onConfirm directly
    return React.cloneElement(React.Children.only(children), {
      onClick: () => onConfirm?.(),
    })
  }

  return {
    Drawer,
    Button,
    Descriptions,
    Spin,
    Tag,
    Alert,
    Space,
    InputNumber,
    Popconfirm,
    message: {
      success: mockState.messageSuccessMock,
      error: mockState.messageErrorMock,
    },
  }
})

vi.mock("@/utils/dateFormatters", () => ({
  formatRelativeTime: (date: string) => `relative(${date})`
}))

vi.mock("@/services/watchlists", () => ({
  getSourceSeenStats: (...args: any[]) => mockState.getSourceSeenStatsMock(...args),
  clearSourceSeen: (...args: any[]) => mockState.clearSourceSeenMock(...args),
  getFeedWebSubStatus: (...args: any[]) => mockState.getFeedWebSubStatusMock(...args),
  subscribeFeedWebSub: (...args: any[]) => mockState.subscribeFeedWebSubMock(...args),
  unsubscribeFeedWebSub: (...args: any[]) => mockState.unsubscribeFeedWebSubMock(...args),
}))

const sampleStats = {
  source_id: 42,
  user_id: 1,
  seen_count: 15,
  latest_seen_at: "2026-02-06T12:00:00Z",
  defer_until: "2026-02-07T12:00:00Z",
  consec_not_modified: 3,
  recent_keys: ["key-1", "key-2", "key-3"],
}

describe("SourceSeenDrawer", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mockState.getSourceSeenStatsMock.mockResolvedValue(sampleStats)
    mockState.clearSourceSeenMock.mockResolvedValue({
      source_id: 42,
      user_id: 1,
      cleared: 15,
      cleared_backoff: true,
    })
    mockState.getFeedWebSubStatusMock.mockResolvedValue(null)
    mockState.subscribeFeedWebSubMock.mockResolvedValue({
      id: 1,
      source_id: 42,
      hub_url: "https://hub.example",
      topic_url: "https://feed.example",
      state: "active"
    })
    mockState.unsubscribeFeedWebSubMock.mockResolvedValue({
      message: "Unsubscribed",
      state: "unsubscribed"
    })
  })

  it("renders nothing when closed", () => {
    render(
      <SourceSeenDrawer open={false} onClose={vi.fn()} sourceId={null} />
    )
    expect(screen.queryByTestId("drawer")).not.toBeInTheDocument()
  })

  it("shows loading spinner initially", () => {
    mockState.getSourceSeenStatsMock.mockReturnValue(new Promise(() => {})) // never resolves
    render(
      <SourceSeenDrawer open={true} onClose={vi.fn()} sourceId={42} />
    )
    expect(screen.getByTestId("loading-spinner")).toBeInTheDocument()
  })

  it("displays stats after loading", async () => {
    render(
      <SourceSeenDrawer open={true} onClose={vi.fn()} sourceId={42} />
    )
    await waitFor(() => {
      expect(screen.getByTestId("desc-value-Seen Count")).toHaveTextContent("15")
    })
    expect(screen.getByTestId("desc-value-Latest Seen")).toHaveTextContent("relative(2026-02-06T12:00:00Z)")
  })

  it("keeps the selected feed's stats when an earlier feed responds late", async () => {
    let finishFirstRequest!: (stats: typeof sampleStats) => void
    mockState.getSourceSeenStatsMock
      .mockReturnValueOnce(new Promise((resolve) => { finishFirstRequest = resolve }))
      .mockResolvedValueOnce({ ...sampleStats, source_id: 43, seen_count: 27 })

    const onClose = vi.fn()
    const { rerender } = render(<SourceSeenDrawer open onClose={onClose} sourceId={42} />)
    rerender(<SourceSeenDrawer open onClose={onClose} sourceId={43} />)
    await waitFor(() => expect(screen.getByTestId("desc-value-Seen Count")).toHaveTextContent("27"))

    await act(async () => { finishFirstRequest(sampleStats) })

    expect(screen.getByTestId("desc-value-Seen Count")).toHaveTextContent("27")
  })

  it("shows backoff badge", async () => {
    render(
      <SourceSeenDrawer open={true} onClose={vi.fn()} sourceId={42} />
    )
    await waitFor(() => {
      const badge = screen.getByTestId("source-seen-backoff-badge")
      expect(badge).toBeInTheDocument()
      expect(badge).toHaveAttribute("data-ds-variant", "warning")
    })
  })

  it("shows calm quiet-feed badge for consec_not_modified >= 5 instead of red danger", async () => {
    mockState.getSourceSeenStatsMock.mockResolvedValue({
      ...sampleStats,
      consec_not_modified: 7,
    })
    render(
      <SourceSeenDrawer open={true} onClose={vi.fn()} sourceId={42} />
    )
    await waitFor(() => {
      const badge = screen.getByTestId("source-seen-backoff-badge")
      expect(badge).toHaveAttribute("data-ds-variant", "info")
      expect(badge).toHaveTextContent("Quiet feed (304 × 7)")
    })
  })

  it("shows green when no backoff", async () => {
    mockState.getSourceSeenStatsMock.mockResolvedValue({
      ...sampleStats,
      defer_until: null,
      consec_not_modified: 0,
    })
    render(
      <SourceSeenDrawer open={true} onClose={vi.fn()} sourceId={42} />
    )
    await waitFor(() => {
      const badge = screen.getByTestId("source-seen-backoff-badge")
      expect(badge).toHaveAttribute("data-ds-variant", "success")
    })
  })

  it("shows recent keys list", async () => {
    render(
      <SourceSeenDrawer open={true} onClose={vi.fn()} sourceId={42} />
    )
    await waitFor(() => {
      expect(screen.getByText("key-1")).toBeInTheDocument()
      expect(screen.getByText("key-2")).toBeInTheDocument()
      expect(screen.getByText("key-3")).toBeInTheDocument()
    })
  })

  it("clear seen calls API with clear_backoff false", async () => {
    render(
      <SourceSeenDrawer open={true} onClose={vi.fn()} sourceId={42} />
    )
    await waitFor(() => {
      expect(screen.getByTestId("clear-seen-btn")).toBeInTheDocument()
    })
    fireEvent.click(screen.getByTestId("clear-seen-btn"))
    await waitFor(() => {
      expect(mockState.clearSourceSeenMock).toHaveBeenCalledWith(42, {
        clear_backoff: false,
      })
    })
  })

  it("clear all calls API with clear_backoff true", async () => {
    render(
      <SourceSeenDrawer open={true} onClose={vi.fn()} sourceId={42} />
    )
    await waitFor(() => {
      expect(screen.getByTestId("clear-all-btn")).toBeInTheDocument()
    })
    fireEvent.click(screen.getByTestId("clear-all-btn"))
    await waitFor(() => {
      expect(mockState.clearSourceSeenMock).toHaveBeenCalledWith(42, {
        clear_backoff: true,
      })
    })
  })

  it("refreshes stats after reset", async () => {
    render(
      <SourceSeenDrawer open={true} onClose={vi.fn()} sourceId={42} />
    )
    await waitFor(() => {
      expect(screen.getByTestId("clear-seen-btn")).toBeInTheDocument()
    })
    fireEvent.click(screen.getByTestId("clear-seen-btn"))
    await waitFor(() => {
      // Stats should be fetched twice: initial load + after reset
      expect(mockState.getSourceSeenStatsMock).toHaveBeenCalledTimes(2)
    })
  })

  it("shows error state", async () => {
    const consoleErrorSpy = vi.spyOn(console, "error").mockImplementation(() => {})
    mockState.getSourceSeenStatsMock.mockRejectedValue(new Error("Network error"))
    try {
      render(
        <SourceSeenDrawer open={true} onClose={vi.fn()} sourceId={42} />
      )
      await waitFor(() => {
        const alert = screen.getByTestId("alert-error")
        expect(alert).toBeInTheDocument()
        expect(alert).toHaveTextContent("Network error")
        expect(alert.closest("[data-ds-component='Alert']")).toBeInTheDocument()
      })
    } finally {
      consoleErrorSpy.mockRestore()
    }
  })

  it("does not show admin section for non-admin", async () => {
    render(
      <SourceSeenDrawer open={true} onClose={vi.fn()} sourceId={42} isAdmin={false} />
    )
    await waitFor(() => {
      expect(screen.getByTestId("desc-value-Seen Count")).toBeInTheDocument()
    })
    expect(screen.queryByTestId("target-user-input")).not.toBeInTheDocument()
  })

  it("shows admin section when isAdmin is true", async () => {
    render(
      <SourceSeenDrawer open={true} onClose={vi.fn()} sourceId={42} isAdmin={true} />
    )
    await waitFor(() => {
      expect(screen.getByTestId("target-user-input")).toBeInTheDocument()
    })
    expect(screen.getByTestId("load-target-btn")).toBeInTheDocument()
  })

  it("shows the feed's health and resumes it when it is paused", async () => {
    const onResume = vi.fn()
    const paused = {
      id: 42,
      name: "My Feed",
      url: "https://feed.example",
      source_type: "rss" as const,
      active: false,
      tags: [],
      status: "paused:404",
      consec_errors: 10,
      created_at: "2026-01-01T00:00:00Z"
    }
    render(
      <SourceSeenDrawer
        open={true}
        onClose={vi.fn()}
        sourceId={42}
        source={paused}
        onResume={onResume}
      />
    )
    await waitFor(() => {
      expect(screen.getByTestId("drawer-title")).toHaveTextContent("Feed health: My Feed")
    })
    fireEvent.click(screen.getByRole("button", { name: "Resume feed" }))
    expect(onResume).toHaveBeenCalledWith(paused)
  })

  it("distinguishes error backoff from quiet 304 backoff instead of showing Active (0)", async () => {
    mockState.getSourceSeenStatsMock.mockResolvedValue({
      ...sampleStats,
      defer_until: new Date(Date.now() + 3600_000).toISOString(),
      consec_not_modified: 0,
      consec_errors: 3,
    })
    render(
      <SourceSeenDrawer
        open={true}
        onClose={vi.fn()}
        sourceId={42}
        source={{
          id: 42,
          name: "Rate Limited Feed",
          url: "https://feed.example",
          source_type: "rss",
          active: true,
          tags: [],
          status: "error:429",
          consec_errors: 3,
          created_at: "2026-01-01T00:00:00Z"
        }}
      />
    )
    await waitFor(() => {
      const badge = screen.getByTestId("source-seen-backoff-badge")
      expect(badge.textContent).not.toContain("Active (0)")
      expect(badge.textContent?.toLowerCase()).toContain("error")
    })
  })

  it("styles subscribe_failed WebSub status as error/warning and notes Reading List scope", async () => {
    mockState.getFeedWebSubStatusMock.mockResolvedValue({
      source_id: 42,
      state: "subscribe_failed",
      hub_url: "https://hub.example",
    })
    render(
      <SourceSeenDrawer
        open={true}
        onClose={vi.fn()}
        sourceId={42}
        source={{
          id: 42,
          name: "WebSub Feed",
          url: "https://feed.example",
          source_type: "rss",
          active: true,
          tags: [],
          created_at: "2026-01-01T00:00:00Z"
        }}
      />
    )
    await waitFor(() => {
      const badge = screen.getByTestId("source-websub-state")
      expect(["danger", "warning"]).toContain(badge.getAttribute("data-ds-variant"))
      expect(screen.getByTestId("source-websub-section").textContent?.toLowerCase()).toContain("reading")
    })
  })
})
