// @vitest-environment jsdom

import React from "react"
import { act, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { render } from "../../shared/__tests__/render-with-watchlists-query"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { JobPreviewModal } from "../JobPreviewModal"
import type { JobPreviewResult } from "@/types/watchlists"

const mocks = vi.hoisted(() => ({
  previewWatchlistJobMock: vi.fn()
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, defaultValue?: unknown, options?: Record<string, unknown>) => {
      if (typeof defaultValue !== "string") return _key
      if (!options) return defaultValue
      return defaultValue.replace(/\{\{(\w+)\}\}/g, (_, token) => String(options[token] ?? ""))
    }
  })
}))

vi.mock("@/services/watchlists", () => ({
  previewWatchlistJob: (...args: unknown[]) => mocks.previewWatchlistJobMock(...args)
}))

vi.mock("antd", () => {
  const Modal = ({ open, title, children, onCancel, width, styles, ...rest }: any) => {
    const closeRef = React.useRef<HTMLButtonElement | null>(null)

    React.useEffect(() => {
      if (open) {
        closeRef.current?.focus()
      }
    }, [open])

    if (!open) return null

    return (
      <div
        data-testid={rest["data-testid"]}
        data-width={String(width ?? "")}
        data-body-max-height={String(styles?.body?.maxHeight ?? "")}
      >
        <h2>{title}</h2>
        <button type="button" ref={closeRef} onClick={() => onCancel?.()}>
          Close
        </button>
        {children}
      </div>
    )
  }

  const Spin = () => <div>Loading...</div>
  const Tag = ({ children }: any) => <span>{children}</span>
  const Table = ({ dataSource = [] }: any) => (
    <div data-testid="job-preview-table">
      {dataSource.map((item: any, index: number) => (
        <div key={`${item.url || "item"}-${index}`}>{item.title || item.url || "-"}</div>
      ))}
    </div>
  )

  return {
    Modal,
    Spin,
    Tag,
    Table
  }
})

const buildJob = () => ({
  id: 11,
  name: "Morning monitor",
  description: null,
  scope: { sources: [1] },
  schedule_expr: "0 9 * * *",
  timezone: "UTC",
  active: true,
  output_prefs: {},
  created_at: "2026-02-18T00:00:00Z"
})

const matchesViewportQuery = (query: string, width: number): boolean => {
  const maxWidth = query.match(/max-width:\s*(\d+)px/)
  const minWidth = query.match(/min-width:\s*(\d+)px/)
  if (maxWidth && width > Number(maxWidth[1])) return false
  if (minWidth && width < Number(minWidth[1])) return false
  return Boolean(maxWidth || minWidth)
}

const setViewport = (width: number) => {
  Object.defineProperty(window, "innerWidth", {
    configurable: true,
    value: width
  })
  Object.defineProperty(window, "matchMedia", {
    configurable: true,
    writable: true,
    value: vi.fn().mockImplementation((query: string) => ({
      matches: matchesViewportQuery(query, width),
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

describe("JobPreviewModal focus restoration", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    setViewport(1024)
    mocks.previewWatchlistJobMock.mockReset().mockResolvedValue({
      items: [],
      total: 0,
      ingestable: 0,
      filtered: 0
    })
  })

  it("restores focus to the launch control when preview closes", async () => {
    const trigger = document.createElement("button")
    trigger.type = "button"
    trigger.textContent = "Open preview"
    document.body.appendChild(trigger)
    trigger.focus()

    const { rerender } = render(
      <JobPreviewModal
        job={buildJob() as any}
        open
        onClose={vi.fn()}
      />
    )

    await waitFor(() => {
      expect(screen.getByRole("button", { name: "Close" })).toHaveFocus()
    })

    rerender(
      <JobPreviewModal
        job={buildJob() as any}
        open={false}
        onClose={vi.fn()}
      />
    )

    await waitFor(() => {
      expect(trigger).toHaveFocus()
    })

    trigger.remove()
  })

  it("keeps the selected monitor's preview when an earlier monitor responds late", async () => {
    let finishFirstRequest!: (result: JobPreviewResult) => void
    mocks.previewWatchlistJobMock
      .mockReturnValueOnce(new Promise((resolve) => { finishFirstRequest = resolve }))
      .mockResolvedValueOnce({ items: [], total: 7, ingestable: 2, filtered: 5 })

    const job = buildJob()
    const onClose = vi.fn()
    const { rerender } = render(<JobPreviewModal job={job} open onClose={onClose} />)
    rerender(<JobPreviewModal job={{ ...job, id: 12 }} open onClose={onClose} />)
    expect(await screen.findByText("7 candidates: 2 ingestable, 5 filtered")).toBeInTheDocument()

    await act(async () => { finishFirstRequest({ items: [], total: 0, ingestable: 0, filtered: 0 }) })

    expect(screen.getByText("7 candidates: 2 ingestable, 5 filtered")).toBeInTheDocument()
  })

  it("announces a failed preview and retries the same monitor from the keyboard", async () => {
    const user = userEvent.setup()
    const job = buildJob()
    const onClose = vi.fn()
    mocks.previewWatchlistJobMock
      .mockRejectedValueOnce(new Error("Preview unavailable"))
      .mockResolvedValueOnce({
        items: [{ source_id: 1, title: "Recovered article", decision: "ingest" }],
        total: 1, ingestable: 1, filtered: 0
      })

    render(<JobPreviewModal job={job} open onClose={onClose} />)
    const error = await screen.findByRole("alert")
    expect(error).toHaveTextContent("Could not load the monitor preview.")
    expect(screen.queryByText("No preview data available")).not.toBeInTheDocument()
    const retry = within(error).getByRole("button", { name: "Retry" })
    await user.tab()
    expect(retry).toHaveFocus()
    await user.keyboard("{Enter}")

    expect(await screen.findByText("Recovered article")).toBeVisible()
    expect(screen.getByText("1 candidates: 1 ingestable, 0 filtered")).toBeVisible()
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
    expect(mocks.previewWatchlistJobMock.mock.calls.map(([id, params]) => [id, params])).toEqual([
      [job.id, { limit: 50, per_source: 10 }],
      [job.id, { limit: 50, per_source: 10 }]
    ])
    expect(onClose).not.toHaveBeenCalled()
  })

  it("keeps a successful empty preview when a closed monitor's retry rejects late", async () => {
    const user = userEvent.setup()
    const first = buildJob()
    const second = { ...first, id: 12 }
    const onClose = vi.fn()
    let rejectRetry!: (error: Error) => void
    mocks.previewWatchlistJobMock
      .mockRejectedValueOnce(new Error("Preview unavailable"))
      .mockReturnValueOnce(new Promise((_resolve, reject) => { rejectRetry = reject }))
      .mockResolvedValueOnce({ items: [], total: 0, ingestable: 0, filtered: 0 })
    const view = render(<JobPreviewModal job={first} open onClose={onClose} />)

    await user.click(await screen.findByRole("button", { name: "Retry" }))
    await screen.findByText("Loading...")
    view.rerender(<JobPreviewModal job={null} open={false} onClose={onClose} />)
    view.rerender(<JobPreviewModal job={second} open onClose={onClose} />)
    await screen.findByText("0 candidates: 0 ingestable, 0 filtered")
    await act(async () => { rejectRetry(new Error("Earlier monitor failed")) })

    expect(screen.getByText("0 candidates: 0 ingestable, 0 filtered")).toBeVisible()
    expect(screen.queryByRole("alert")).not.toBeInTheDocument()
    expect(screen.queryByText("No preview data available")).not.toBeInTheDocument()
  })

  it("renders preview candidates as constrained cards in a full-width dialog", async () => {
    setViewport(420)
    mocks.previewWatchlistJobMock.mockResolvedValue({
      items: [
        {
          title: "CVE briefing",
          url: "https://example.com/cve",
          source_id: 5,
          decision: "ingest",
          matched_action: "alert",
          matched_filter_key: "cve",
          matched_filter_type: "keyword",
          matched_filter_id: 9
        }
      ],
      total: 1,
      ingestable: 1,
      filtered: 0
    })

    render(
      <JobPreviewModal
        job={buildJob() as any}
        open
        onClose={vi.fn()}
      />
    )

    await waitFor(() => {
      const modal = screen.getByTestId("job-preview-modal")
      expect(modal).toHaveAttribute("data-width", "100vw")
      expect(modal.getAttribute("data-body-max-height")).toContain("calc(100dvh")
      expect(screen.getByTestId("job-preview-constrained-list")).toBeInTheDocument()
      expect(screen.queryByTestId("job-preview-table")).not.toBeInTheDocument()
      expect(screen.getByText("CVE briefing")).toBeInTheDocument()
    })
  })

  it("normalizes decision filter pill counts to returned sample items and notes sample cap", async () => {
    mocks.previewWatchlistJobMock.mockResolvedValue({
      items: [
        { source_id: 1, title: "Item A", decision: "ingest" },
        { source_id: 1, title: "Item B", decision: "filtered" }
      ],
      total: 80,
      ingestable: 55,
      filtered: 25
    })

    render(<JobPreviewModal job={buildJob() as any} open onClose={vi.fn()} />)

    await waitFor(() => {
      expect(screen.getByTestId("job-preview-filter-all")).toHaveTextContent("All (2)")
      expect(screen.getByTestId("job-preview-filter-ingest")).toHaveTextContent("Ingest (1)")
      expect(screen.getByTestId("job-preview-filter-filtered")).toHaveTextContent("Filtered (1)")
      expect(screen.getByTestId("job-preview-sample-cap-note")).toHaveTextContent(
        "Showing 2 of 80 candidates in preview."
      )
    })
  })
})
