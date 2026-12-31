// @vitest-environment jsdom

import React from "react"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { fireEvent, screen, waitFor, within } from "@testing-library/react"
import { render } from "../../shared/__tests__/render-with-watchlists-query"
import { OutputsTab } from "../OutputsTab"

const mocks = vi.hoisted(() => ({
  getEvidence: vi.fn(),
  createWatchlistOutputMock: vi.fn(),
  fetchWatchlistJobsMock: vi.fn(),
  fetchWatchlistOutputsMock: vi.fn(),
  fetchWatchlistTemplatesMock: vi.fn(),
  downloadWatchlistOutputMock: vi.fn(),
  downloadWatchlistOutputBinaryMock: vi.fn(),
  storeStateRef: { current: {} as Record<string, any> }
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

vi.mock("antd", () => {
  const Select = ({ value, onChange, options = [], allowClear, ...rest }: any) => {
    const normalizedValue = value == null ? "" : String(value)
    return (
      <select
        data-testid={rest["data-testid"] || "antd-select"}
        data-value={normalizedValue}
        value={normalizedValue}
        onChange={(event) => {
          const next = event.currentTarget.value
          onChange?.(next === "" ? null : next)
        }}
      >
        {allowClear ? <option value="" /> : null}
        {options.map((option: any) => (
          <option key={String(option.value)} value={String(option.value)} disabled={Boolean(option.disabled)}>
            {String(option.label)}
          </option>
        ))}
      </select>
    )
  }

  const Button = ({ children, onClick, loading, disabled, ...rest }: any) => (
    <button
      type="button"
      disabled={Boolean(loading || disabled)}
      onClick={() => onClick?.()}
      {...rest}
    >
      {children}
    </button>
  )

  const Table = ({ dataSource = [], columns = [] }: any) => (
    <div data-testid="outputs-table">
      {dataSource.map((record: any, rowIndex: number) => (
        <div key={record.id ?? rowIndex} data-testid={`outputs-row-${record.id}`}>
          {columns.map((column: any, columnIndex: number) => {
            const key = String(column.key ?? column.dataIndex ?? columnIndex)
            const value = column.dataIndex ? record[column.dataIndex] : undefined
            const content = column.render ? column.render(value, record, rowIndex) : value
            return <div key={key}>{content}</div>
          })}
        </div>
      ))}
    </div>
  )

  const Modal = ({ open, children, onOk, onCancel, okText, cancelText, confirmLoading }: any) => (
    open ? (
      <div data-testid="antd-modal">
        {children}
        <button type="button" onClick={() => onCancel?.()}>
          {cancelText || "Cancel"}
        </button>
        <button type="button" disabled={Boolean(confirmLoading)} onClick={() => onOk?.()}>
          {okText || "OK"}
        </button>
      </div>
    ) : null
  )

  return {
    Button,
    Input: ({ value, onChange, ...rest }: any) => (
      <input
        value={value || ""}
        onChange={(event) => onChange?.(event)}
        {...rest}
      />
    ),
    InputNumber: ({ value, onChange, ...rest }: any) => (
      <input
        type="number"
        value={value ?? ""}
        onChange={(event) => {
          const raw = event.currentTarget.value
          onChange?.(raw ? Number(raw) : null)
        }}
        {...rest}
      />
    ),
    Modal,
    Select,
    Space: ({ children }: any) => <>{children}</>,
    Table,
    Tag: ({ children }: any) => <span>{children}</span>,
    Tooltip: ({ children }: any) => <>{children}</>,
    message: {
      success: vi.fn(),
      error: vi.fn()
    }
  }
})

vi.mock("@/utils/dateFormatters", () => ({
  formatRelativeTime: () => "just now"
}))

vi.mock("@/services/watchlists", () => ({
  getWatchlistOutputEvidence: mocks.getEvidence,
  recordWatchlistsOnboardingTelemetry: async () => undefined,
  createWatchlistOutput: (...args: any[]) => mocks.createWatchlistOutputMock(...args),
  fetchWatchlistJobs: (...args: any[]) => mocks.fetchWatchlistJobsMock(...args),
  fetchWatchlists: async () => ({ items: [], total: 0 }),
  fetchWatchlistOutputs: (...args: any[]) => mocks.fetchWatchlistOutputsMock(...args),
  fetchWatchlistTemplates: (...args: any[]) => mocks.fetchWatchlistTemplatesMock(...args),
  downloadWatchlistOutput: (...args: any[]) => mocks.downloadWatchlistOutputMock(...args),
  downloadWatchlistOutputBinary: (...args: any[]) => mocks.downloadWatchlistOutputBinaryMock(...args)
}))

vi.mock("@/store/watchlists", () => ({
  useWatchlistsStore: (selector: (state: any) => unknown) => selector(mocks.storeStateRef.current)
}))

vi.mock("../ReportBuilderDrawer", () => ({
  ReportBuilderDrawer: ({ onCreated }: { onCreated: (result: { id: number }) => void }) => (
    <button onClick={() => onCreated({ id: 888 })}>Finish report</button>
  )
}))

vi.mock("../OutputPreviewDrawer", () => ({
  OutputPreviewDrawer: () => null
}))

const buildOutput = (overrides: Record<string, unknown> = {}) => ({
  id: 18,
  job_id: 4,
  run_id: 91,
  title: "Daily Brief",
  format: "md",
  type: "briefing",
  content: "hello",
  metadata: {
    template_name: "briefing_markdown",
    template_version: 4,
    deliveries: {
      email: {
        channel: "email",
        status: "sent"
      }
    }
  },
  created_at: "2026-02-23T08:00:00Z",
  expires_at: null,
  expired: false,
  ...overrides
})

const baseState = (overrides: Record<string, unknown> = {}) => ({
  outputsPage: 1,
  outputsPageSize: 20,
  outputsJobFilter: null,
  outputsRunFilter: null,
  outputPreviewOpen: false,
  selectedOutputId: null,
  setOutputsPage: vi.fn(),
  setOutputsPageSize: vi.fn(),
  setOutputsJobFilter: vi.fn(),
  setOutputsRunFilter: vi.fn(),
  setRunsJobFilter: vi.fn(),
  setRunsStatusFilter: vi.fn(),
  setActiveTab: vi.fn(),
  setReplacementReport: vi.fn(),
  openRunDetail: vi.fn(),
  openJobForm: vi.fn(),
  openOutputPreview: vi.fn(),
  closeOutputPreview: vi.fn(),
  ...overrides
})

describe("OutputsTab regenerate modal", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    mocks.getEvidence.mockResolvedValue({ output_id: 18, immutable_snapshot: false, snapshot: null })
    mocks.storeStateRef.current = baseState()
    mocks.fetchWatchlistOutputsMock.mockResolvedValue({ items: [buildOutput()], total: 1, has_more: false })
    mocks.fetchWatchlistJobsMock.mockResolvedValue({ items: [], total: 0, has_more: false })
    mocks.fetchWatchlistTemplatesMock.mockResolvedValue({
      items: [
        {
          name: "briefing_markdown",
          format: "md",
          description: "Briefing",
          content: "# {{ title }}",
          updated_at: "2026-02-23T00:00:00Z",
          version: 4,
          history_count: 3,
          available_versions: [1, 2, 4]
        }
      ]
    })
    mocks.createWatchlistOutputMock.mockResolvedValue({ id: 999 })
    mocks.downloadWatchlistOutputMock.mockResolvedValue("")
    mocks.downloadWatchlistOutputBinaryMock.mockResolvedValue(new ArrayBuffer(0))
  })

  it("opens the exact report that was just created even if the list is filtered", async () => {
    render(<OutputsTab />)
    fireEvent.click(await screen.findByRole("button", { name: "Create report" }))
    fireEvent.click(await screen.findByRole("button", { name: "Finish report" }))
    expect(mocks.storeStateRef.current.openOutputPreview).toHaveBeenCalledWith(888)
  })

  it("hydrates template defaults in regenerate modal for text outputs", async () => {
    render(<OutputsTab />)

    fireEvent.click(await screen.findByRole("button", { name: "Regenerate Daily Brief" }))

    await waitFor(() => {
      expect(mocks.fetchWatchlistTemplatesMock).toHaveBeenCalledTimes(1)
    })

    expect(screen.getByTestId("outputs-regenerate-template")).toHaveAttribute(
      "data-value",
      "briefing_markdown"
    )
    expect(
      await screen.findByTestId("outputs-regenerate-template-version-select")
    ).toHaveAttribute("data-value", "4")
  })

  it("uses the exact immutable inputs and original settings for a text revision", async () => {
    mocks.getEvidence.mockResolvedValue({
      output_id: 18, immutable_snapshot: true,
      snapshot: { run_id: 91, job_id: 4, preset: "news_briefing", included_count: 3, included_items: [{ id: 1 }, { id: 2 }, { id: 5 }] }
    })
    render(<OutputsTab />)
    fireEvent.click(await screen.findByRole("button", { name: "Regenerate Daily Brief" }))
    const modal = screen.getByTestId("antd-modal")
    expect(await within(modal).findByText(/3 original updates/)).toBeVisible()
    expect(within(modal).getByText(/review status and wording may change/i)).toBeVisible()
    fireEvent.click(within(modal).getByRole("button", { name: "Regenerate" }))
    await waitFor(() => expect(mocks.createWatchlistOutputMock).toHaveBeenCalledWith(
      expect.objectContaining({
        run_id: 91, item_ids: [1, 2, 5], format: "md", report_preset: "news_briefing",
        template_version: 4, generate_audio: false, generate_tts: false,
        deliveries: { email: { enabled: false }, chatbook: { enabled: false } }
      })
    ))
  })

  it("retains the Watchlist and exact inputs on a combined revision", async () => {
    mocks.getEvidence.mockResolvedValue({
      output_id: 18, immutable_snapshot: true,
      snapshot: {
        run_id: 91, job_id: 4, watchlist_id: 42, preset: "news_briefing", included_count: 2,
        included_items: [{ id: 1, run_id: 91, job_id: 4 }, { id: 5, run_id: 92, job_id: 7 }]
      }
    })
    render(<OutputsTab />)
    fireEvent.click(await screen.findByRole("button", { name: "Regenerate Daily Brief" }))
    const modal = screen.getByTestId("antd-modal")
    expect(await within(modal).findByText(/2 original updates/)).toBeVisible()
    fireEvent.click(within(modal).getByRole("button", { name: "Regenerate" }))
    await waitFor(() => expect(mocks.createWatchlistOutputMock).toHaveBeenCalledWith(
      expect.objectContaining({ selection_watchlist_id: 42, item_ids: [1, 5], include_excluded_items: false })
    ))
  })

  it("requires re-selection when the snapshot is incomplete", async () => {
    mocks.getEvidence.mockResolvedValue({ output_id: 18, immutable_snapshot: false, snapshot: null })
    render(<OutputsTab />)
    fireEvent.click(await screen.findByRole("button", { name: "Regenerate Daily Brief" }))
    const modal = screen.getByTestId("antd-modal")
    expect(await within(modal).findByText(/original inputs unavailable/i)).toBeVisible()
    fireEvent.click(within(modal).getByRole("button", { name: "Regenerate" }))
    expect(mocks.createWatchlistOutputMock).not.toHaveBeenCalled()
    fireEvent.click(within(modal).getByRole("button", { name: "Select updates" }))
    expect(mocks.storeStateRef.current.setReplacementReport).toHaveBeenCalledWith("Daily Brief")
    expect(mocks.storeStateRef.current.setActiveTab).toHaveBeenCalledWith("items")
    expect(mocks.createWatchlistOutputMock).not.toHaveBeenCalled()
  })

  it("routes audio-only artifacts to Activity without creating a text report", async () => {
    mocks.fetchWatchlistOutputsMock.mockResolvedValue({
      items: [buildOutput({ format: "mp3", type: "tts_audio" })], total: 1
    })
    render(<OutputsTab />)
    fireEvent.click(await screen.findByRole("button", { name: "Regenerate Daily Brief" }))
    const modal = screen.getByTestId("antd-modal")
    expect(within(modal).queryByTestId("outputs-regenerate-template")).toBeNull()
    fireEvent.click(within(modal).getByRole("button", { name: "Open Activity" }))
    expect(mocks.storeStateRef.current.openRunDetail).toHaveBeenCalledWith(91)
    expect(mocks.createWatchlistOutputMock).not.toHaveBeenCalled()
  })

  it("restores focus to regenerate trigger when modal closes", async () => {
    render(<OutputsTab />)

    const trigger = await screen.findByRole("button", { name: "Regenerate Daily Brief" })
    trigger.focus()
    fireEvent.click(trigger)

    const modal = await screen.findByTestId("antd-modal")
    fireEvent.click(within(modal).getByRole("button", { name: "Cancel" }))

    await waitFor(() => {
      expect(screen.queryByTestId("antd-modal")).not.toBeInTheDocument()
    })

    await waitFor(() => {
      expect(trigger).toHaveFocus()
    })
  })

  it("links output rows to upstream monitor and run activity", async () => {
    const setActiveTab = vi.fn()
    const setRunsJobFilter = vi.fn()
    const setRunsStatusFilter = vi.fn()
    const openRunDetail = vi.fn()
    const openJobForm = vi.fn()
    mocks.storeStateRef.current = baseState({
      setActiveTab,
      setRunsJobFilter,
      setRunsStatusFilter,
      openRunDetail,
      openJobForm
    })

    render(<OutputsTab />)

    fireEvent.click(await screen.findByTestId("watchlists-output-open-job-18"))
    expect(setActiveTab).toHaveBeenCalledWith("jobs")
    expect(openJobForm).toHaveBeenCalledWith(4)

    fireEvent.click(screen.getByTestId("watchlists-output-open-run-18"))
    expect(setRunsJobFilter).toHaveBeenCalledWith(4)
    expect(setRunsStatusFilter).toHaveBeenCalledWith(null)
    expect(setActiveTab).toHaveBeenCalledWith("runs")
    expect(openRunDetail).toHaveBeenCalledWith(91)
  })

  it("renders delivery state only when output metadata contains delivery statuses", async () => {
    mocks.fetchWatchlistOutputsMock.mockResolvedValue({
      items: [
        buildOutput({
          id: 18,
          metadata: {
            deliveries: {
              email: { channel: "email", status: "sent" }
            }
          }
        }),
        buildOutput({
          id: 19,
          title: "Manual Brief",
          metadata: {}
        })
      ],
      total: 2,
      has_more: false
    })

    render(<OutputsTab />)

    expect(await screen.findByTestId("outputs-row-18")).toHaveTextContent("email Sent")
    expect(screen.getByTestId("outputs-row-19")).toHaveTextContent("-")
  })
})
