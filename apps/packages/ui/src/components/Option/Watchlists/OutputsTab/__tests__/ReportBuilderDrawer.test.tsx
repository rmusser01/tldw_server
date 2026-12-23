// @vitest-environment jsdom

import React from "react"
import { fireEvent, screen, waitFor } from "@testing-library/react"
import { render } from "../../shared/__tests__/render-with-watchlists-query"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { ReportBuilderDrawer } from "../ReportBuilderDrawer"
import type { ScrapedItem, WatchlistContainer, WatchlistRun } from "@/types/watchlists"

const serviceMocks = vi.hoisted(() => ({
  createWatchlistOutput: vi.fn(),
  fetchScrapedItems: vi.fn(),
  fetchWatchlistJobs: vi.fn(),
  fetchWatchlistRuns: vi.fn(),
  fetchWatchlistTemplates: vi.fn()
}))

const uiMocks = vi.hoisted(() => ({
  messageError: vi.fn(),
  messageSuccess: vi.fn()
}))

vi.mock("react-i18next", async () => {
  const { watchlistsT } = await import("@/components/Option/Watchlists/shared/__tests__/watchlists-test-t")
  return { useTranslation: () => ({ t: watchlistsT }) }
})

vi.mock("@/design-system/states", () => ({
  READY_STATE_LABEL: "Registry Ready"
}))

vi.mock("antd", () => {
  const Select = ({ value, onChange, options = [], ...rest }: any) => (
    <select
      data-testid={rest["data-testid"] || "antd-select"}
      data-value={value == null ? "" : String(value)}
      value={value == null ? "" : String(value)}
      onChange={(event) => {
        const next = event.currentTarget.value
        const option = options.find((entry: any) => String(entry.value) === next)
        onChange?.(option && typeof option.value === "number" ? Number(next) : next || null)
      }}
    >
      <option value="" />
      {options.map((option: any) => (
        <option key={String(option.value)} value={String(option.value)}>
          {String(option.label)}
        </option>
      ))}
    </select>
  )

  return {
    Alert: ({ title, message, description }: any) => (
      <div role="status">
        <div>{title || message}</div>
        <div>{description}</div>
      </div>
    ),
    Button: ({ children, onClick, loading, disabled, ...rest }: any) => (
      <button
        type="button"
        disabled={Boolean(loading || disabled)}
        onClick={() => onClick?.()}
        {...rest}
      >
        {children}
      </button>
    ),
    Checkbox: ({ children, checked, onChange, ...rest }: any) => (
      <label>
        <input
          type="checkbox"
          checked={Boolean(checked)}
          onChange={(event) => onChange?.(event)}
          {...rest}
        />
        {children}
      </label>
    ),
    Drawer: ({ open, title, children, extra, onClose }: any) =>
      open ? (
        <div data-testid="report-builder-drawer">
          <div>{title}</div>
          {extra}
          <button type="button" onClick={() => onClose?.()}>
            Close
          </button>
          {children}
        </div>
      ) : null,
    Empty: ({ description, children }: any) => <div>{description}{children}</div>,
    Input: ({ value, onChange, ...rest }: any) => (
      <input value={value || ""} onChange={(event) => onChange?.(event)} {...rest} />
    ),
    Select,
    Spin: () => <div>Loading</div>,
    Tag: ({ children }: any) => <span>{children}</span>,
    message: {
      error: uiMocks.messageError,
      success: uiMocks.messageSuccess
    }
  }
})

vi.mock("@/services/watchlists", () => ({
  createWatchlistOutput: (...args: unknown[]) => serviceMocks.createWatchlistOutput(...args),
  fetchScrapedItems: (...args: unknown[]) => serviceMocks.fetchScrapedItems(...args),
  fetchWatchlistJobs: (...args: unknown[]) => serviceMocks.fetchWatchlistJobs(...args),
  fetchWatchlistRuns: (...args: unknown[]) => serviceMocks.fetchWatchlistRuns(...args),
  fetchWatchlistTemplates: (...args: unknown[]) => serviceMocks.fetchWatchlistTemplates(...args)
}))

const ctiWatchlist: WatchlistContainer = {
  id: 42,
  name: "Healthcare ransomware",
  description: "Track hospital incidents",
  objective: "Track ransomware impact",
  domain: "cti_osint",
  status: "active",
  priority: "critical",
  tags: ["ransomware"],
  created_at: "2026-05-15T00:00:00Z",
  updated_at: "2026-05-15T00:00:00Z"
}

const newsWatchlist: WatchlistContainer = {
  ...ctiWatchlist,
  id: 43,
  name: "Election developments",
  domain: "news",
  priority: "high"
}

const run: WatchlistRun = {
  id: 81,
  job_id: 9,
  status: "completed",
  started_at: "2026-05-15T10:00:00Z",
  finished_at: "2026-05-15T10:15:00Z",
  stats: { ingested: 2 }
}

const queuedItem: ScrapedItem = {
  id: 101,
  run_id: 81,
  job_id: 9,
  source_id: 11,
  url: "https://vendor.example/cve",
  title: "Vendor advisory",
  summary: "Active exploitation observed.",
  published_at: "2026-05-15T11:00:00Z",
  tags: ["cve"],
  status: "ingested",
  reviewed: false,
  queued_for_briefing: true,
  created_at: "2026-05-15T11:05:00Z",
  alert_summary: null
}

const excludedItem: ScrapedItem = {
  ...queuedItem,
  id: 102,
  title: "Background update",
  queued_for_briefing: false
}

const setupQueueMocks = (queuedItems: ScrapedItem[] = [queuedItem], allItems: ScrapedItem[] = [queuedItem, excludedItem]) => {
  serviceMocks.fetchWatchlistRuns.mockResolvedValue({ items: [run], total: 1, has_more: false })
  serviceMocks.fetchWatchlistTemplates.mockResolvedValue({ items: [], total: 0, has_more: false })
  serviceMocks.fetchWatchlistJobs.mockResolvedValue({ items: [{ id: 9, name: "Advisory monitor" }], total: 1 })
  serviceMocks.fetchScrapedItems.mockImplementation(async (params: any) => {
    if (params?.queued_for_briefing === true) {
      return { items: queuedItems, total: queuedItems.length, has_more: false }
    }
    return { items: allItems, total: allItems.length, has_more: false }
  })
  serviceMocks.createWatchlistOutput.mockResolvedValue({
    id: 9001,
    run_id: 81,
    job_id: 9,
    type: "briefing_markdown",
    format: "md",
    title: "CTI evidence report",
    metadata: {
      report_readiness: {
        state: "warning",
        score: 70,
        warnings: []
      }
    },
    version: 1,
    expired: false,
    created_at: "2026-05-15T12:00:00Z"
  })
}

describe("ReportBuilderDrawer", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    setupQueueMocks()
    Object.defineProperty(window, "innerWidth", {
      configurable: true,
      value: 1024
    })
  })

  it("defaults report preset from selected Watchlist domain", async () => {
    const { rerender } = render(
      <ReportBuilderDrawer
        open
        selectedWatchlist={ctiWatchlist}
        onClose={vi.fn()}
        onCreated={vi.fn()}
      />
    )

    expect(await screen.findByTestId("report-builder-preset")).toHaveAttribute("data-value", "cti_osint")

    rerender(
      <ReportBuilderDrawer
        open
        selectedWatchlist={newsWatchlist}
        onClose={vi.fn()}
        onCreated={vi.fn()}
      />
    )

    expect(await screen.findByTestId("report-builder-preset")).toHaveAttribute("data-value", "news_briefing")
  })

  it("describes runs by monitor and time, not by number alone", async () => {
    render(<ReportBuilderDrawer open selectedWatchlist={ctiWatchlist} onClose={vi.fn()} onCreated={vi.fn()} />)

    const run = await screen.findByTestId("report-builder-run")
    await waitFor(() => expect(run).toHaveTextContent(/Advisory monitor, .+ \(run #\d+\)/))
  })

  it("leads to Updates when nothing is queued", async () => {
    setupQueueMocks([], [excludedItem])
    const onOpenUpdates = vi.fn()
    render(
      <ReportBuilderDrawer
        open
        selectedWatchlist={ctiWatchlist}
        onClose={vi.fn()}
        onCreated={vi.fn()}
        onOpenUpdates={onOpenUpdates}
      />
    )

    fireEvent.click(await screen.findByRole("button", { name: "Choose updates to include" }))
    expect(onOpenUpdates).toHaveBeenCalledTimes(1)
  })

  it("requires a run before generation", async () => {
    serviceMocks.fetchWatchlistRuns.mockResolvedValue({ items: [], total: 0, has_more: false })

    render(
      <ReportBuilderDrawer
        open
        selectedWatchlist={ctiWatchlist}
        onClose={vi.fn()}
        onCreated={vi.fn()}
      />
    )

    const runRequiredTitle = await screen.findByText("Select a run to generate a report.")
    expect(runRequiredTitle.closest('[data-ds-component="Alert"]')).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Generate report" })).toBeDisabled()

    expect(uiMocks.messageError).not.toHaveBeenCalled()
    expect(serviceMocks.createWatchlistOutput).not.toHaveBeenCalled()
  })

  it("shows queued count, empty guidance, and preflight warnings", async () => {
    setupQueueMocks([], [excludedItem])

    render(
      <ReportBuilderDrawer
        open
        selectedWatchlist={ctiWatchlist}
        onClose={vi.fn()}
        onCreated={vi.fn()}
      />
    )

    expect(await screen.findByText("0 queued updates")).toBeInTheDocument()
    expect(screen.getByText("No queued updates found for this run.")).toBeInTheDocument()
    const blockingWarning = screen.getByText("No included updates")
    expect(blockingWarning.closest('[data-ds-component="Alert"]')).toBeInTheDocument()
  })

  it("limits local readiness to basic checks", async () => {
    const readyItems: ScrapedItem[] = [
      { ...queuedItem, reviewed: true, source_id: 11 },
      { ...queuedItem, id: 103, reviewed: true, source_id: 12, title: "Second source update" }
    ]
    const current = readyItems.map(item => ({ ...item, published_at: new Date().toISOString(), content: "Article" }))
    setupQueueMocks(current, current)

    render(
      <ReportBuilderDrawer
        open
        selectedWatchlist={newsWatchlist}
        onClose={vi.fn()}
        onCreated={vi.fn()}
      />
    )

    expect(await screen.findByText("2 queued updates")).toBeInTheDocument()
    const readyBadge = screen.getByText("Basic checks passed")
    expect(readyBadge).toBeInTheDocument()
    expect(readyBadge.closest("[data-ds-component='Badge']")).toHaveAttribute(
      "data-ds-variant",
      "success"
    )
    expect(screen.queryByText("Ready")).not.toBeInTheDocument()
  })

  it("submits Stage 5 report options with queued item ids and warning acknowledgement", async () => {
    const onCreated = vi.fn()

    render(
      <ReportBuilderDrawer
        open
        selectedWatchlist={ctiWatchlist}
        onClose={vi.fn()}
        onCreated={onCreated}
      />
    )

    expect(await screen.findByText("1 queued update")).toBeInTheDocument()
    expect(screen.getByText("1 source")).toBeInTheDocument()
    expect(screen.getByText("1 update not queued")).toBeInTheDocument()
    expect(screen.getByText("No alert evidence")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Proceed with warnings" })).toBeInTheDocument()

    fireEvent.change(screen.getByTestId("report-builder-title"), {
      target: { value: "CTI evidence report" }
    })
    fireEvent.click(screen.getByRole("button", { name: "Proceed with warnings" }))

    await waitFor(() => {
      expect(serviceMocks.createWatchlistOutput).toHaveBeenCalledTimes(1)
    })

    expect(serviceMocks.createWatchlistOutput).toHaveBeenCalledWith({
      run_id: 81,
      item_ids: [101],
      deliveries: { email: { enabled: false }, chatbook: { enabled: false } },
      generate_audio: false,
      generate_tts: false,
      title: "CTI evidence report",
      format: "md",
      report_preset: "cti_osint",
      include_evidence_table: true,
      include_excluded_items: true,
      allow_weak_evidence: true,
      require_reviewed_items: false
    })
    expect(onCreated).toHaveBeenCalled()
  })

  it("stacks management controls at extension-sized widths", async () => {
    Object.defineProperty(window, "innerWidth", {
      configurable: true,
      value: 420
    })

    render(
      <ReportBuilderDrawer
        open
        selectedWatchlist={ctiWatchlist}
        onClose={vi.fn()}
        onCreated={vi.fn()}
      />
    )

    expect(await screen.findByTestId("report-builder-layout")).toHaveAttribute("data-layout", "stacked")
  })

  it("shows explicit error alert with retry when queued items fetch fails", async () => {
    serviceMocks.fetchScrapedItems.mockRejectedValueOnce(new Error("queue fetch failed"))

    render(
      <ReportBuilderDrawer
        open
        selectedWatchlist={ctiWatchlist}
        onClose={vi.fn()}
        onCreated={vi.fn()}
      />
    )

    expect(await screen.findByTestId("report-builder-queue-error")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: "Generate report" })).toBeDisabled()

    setupQueueMocks()
    fireEvent.click(screen.getByRole("button", { name: "Retry" }))
    expect(await screen.findByText("1 queued update")).toBeInTheDocument()
  })

  it("renders more than 8 queued items and allows toggling items and readiness checkboxes", async () => {
    const manyItems: ScrapedItem[] = Array.from({ length: 10 }, (_, idx) => ({
      ...queuedItem,
      id: 200 + idx,
      source_id: 11 + idx,
      reviewed: true,
      published_at: new Date().toISOString(),
      title: `Queued update #${idx + 1}`
    }))
    setupQueueMocks(manyItems, manyItems)

    render(
      <ReportBuilderDrawer
        open
        selectedWatchlist={newsWatchlist}
        onClose={vi.fn()}
        onCreated={vi.fn()}
      />
    )

    fireEvent.click(await screen.findByRole("button", { name: "Show all updates" }))
    expect(await screen.findByText("Queued update #10")).toBeInTheDocument()

    fireEvent.click(screen.getByRole("checkbox", { name: "Queued update #10" }))
    expect(screen.getByTestId("report-submit-scope")).toHaveTextContent("9 selected updates")
    fireEvent.click(screen.getByTestId("report-builder-require-reviewed"))
    fireEvent.click(screen.getByTestId("report-builder-allow-weak-evidence"))

    fireEvent.click(screen.getByRole("button", { name: "Generate report" }))
    await waitFor(() => expect(serviceMocks.createWatchlistOutput).toHaveBeenCalledTimes(1))
    expect(serviceMocks.createWatchlistOutput).toHaveBeenCalledWith(
      expect.objectContaining({
        item_ids: manyItems.slice(0, 9).map((i) => i.id),
        require_reviewed_items: true,
        allow_weak_evidence: false
      })
    )
  })
  it("keeps the primary run and provenance aligned after deselection", async () => {
    const combined = [queuedItem, { ...excludedItem, run_id: 82 }, { ...queuedItem, id: 103, run_id: 83 }]
    render(<ReportBuilderDrawer open selectedWatchlist={newsWatchlist} defaultRunId={81}
      combinedItems={combined} fixedItemIds={[101, 102, 103]} onClose={vi.fn()} onCreated={vi.fn()} />)
    fireEvent.click(await screen.findByTestId("report-builder-checkbox-101"))
    expect(screen.getByText(/2 runs.*#82.*#83.*under run #82/)).toBeVisible()
    fireEvent.click(screen.getByRole("button", { name: "Proceed with warnings" }))
    await waitFor(() => expect(serviceMocks.createWatchlistOutput).toHaveBeenCalledWith(
      expect.objectContaining({ selection_watchlist_id: 43, run_id: 82, item_ids: [102, 103] })
    ))
  })

  it("sends a single-run selection if all other runs are deselected", async () => {
    render(<ReportBuilderDrawer open selectedWatchlist={newsWatchlist} defaultRunId={81}
      combinedItems={[queuedItem, { ...excludedItem, run_id: 82 }]} fixedItemIds={[101, 102]}
      onClose={vi.fn()} onCreated={vi.fn()} />)
    fireEvent.click(await screen.findByTestId("report-builder-checkbox-101"))
    expect(screen.getByTestId("report-submit-scope")).toHaveTextContent(/1 selected/)
    fireEvent.click(screen.getByRole("button", { name: "Proceed with warnings" }))
    await waitFor(() => expect(serviceMocks.createWatchlistOutput).toHaveBeenCalledWith(
      expect.objectContaining({
        run_id: 82, item_ids: [102], selection_watchlist_id: undefined,
        deliveries: { email: { enabled: false }, chatbook: { enabled: false } }
      })
    ))
  })

  it("requires a Watchlist when selecting mixed runs in Reports", async () => {
    render(<ReportBuilderDrawer open selectedWatchlist={null}
      checkedItems={[queuedItem, { ...excludedItem, run_id: 82 }]} onClose={vi.fn()} onCreated={vi.fn()} />)
    fireEvent.click(await screen.findByRole("radio", { name: /2 selected/ }))
    expect(screen.getByText(/Choose a Watchlist before combining/)).toBeVisible()
    expect(screen.getByRole("button", { name: "Generate report" })).toBeDisabled()
  })

  it("warns about stale news and missing origin and lets readers inspect every input", async () => {
    const items = Array.from({ length: 9 }, (_, i) => ({
      ...queuedItem, id: i + 1, title: `Update ${i + 1}`, published_at: "2001-01-01T00:00:00Z",
      url: i === 0 ? null : queuedItem.url
    }))
    setupQueueMocks(items, items)
    render(<ReportBuilderDrawer open selectedWatchlist={newsWatchlist} onClose={vi.fn()} onCreated={vi.fn()} />)
    expect(await screen.findByText(/newest dated update/i)).toBeVisible()
    expect(screen.getByText(/missing source provenance/i)).toBeVisible()
    expect(screen.getByText(/Summary only 9/)).toBeVisible()
    fireEvent.click(screen.getByRole("button", { name: "Show all updates" }))
    expect(screen.getByRole("link", { name: "Update 9" })).toHaveAttribute("href", queuedItem.url)
  })

  it("blocks truncated pages before claiming readiness", async () => {
    serviceMocks.fetchScrapedItems.mockResolvedValue({ items: [queuedItem], total: 500, has_more: false })
    render(<ReportBuilderDrawer open selectedWatchlist={newsWatchlist} onClose={vi.fn()} onCreated={vi.fn()} />)
    expect(await screen.findByText(/inputs changed/i)).toBeVisible()
    expect(screen.getByRole("button", { name: "Generate report" })).toBeDisabled()
    expect(screen.queryByText("Basic checks passed")).toBeNull()
  })

  it.each([8, 9, 199, 200, 201, 500])("reconciles all %i updates and labels the preview", async (count) => {
    const items = Array.from({ length: count }, (_, i) => ({ ...queuedItem, id: i + 1 }))
    serviceMocks.fetchScrapedItems.mockImplementation(async ({ page, size }) => ({
      items: items.slice((page - 1) * size, page * size), total: count, has_more: page * size < count
    }))
    render(<ReportBuilderDrawer open selectedWatchlist={newsWatchlist} onClose={vi.fn()} onCreated={vi.fn()} />)
    expect(await screen.findByText(`Showing 8 of ${count}`)).toBeVisible()
    fireEvent.click(screen.getByRole("button", { name: "Proceed with warnings" }))
    await waitFor(() => expect(serviceMocks.createWatchlistOutput).toHaveBeenCalledTimes(1))
    expect(serviceMocks.createWatchlistOutput.mock.calls[0][0].item_ids).toEqual(items.map(item => item.id))
  })

  it("stops if the queue changed after review", async () => {
    render(<ReportBuilderDrawer open selectedWatchlist={newsWatchlist} onClose={vi.fn()} onCreated={vi.fn()} />)
    const submit = await screen.findByRole("button", { name: "Proceed with warnings" })
    setupQueueMocks([], [excludedItem])
    fireEvent.click(submit)
    expect(await screen.findByText(/inputs changed/i)).toBeVisible()
    expect(serviceMocks.createWatchlistOutput).not.toHaveBeenCalled()
  })

  it("retains the title and offers recovery for a missing template", async () => {
    serviceMocks.createWatchlistOutput.mockRejectedValueOnce(new Error("template_version_not_found"))
    render(<ReportBuilderDrawer open selectedWatchlist={newsWatchlist} onClose={vi.fn()} onCreated={vi.fn()} />)
    const submit = await screen.findByRole("button", { name: "Proceed with warnings" })
    fireEvent.change(screen.getByTestId("report-builder-title"), { target: { value: "My title" } })
    fireEvent.click(submit)
    expect(await screen.findByText(/template unavailable/i)).toBeVisible()
    expect(screen.getByTestId("report-builder-title")).toHaveValue("My title")
  })
})

vi.mock("@/services/recipe-persistence-uncertainty", () => ({
  resolveRecipePersistenceOwnerView: async () => ({ ownerId: "report-draft-test" })
}))

it("recovers report options for the same IDs without storing article bodies", async () => {
  setupQueueMocks()
  const drawer = (ids: number[]) => <ReportBuilderDrawer open selectedWatchlist={ctiWatchlist}
    fixedItemIds={ids} defaultRunId={queuedItem.run_id} onClose={vi.fn()} onCreated={vi.fn()} />
  const first = render(drawer([queuedItem.id]))
  fireEvent.change(screen.getByTestId("report-builder-title"), { target: { value: "First edition" } })
  fireEvent.click(screen.getByTestId("report-builder-require-reviewed"))
  fireEvent.click(await screen.findByText("Save draft in this tab"))
  expect(JSON.stringify(sessionStorage)).not.toContain("Vendor advisory")
  first.unmount()
  const other = render(drawer([excludedItem.id]))
  await screen.findByText("Save draft in this tab")
  expect(screen.queryByText("Resume draft")).toBeNull()
  other.unmount()
  render(drawer([queuedItem.id]))
  fireEvent.click(await screen.findByText("Resume draft"))
  expect(screen.getByTestId("report-builder-title")).toHaveValue("First edition")
  expect(screen.getByTestId("report-builder-require-reviewed")).toBeChecked()
  fireEvent.click(screen.getByText("Discard draft"))
})

it.each(["selected", "queued"])("requires a source choice before generating from %s updates", async source => {
  setupQueueMocks()
  render(<ReportBuilderDrawer open selectedWatchlist={newsWatchlist}
    checkedItems={[excludedItem]} onClose={vi.fn()} onCreated={vi.fn()} />)
  const generate = () => screen.getByRole("button", { name: /Proceed with warnings|Generate report/ })
  const queued = await screen.findByRole("radio", { name: /1 queued/ })
  expect(generate()).toBeDisabled()
  fireEvent.click(source === "selected" ? screen.getByRole("radio", { name: /1 selected/ }) : queued)
  await waitFor(() => expect(generate()).toBeEnabled())
  expect(screen.getByTestId("report-submit-scope")).toHaveTextContent("1 " + source)
  fireEvent.click(generate())
  await waitFor(() => expect(serviceMocks.createWatchlistOutput).toHaveBeenCalledWith(
    expect.objectContaining({ item_ids: [source === "selected" ? 102 : 101] })
  ))
})

it("keeps exclusions separate when comparing checked and queued updates", async () => {
  setupQueueMocks()
  render(<ReportBuilderDrawer open selectedWatchlist={newsWatchlist}
    checkedItems={[queuedItem, excludedItem]} onClose={vi.fn()} onCreated={vi.fn()} />)
  const queue = await screen.findByRole("radio", { name: /1 queued/ })
  const checked = screen.getByRole("radio", { name: /2 selected/ })
  fireEvent.click(checked)
  fireEvent.click(await screen.findByTestId("report-builder-checkbox-101"))
  fireEvent.click(queue)
  expect(await screen.findByTestId("report-builder-checkbox-101")).toBeChecked()
  fireEvent.click(checked)
  await waitFor(() => expect(screen.getByTestId("report-submit-scope")).toHaveTextContent("1 selected"))
  fireEvent.click(screen.getByRole("button", { name: /Proceed with warnings|Generate report/ }))
  await waitFor(() => expect(serviceMocks.createWatchlistOutput).toHaveBeenCalledWith(
    expect.objectContaining({ item_ids: [102] })
  ))
})
