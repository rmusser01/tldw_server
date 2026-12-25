import React from "react"
import { MemoryRouter } from "react-router-dom"
import { act, cleanup, fireEvent, render, screen, within } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { CollectionsPlaygroundPage } from "../../index"
import { useCollectionsStore } from "@/store/collections"
import type {
  ReadingImportJobResponse,
  ReadingImportJobStatus
} from "@/types/collections"

const api = vi.hoisted(() => ({
  getReadingList: vi.fn(),
  importReadingList: vi.fn(),
  getReadingImportJob: vi.fn()
}))
vi.mock("@/hooks/useTldwApiClient", () => ({ useTldwApiClient: () => api }))
vi.mock("@/components/Common/WorkspaceConnectionGate", () => ({
  default: ({ children }: React.PropsWithChildren) => children
}))
vi.mock("@/components/Common/DismissibleBetaAlert", () => ({
  DismissibleBetaAlert: () => null
}))
vi.mock("../../ReadingList/ReadingItemsList", () => ({
  ReadingItemsList: () => <p>Reading list</p>
}))
vi.mock("../../Highlights/HighlightsList", () => ({
  HighlightsList: () => null
}))
vi.mock("../../Templates/TemplatesList", () => ({ TemplatesList: () => null }))
vi.mock("../../Digests/DigestSchedulesPanel", () => ({
  DigestSchedulesPanel: () => null
}))
vi.mock("react-i18next", () => {
  const t = (
    key: string,
    fallback: string = key,
    values: Record<string, unknown> = {}
  ) =>
    fallback.replace(/\{\{(\w+)\}\}/g, (_, name: string) =>
      String(values[name] ?? "")
    )
  return { useTranslation: () => ({ t }) }
})
vi.mock("@/hooks/document-workspace/useDocumentOperation", () => ({
  useDocumentOperation: () => owner
}))
vi.mock("@/services/tldw/quick-ingest-authority", () => ({
  quickIngestAuthority: { retain: () => () => {} }
}))

function createOwner(server: string, userId: number) {
  const controller = new AbortController()
  return {
    authorityKey: JSON.stringify([server, userId]),
    signal: controller.signal,
    requestScope: {
      config: {
        serverUrl: server,
        authMode: "multi-user" as const,
        authSource: "cookie-session" as const
      },
      userId
    },
    isCurrent: () => !controller.signal.aborted,
    retire: () => controller.abort()
  }
}
let owner = createOwner("https://reading.test", 1)
let account = 0
const queued = (uuid = "a"): ReadingImportJobResponse => ({
  job_id: 7,
  job_uuid: uuid,
  status: "queued"
})
const completed = (count = 3, uuid = "a"): ReadingImportJobStatus => ({
  ...queued(uuid),
  status: "completed",
  result: {
    source: "pocket",
    imported: count,
    updated: 0,
    skipped: 0,
    errors: []
  }
})
function delayed<T>() {
  let resolve!: (value: T) => void
  let reject!: (reason: Error) => void
  const promise = new Promise<T>((ok, fail) => {
    resolve = ok
    reject = fail
  })
  return { promise, resolve, reject }
}
async function tick(ms: number) {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })
}
function switchTab(name: string) {
  fireEvent.click(screen.getByRole("tab", { name }))
}
function mountImport() {
  const page = render(<CollectionsPlaygroundPage />, { wrapper: MemoryRouter })
  switchTab("Import/Export")
  return page
}
async function upload(mergeTags = true) {
  fireEvent.click(
    screen.getByRole("button", { name: /sources\.pocket\.label/ })
  )
  if (!mergeTags)
    fireEvent.click(
      screen.getByRole("checkbox", {
        name: "Merge imported tags with existing tags"
      })
    )
  const input = document.querySelector<HTMLInputElement>('input[type="file"]')!
  fireEvent.change(input, {
    target: {
      files: [new File(["{}"], "reading.json", { type: "application/json" })]
    }
  })
  await tick(1)
}
const requested = () => api.getReadingImportJob.mock.calls.map(([id]) => id)
const summary = (count: number) =>
  screen.queryByText(`Imported: ${count}, Updated: 0, Skipped: 0`)

beforeEach(() => {
  vi.useFakeTimers()
  owner = createOwner("https://reading.test", ++account)
  useCollectionsStore.getState().resetStore()
  api.getReadingList.mockReset().mockResolvedValue({ items: [], total: 0 })
  api.importReadingList.mockReset().mockResolvedValue(queued())
  api.getReadingImportJob.mockReset().mockResolvedValue(completed())
})
afterEach(() => {
  cleanup()
  owner.retire()
  vi.clearAllTimers()
  vi.useRealTimers()
})

describe("Collections reading import jobs", () => {
  it("announces accepted work and its partial success in the same region", async () => {
    const response = delayed<ReadingImportJobStatus>()
    api.getReadingImportJob.mockReturnValueOnce(response.promise)
    mountImport()
    const region = screen.getByRole("status", { name: "Import" })

    await upload()
    expect(region).toHaveTextContent("Current status: Queued")
    await tick(350)
    expect(requested()).toEqual([7])
    await act(async () => {
      const job = completed()
      response.resolve({ ...job, result: { ...job.result!, errors: ["Could not save a tag"] } })
    })

    expect(screen.getByRole("heading", { name: "Import Complete" })).toBeVisible()
    expect(screen.getByRole("status", { name: "Import" })).toBe(region)
    expect(region).toHaveTextContent("Import Complete. Imported: 3, Updated: 0, Skipped: 0. Import errors: 1")
    expect(within(region).queryByRole("button")).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "Import More" }))
    expect(region).toBeEmptyDOMElement()
  })

  it("resumes the accepted job after leaving Collections before its first GET", async () => {
    const page = mountImport()
    await upload()
    expect(screen.getByText("Current status: Queued")).toBeVisible()
    page.unmount()
    await tick(4000)
    expect(requested()).toEqual([])
    mountImport()
    await tick(2000)
    expect(requested()).toEqual([7])
    expect(summary(3)).toBeVisible()
    expect(api.importReadingList).toHaveBeenCalledTimes(1)
    expect(useCollectionsStore.getState().importFile).toBeNull()
    fireEvent.click(screen.getByRole("button", { name: "Import More" }))
    expect(screen.getByText("Select import source:")).toBeVisible()
  })

  it("retains the submitted merge-tags choice while the server job is being resumed", async () => {
    const page = mountImport()
    await upload(false)
    expect(api.importReadingList.mock.calls[0][0].merge_tags).toBe(false)
    page.unmount()
    mountImport()
    expect(
      screen.getByRole("checkbox", {
        name: "Merge imported tags with existing tags"
      })
    ).not.toBeChecked()
    expect(document.querySelector('input[type="file"]')).toBeDisabled()
  })

  it.each(["hide", "unmount"])(
    "retires an in-flight GET on %s and resumes only on return",
    async (leave) => {
      const response = delayed<ReadingImportJobStatus>()
      api.getReadingImportJob.mockReturnValueOnce(response.promise)
      const page = mountImport()
      await upload()
      await tick(350)
      expect(requested()).toEqual([7])
      if (leave === "hide") switchTab("Reading List")
      else page.unmount()
      await act(async () =>
        response.resolve({ ...queued(), status: "processing" })
      )
      await tick(4000)
      expect(requested()).toEqual([7])
      if (leave === "hide") switchTab("Import/Export")
      else mountImport()
      await tick(2000)
      expect(requested()).toEqual([7, 7])
      expect(summary(3)).toBeVisible()
    }
  )

  it.each(["account", "server"])(
    "keeps overlapping job IDs separate after a change of %s",
    async (change) => {
      const old = delayed<ReadingImportJobStatus>()
      api.getReadingImportJob
        .mockReturnValueOnce(old.promise)
        .mockResolvedValueOnce(completed(8, "b"))
        .mockResolvedValueOnce(completed(3))
      api.importReadingList
        .mockResolvedValueOnce(queued())
        .mockResolvedValueOnce(queued("b"))
      const firstServer = owner.requestScope.config.serverUrl
      const firstUser = owner.requestScope.userId
      const page = mountImport()
      await upload()
      await tick(350)
      owner.retire()
      owner = createOwner(
        change === "server" ? "https://other.test" : firstServer,
        change === "account" ? 800 : firstUser
      )
      page.rerender(<CollectionsPlaygroundPage />)
      expect(screen.queryByText("Current status: Queued")).toBeNull()
      await upload()
      await tick(350)
      expect(summary(8)).toBeVisible()
      await act(async () => old.resolve(completed(91)))
      await tick(3000)
      expect(summary(8)).toBeVisible()
      expect(summary(91)).toBeNull()
      owner.retire()
      owner = createOwner(firstServer, firstUser)
      page.rerender(<CollectionsPlaygroundPage />)
      await tick(2000)
      expect(summary(3)).toBeVisible()
      expect(requested()).toEqual([7, 7, 7])
      expect(api.importReadingList).toHaveBeenCalledTimes(2)
    }
  )

  it("retires a pending upload from an earlier visit to the same owner", async () => {
    const late = delayed<ReadingImportJobResponse>()
    api.importReadingList.mockReturnValueOnce(late.promise)
    const firstServer = owner.requestScope.config.serverUrl
    const firstUser = owner.requestScope.userId
    const page = mountImport()
    await upload()
    owner.retire()
    owner = createOwner(firstServer, 900)
    page.rerender(<CollectionsPlaygroundPage />)
    owner.retire()
    owner = createOwner(firstServer, firstUser)
    page.rerender(<CollectionsPlaygroundPage />)
    await act(async () => late.resolve(queued()))
    await tick(2000)
    expect(document.querySelector('input[type="file"]')).toBeEnabled()
    expect(requested()).toEqual([])
    expect(api.importReadingList).toHaveBeenCalledTimes(1)
  })

  it("removes the previous account's completed summary from a retained hidden tab", async () => {
    const page = mountImport()
    await upload()
    await tick(350)
    expect(summary(3)).toBeVisible()
    switchTab("Reading List")
    owner.retire()
    owner = createOwner("https://other.test", 902)
    page.rerender(<CollectionsPlaygroundPage />)
    expect(summary(3)).toBeNull()
    switchTab("Import/Export")
    expect(screen.getByText("Select import source:")).toBeVisible()
  })

  it("keeps an unacknowledged submission distinct from a resumable job", async () => {
    const accepted = delayed<ReadingImportJobResponse>()
    api.importReadingList.mockReturnValueOnce(accepted.promise)
    const page = mountImport()
    await upload()
    expect(api.importReadingList).toHaveBeenCalledTimes(1)
    expect(screen.queryByText(/Current status:/)).toBeNull()
    page.unmount()
    mountImport()
    await tick(3000)
    expect(requested()).toEqual([])
    expect(document.querySelector('input[type="file"]')).toBeDisabled()
    switchTab("Reading List")
    await act(async () => accepted.resolve(queued()))
    await tick(3000)
    expect(requested()).toEqual([])
    switchTab("Import/Export")
    await tick(2000)
    expect(summary(3)).toBeVisible()
    expect(api.importReadingList).toHaveBeenCalledTimes(1)
  })

  it("lets the returning owner submit again when a pending POST is rejected after the original view left", async () => {
    const pending = delayed<ReadingImportJobResponse>()
    api.importReadingList.mockReturnValueOnce(pending.promise)
    const page = mountImport()
    await upload()
    page.unmount()
    mountImport()
    await tick(250)
    expect(document.querySelector('input[type="file"]')).toBeDisabled()
    await act(async () =>
      pending.reject(
        Object.assign(new Error("upload rejected"), { status: 400 })
      )
    )
    expect(document.querySelector('input[type="file"]')).toBeEnabled()
    expect(screen.getByText(/invalid file content/)).toBeVisible()
    expect(requested()).toEqual([])
    expect(api.importReadingList).toHaveBeenCalledTimes(1)
  })

  it("ignores a read rejected after a reopened pane has already shown the completed result", async () => {
    const old = delayed<ReadingImportJobStatus>()
    api.getReadingImportJob.mockReturnValueOnce(old.promise)
    mountImport()
    await upload()
    await tick(350)
    switchTab("Reading List")
    switchTab("Import/Export")
    await tick(350)
    expect(summary(3)).toBeVisible()
    await act(async () =>
      old.reject(Object.assign(new Error("retired request"), { status: 403 }))
    )
    await tick(3000)
    expect(summary(3)).toBeVisible()
    expect(screen.queryByText("retired request")).toBeNull()
    expect(requested()).toEqual([7, 7])
  })

  it("recovers a transient status error by checking the same accepted job", async () => {
    api.getReadingImportJob.mockRejectedValueOnce(
      Object.assign(new Error("temporarily unavailable"), { status: 503 })
    )
    mountImport()
    await upload()
    await tick(350)
    expect(document.querySelector('input[type="file"]')).toBeDisabled()
    expect(
      screen.getAllByText(/temporarily unavailable/).length
    ).toBeGreaterThan(0)
    await tick(6500)
    expect(requested()).toEqual([7, 7])
    expect(summary(3)).toBeVisible()
    expect(api.importReadingList).toHaveBeenCalledTimes(1)
  })

  it.each([403, 404])(
    "stops on a definitive status HTTP %i and lets the user start again",
    async (status) => {
      api.getReadingImportJob.mockRejectedValueOnce(
        Object.assign(new Error("unavailable job"), { status })
      )
      mountImport()
      await upload()
      await tick(6500)
      expect(requested()).toEqual([7])
      expect(screen.getAllByText("unavailable job").length).toBeGreaterThan(0)
      fireEvent.click(screen.getByRole("button", { name: "Try Again" }))
      await upload()
      await tick(350)
      expect(summary(3)).toBeVisible()
    }
  )

  it.each(["failed", "cancelled", "quarantined"])(
    "shows %s work with partial counts and permits another import",
    async (status) => {
      api.getReadingImportJob.mockResolvedValueOnce({
        ...completed(1),
        status,
        error_message: "unreadable entry"
      })
      mountImport()
      const region = screen.getByRole("status", { name: "Import" })
      await upload()
      expect(region).toHaveTextContent("Current status: Queued")
      await tick(6500)
      expect(screen.getByText("Import Failed")).toBeVisible()
      expect(screen.getByText("unreadable entry")).toBeVisible()
      expect(summary(1)).toBeVisible()
      expect(screen.getByRole("status", { name: "Import" })).toBe(region)
      expect(region).toHaveTextContent("Import Failed. unreadable entry. Imported: 1, Updated: 0, Skipped: 0")
      expect(screen.queryByText("Import Complete")).toBeNull()
      fireEvent.click(screen.getByRole("button", { name: "Try Again" }))
      expect(screen.getByText("Select import source:")).toBeVisible()
    }
  )
})
