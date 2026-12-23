import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { useWatchlistDraft } from "../useWatchlistDraft"

const resolveOwner = vi.hoisted(() => vi.fn())
vi.mock("@/services/recipe-persistence-uncertainty", () => ({ resolveRecipePersistenceOwnerView: resolveOwner }))
vi.mock("react-i18next", () => ({ useTranslation: () => ({ t: (_key: string, fallback: string) => fallback }) }))

const restore = vi.fn()
function Editor({ id = 1, title = "Morning" }: { id?: number; title?: string }) {
  const { controls, discard } = useWatchlistDraft({
    open: true,
    watchlistId: id,
    editor: "reports",
    getDraft: () => ({ title }),
    restore
  })
  return <>{controls}<button onClick={discard}>Submit</button></>
}

const save = async () => fireEvent.click(await screen.findByText("Save draft in this tab"))
beforeEach(() => {
  restore.mockReset()
  resolveOwner.mockResolvedValue({ ownerId: "owner-1" })
})
afterEach(() => {
  cleanup()
  sessionStorage.clear()
  vi.restoreAllMocks()
})

it("requires opt-in and explicit resume and clears a successful submission", async () => {
  const first = render(<Editor />)
  expect(sessionStorage.length).toBe(0)
  await save()
  first.unmount()
  render(<Editor />)
  const resume = await screen.findByText("Resume draft")
  expect(restore).not.toHaveBeenCalled()
  fireEvent.click(resume)
  expect(restore).toHaveBeenCalledWith({ title: "Morning" })
  fireEvent.click(screen.getByText("Submit"))
  expect(sessionStorage.length).toBe(0)
})

it("keeps drafts private across account and watchlist changes", async () => {
  const view = render(<Editor />)
  await save()
  view.rerender(<Editor id={2} />)
  expect(screen.queryByText("Resume draft")).toBeNull()
  view.unmount()
  resolveOwner.mockResolvedValue({ ownerId: "owner-2" })
  render(<Editor />)
  await screen.findByText("Save draft in this tab")
  expect(screen.queryByText("Resume draft")).toBeNull()
})

it("never offers storage without a known owner", async () => {
  resolveOwner.mockResolvedValue(null)
  render(<Editor />)
  await screen.findByText(/Draft storage unavailable/)
  expect(screen.queryByText("Save draft in this tab")).toBeNull()
})

it("refuses credentials and reports storage failures", async () => {
  const view = render(<Editor title="https://user:pass@example.com" />)
  await save()
  expect(sessionStorage.length).toBe(0)
  view.rerender(<Editor />)
  const write = vi.spyOn(Object.getPrototypeOf(window.sessionStorage) as Storage, "setItem").mockImplementation(() => { throw new Error("Quota") })
  await save()
  expect(write).toHaveBeenCalledOnce()
  expect(sessionStorage.length).toBe(0)
  expect(screen.getByText(/Draft storage unavailable/)).toBeInTheDocument()
})

it("checks expiry at resume and supports explicit discard", async () => {
  render(<Editor />)
  await save()
  fireEvent.click(screen.getByText("Discard draft"))
  expect(sessionStorage.length).toBe(0)
  await save()
  vi.spyOn(Date, "now").mockReturnValue(Date.now() + 86_400_000)
  fireEvent.click(screen.getByText("Resume draft"))
  expect(restore).not.toHaveBeenCalled()
  await waitFor(() => expect(sessionStorage.length).toBe(0))
})

it("removes corrupt snapshots and rejects invalid editor data", async () => {
  const view = render(<Editor />)
  await save()
  const key = sessionStorage.key(0)!
  sessionStorage.setItem(key, "{")
  view.unmount()
  render(<Editor />)
  await screen.findByText("Save draft in this tab")
  expect(sessionStorage.getItem(key)).toBeNull()
  await save()
  restore.mockReturnValueOnce(false)
  fireEvent.click(screen.getByText("Resume draft"))
  expect(sessionStorage.getItem(key)).toBeNull()
  expect(screen.getByText(/no longer valid/)).toBeInTheDocument()
})

it.each(["token=abc", "https://example.org/feed?X-Amz-Signature=signed", "Bearer abc"])(
  "never persists credential-shaped text %s",
  async (title) => {
    render(<Editor title={title} />)
    await save()
    expect(sessionStorage.length).toBe(0)
  }
)
