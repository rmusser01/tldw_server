import { act, renderHook } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { useWorldBookImportExport } from "../hooks/useWorldBookImportExport"

const book = (name: string) => JSON.stringify({
  world_book: { name }, entries: [{ keywords: ["port"], content: "Ships" }]
})

it("clears the old payload during reads and discards reads after replacement or cancellation", async () => {
  const { result } = renderHook(() => useWorldBookImportExport({
    data: [], qc: { invalidateQueries: vi.fn() }, selectedWorldBookKeys: [],
    notification: { success: vi.fn(), error: vi.fn() }
  }))
  const upload = (name: string, text: () => Promise<string>) =>
    result.current.handleImportUpload({ name, type: "application/json", text } as File)
  await act(async () => { await upload("first.json", async () => book("First")) })
  expect(result.current.importPayload.world_book.name).toBe("First")

  let release!: (value: string) => void
  const pending = new Promise<string>((resolve) => { release = resolve })
  let read!: Promise<boolean>
  act(() => { read = upload("slow.json", () => pending) })
  expect(result.current.importPayload).toBeNull()
  await act(async () => { await upload("latest.json", async () => book("Latest")) })
  await act(async () => { release(book("Stale")); await read })
  expect(result.current.importPreview?.name).toBe("Latest")

  let fail!: (error: Error) => void
  const failing = new Promise<string>((_resolve, reject) => { fail = reject })
  act(() => { read = upload("cancelled.json", () => failing) })
  act(() => { result.current.closeImportModal(); result.current.openImportModal() })
  await act(async () => { fail(new Error("late failure")); await read })
  expect(result.current.importError).toBeNull()
  expect(result.current.importPreview).toBeNull()
})
