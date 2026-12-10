import type { ChangeEvent } from "react"
import { act, renderHook } from "@testing-library/react"
import { beforeEach, expect, it, vi } from "vitest"
import { bgRequest } from "@/services/background-proxy"
import { useNotesImport, type UseNotesImportDeps } from "../useNotesImport"

vi.mock("@/services/background-proxy", () => ({ bgRequest: vi.fn() }))

beforeEach(() => vi.mocked(bgRequest).mockReset())

const prepareImport = async () => {
  const message = { error: vi.fn(), success: vi.fn(), warning: vi.fn() }
  const refetch = vi.fn(async () => undefined)
  const { result } = renderHook(() => useNotesImport({
    isOnline: true,
    listMode: "active",
    message: message as unknown as UseNotesImportDeps["message"],
    refetch,
    t: (key, options) => options?.defaultValue ?? key
  }))
  const file = new File(["New note content"], "new-note.txt", { type: "text/plain" })
  await act(async () => {
    await result.current.handleImportInputChange({
      target: { files: [file] }
    } as unknown as ChangeEvent<HTMLInputElement>)
  })
  expect(result.current.importModalOpen).toBe(true)
  return { result, message, refetch }
}

it("reports upload size limits and keeps the import selection available", async () => {
  const { result, message, refetch } = await prepareImport()
  vi.mocked(bgRequest).mockRejectedValueOnce(
    Object.assign(new Error("payload_too_large (POST /api/v1/notes/import)"), { status: 413 })
  )

  await act(async () => { await result.current.confirmImport() })

  expect(message.error).toHaveBeenCalledWith("Could not import notes. Try again with less content.")
  expect(message.success).not.toHaveBeenCalled()
  expect(refetch).not.toHaveBeenCalled()
  expect(result.current.importModalOpen).toBe(true)
  expect(result.current.importSubmitting).toBe(false)
})

it("reports a list refresh failure after the notes have already been imported", async () => {
  const { result, message, refetch } = await prepareImport()
  vi.mocked(bgRequest).mockResolvedValueOnce({ created_count: 1 })
  refetch.mockRejectedValueOnce(
    Object.assign(new Error("server_error (GET /api/v1/notes/)"), { status: 503 })
  )

  await act(async () => { await result.current.confirmImport() })

  expect(message.success).toHaveBeenCalledWith("Imported 1 note.")
  expect(refetch).toHaveBeenCalledWith({ throwOnError: true })
  expect(message.warning).toHaveBeenCalledWith("Import finished. Reload Notes to see the latest list.")
  expect(message.error).not.toHaveBeenCalled()
  expect(result.current.importModalOpen).toBe(false)
  expect(result.current.importSubmitting).toBe(false)
})

it("keeps a cancelled refresh silent after an accepted import", async () => {
  const { result, message, refetch } = await prepareImport()
  vi.mocked(bgRequest).mockResolvedValueOnce({ created_count: 1 })
  refetch.mockRejectedValueOnce(new DOMException("The operation was aborted", "AbortError"))

  await act(async () => { await result.current.confirmImport() })

  expect(message.success).toHaveBeenCalledWith("Imported 1 note.")
  expect(message.warning).not.toHaveBeenCalled()
  expect(message.error).not.toHaveBeenCalled()
})
