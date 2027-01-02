// @vitest-environment jsdom
import React from "react"
import { cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import type { HistorySelectionController } from "@/hooks/chat/useHistorySelection"
import common from "@/assets/locale/en/common.json"
import { SavedChatFileComposer } from "../SavedChatFileComposer"
import { SavedChatFiles } from "../SavedChatFiles"

const api = vi.hoisted(() => ({
  spec: vi.fn(),
  append: vi.fn(),
  prepare: vi.fn(),
  download: vi.fn(),
  saveBlob: vi.fn()
}))
vi.mock("@/services/tldw/TldwApiClient", () => ({ tldwClient: { getOpenAPISpec: api.spec } }))
vi.mock("@/services/chat-history-selection", () => ({
  appendSelectedUser: api.append,
  finalizeHistorySelection: vi.fn(),
  prepareHistoryContext: vi.fn()
}))
vi.mock("@/hooks/chat/useHistorySelection", () => ({ useHistorySelectionContext: () => null }))
vi.mock("@/db/dexie/server-chat-mirror", () => ({ serverChatMirrorOwnerKey: () => "owner" }))
vi.mock("@/utils/download-blob", () => ({ downloadBlob: api.saveBlob }))
vi.mock("@/services/saved-chat-files", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/services/saved-chat-files")>()),
  downloadSavedChatFile: api.download,
  prepareSavedChatFiles: api.prepare
}))
vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, options: string | { defaultValue: string }) => {
      if (key.startsWith("common:requestError.")) {
        return common.requestError[key.split(".")[1] as keyof typeof common.requestError]
      }
      return typeof options === "string" ? options : options.defaultValue
    }
  })
}))

const name = "long".repeat(40) + ".txt"
const file = {
  position: 0,
  display_name: name,
  mime_type: "text/plain",
  size_bytes: 2,
  sha256: "a".repeat(64)
}
const supported = {
  paths: {
    "/api/v1/chats/{chat_id}/messages/{message_id}/attachments/{position}": { get: {} }
  }
}

function selectFile() {
  const current = vi.fn(() => true)
  const controller = {
    getCurrent: () => ({
      owner: { kind: "native", conversation_id: "chat", validate_lease: () => true },
      capture: { status: "captured" },
      view: {}
    }),
    fence: () => current,
    choose: vi.fn()
  } as unknown as HistorySelectionController
  api.spec.mockResolvedValue(supported)
  api.prepare.mockResolvedValue({ inputs: [], metadata: [file] })
  render(<SavedChatFileComposer controller={controller} chatId="chat" busy={false} />)
  fireEvent.change(screen.getByLabelText("Select original files"), {
    target: { files: [new File(["hi"], name)] }
  })
  return { save: screen.getByRole("button", { name: "Save originals to Chat" }), current }
}

afterEach(() => {
  cleanup()
  vi.resetAllMocks()
})

describe("saved Chat originals", () => {
  it("reports missing server support before preparing any files", async () => {
    const { save } = selectFile()
    api.spec.mockResolvedValue(null)
    fireEvent.click(save)
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "This server does not support saving original files in Chat."
    )
    expect(api.prepare).not.toHaveBeenCalled()
    expect(api.append).not.toHaveBeenCalled()
  })

  it("keeps files selected and reuses the message ID when a save is unconfirmed", async () => {
    const { save } = selectFile()
    api.append.mockRejectedValueOnce(new TypeError("Failed to fetch"))
    fireEvent.click(save)
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not confirm the files were saved. Check your chat history before trying again."
    )
    expect(screen.getByText(name)).toHaveClass("[overflow-wrap:anywhere]")
    fireEvent.click(save)
    expect(await screen.findByRole("status")).toHaveTextContent("Originals saved to Chat.")
    expect(api.append.mock.calls[1][2].id).toEqual(api.append.mock.calls[0][2].id)
    expect(screen.queryByRole("alert")).toBeNull()
    expect(screen.queryByText(name)).toBeNull()
  })

  it("explains failed preparation and hides internal details", async () => {
    const { save } = selectFile()
    api.prepare.mockRejectedValue(new Error("private detail /api/v1/files"))
    fireEvent.click(save)
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "Could not prepare the original files."
    )
    expect(screen.queryByText(/private detail/)).toBeNull()
    expect(api.append).not.toHaveBeenCalled()
  })

  it("stops before appending if the selection changed while reading files", async () => {
    const { save, current } = selectFile()
    api.prepare.mockImplementation(async () => {
      current.mockReturnValue(false)
      return { inputs: [], metadata: [file] }
    })
    fireEvent.click(save)
    await waitFor(() => expect(save).toBeEnabled())
    expect(api.prepare).toHaveBeenCalledOnce()
    expect(api.append).not.toHaveBeenCalled()
    expect(screen.queryByRole("alert")).toBeNull()
  })

  it("explains download errors and clears the alert on a successful retry", async () => {
    const blob = new Blob(["hi"])
    api.download
      .mockRejectedValueOnce(new Error("request_config_scope_changed"))
      .mockResolvedValueOnce(blob)
    render(
      <SavedChatFiles chatId="chat" messageId="m" supplied={{ ownerKey: "owner", files: [file] }} />
    )
    const button = screen.getByRole("button")
    fireEvent.click(button)
    expect(await screen.findByRole("alert")).toHaveTextContent(
      "The active server or account changed."
    )
    expect(api.saveBlob).not.toHaveBeenCalled()
    expect(screen.getByText(name)).toHaveClass("[overflow-wrap:anywhere]")
    fireEvent.click(button)
    await waitFor(() => expect(api.saveBlob).toHaveBeenCalledWith(blob, name))
    expect(screen.queryByRole("alert")).toBeNull()
  })
})

it("gives local file limits before sending", async () => {
  const { prepareSavedChatFiles } = await vi.importActual<
    typeof import("@/services/saved-chat-files")
  >("@/services/saved-chat-files")
  const { save } = selectFile()
  api.prepare.mockImplementation(() =>
    prepareSavedChatFiles(Array(17).fill(new File(["hi"], name)))
  )
  fireEvent.click(save)
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "Choose up to 16 files totaling 32 MiB or less."
  )
  expect(api.append).not.toHaveBeenCalled()
})

it("explains a mismatched download without saving the bytes", async () => {
  const { verifySavedChatFile } = await import("@/services/saved-chat-files")
  api.download.mockImplementation(() => verifySavedChatFile(file, new ArrayBuffer(1)))
  render(
    <SavedChatFiles chatId="chat" messageId="m" supplied={{ ownerKey: "owner", files: [file] }} />
  )
  fireEvent.click(screen.getByRole("button"))
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "The download did not match the saved file."
  )
  expect(api.saveBlob).not.toHaveBeenCalled()
})

it("uses shared permission guidance without showing the download response", async () => {
  api.download.mockRejectedValue({ status: 403, detail: "/api/v1/private" })
  render(
    <SavedChatFiles chatId="chat" messageId="m" supplied={{ ownerKey: "owner", files: [file] }} />
  )
  fireEvent.click(screen.getByRole("button"))
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "Could not download the original file. Your account does not have permission for this action."
  )
  expect(screen.queryByText(/private/)).toBeNull()
  expect(api.saveBlob).not.toHaveBeenCalled()
})

it("explains the image size limit for invalid originals", async () => {
  const { prepareSavedChatFiles } = await vi.importActual<
    typeof import("@/services/saved-chat-files")
  >("@/services/saved-chat-files")
  const { save } = selectFile()
  api.prepare.mockImplementation(() =>
    prepareSavedChatFiles([new File([], "empty.png", { type: "image/png" })])
  )
  fireEvent.click(save)
  expect(await screen.findByRole("alert")).toHaveTextContent(
    "Images must be nonempty and 5 MiB or less."
  )
  expect(api.append).not.toHaveBeenCalled()
})
