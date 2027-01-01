import type React from "react"
import { act, renderHook, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import { usePlaygroundAttachments } from "../usePlaygroundAttachments"

describe("usePlaygroundAttachments", () => {
  const handleFileUpload = vi.fn<(...args: [File]) => Promise<void>>()
  const notifyImageAttachmentDisabled = vi.fn()
  const setFieldValue = vi.fn()

  const createEvent = (
    file: File,
    value = `C:\\fakepath\\${file.name}`
  ): React.ChangeEvent<HTMLInputElement> =>
    ({
      target: {
        files: [file],
        value
      }
    }) as unknown as React.ChangeEvent<HTMLInputElement>

  beforeEach(() => {
    vi.stubGlobal("Image", class { src = ""; decode = () => Promise.resolve() })
    handleFileUpload.mockReset()
    handleFileUpload.mockResolvedValue(undefined)
    notifyImageAttachmentDisabled.mockReset()
    setFieldValue.mockReset()
  })

  afterEach(() => vi.unstubAllGlobals())

  const file = (name: string, type: string) => new File([name], name, { type })
  const runDrop = async (files: File[], hasImage = false, chatMode = "chat") => {
    const report = vi.fn()
    const upload = vi.fn(async (document: File) => document.name === "large.txt" ? undefined : document)
    renderHook(() => {
      const attachments = usePlaygroundAttachments({
        captureImageOwnership: () => () => true, chatMode, setFieldValue,
        handleFileUpload: upload, notifyImageAttachmentDisabled
      })
      attachments.useDroppedFiles(files, { hasImage: () => hasImage, onComplete: report })
    })
    await waitFor(() => expect(report).toHaveBeenCalledOnce())
    return { result: report.mock.calls[0][0], upload }
  }

  it("attaches one decoded image and eligible documents and names every omission", async () => {
    const files = [file("first.png", "application/octet-stream"), file("second.png", "image/png"),
      file("notes.txt", "text/plain"), file("bad.zip", "application/zip"),
      file("large.txt", "text/plain"), file("sixth.pdf", "application/pdf")]
    const { result, upload } = await runDrop(files)
    expect(setFieldValue.mock.calls).toEqual([
      ["image", expect.stringMatching(/^data:image\/png;base64,/)], ["imageFilename", "first.png"]
    ])
    expect(upload.mock.calls.map(([item]) => item.name)).toEqual(["notes.txt", "large.txt"])
    expect(result).toEqual({ attached: ["first.png", "notes.txt"], extraImages: ["second.png"],
      rejected: ["bad.zip", "large.txt"], overLimit: ["sixth.pdf"] })
  })

  it("keeps a previously selected image while attaching another document", async () => {
    const { result } = await runDrop([file("dropped.png", "image/png"), file("notes.txt", "text/plain")], true)
    expect(setFieldValue).not.toHaveBeenCalled()
    expect(result).toMatchObject({ attached: ["notes.txt"], extraImages: ["dropped.png"] })
  })

  it.each([false, true])("reports RAG-blocked images and accepts documents with an existing image set to %s", async (hasImage) => {
    const { result } = await runDrop([file("photo.png", "image/png"), file("notes.txt", "text/plain")], hasImage, "rag")
    expect(notifyImageAttachmentDisabled).toHaveBeenCalledOnce()
    expect(result).toMatchObject({ attached: ["notes.txt"], rejected: ["photo.png"] })
  })

  it("lets the next valid image use the open slot when decoding the first one fails", async () => {
    let decodes = 0
    vi.stubGlobal("Image", class {
      src = ""
      decode = () => ++decodes === 1 ? Promise.reject(new Error("corrupt")) : Promise.resolve()
    })
    const { result } = await runDrop([file("bad.png", "image/png"), file("good.png", "image/png")])
    expect(result).toMatchObject({ attached: ["good.png"], rejected: ["bad.png"], extraImages: [] })
    expect(setFieldValue).toHaveBeenCalledWith("imageFilename", "good.png")
  })

  it("shows the image error without accepting a corrupt file", async () => {
    vi.stubGlobal(
      "Image",
      class {
        src = ""
        decode = () => Promise.reject(new Error("Invalid image"))
      }
    )
    const notifyImageReadError = vi.fn()
    const { result } = renderHook(() =>
      usePlaygroundAttachments({
        chatMode: "chat",
        setFieldValue,
        handleFileUpload,
        notifyImageAttachmentDisabled,
        notifyImageReadError,
        captureImageOwnership: () => () => true
      })
    )
    const event = createEvent(
      new File(["invalid"], "broken.png", { type: "image/png" })
    )
    await act(async () => result.current.onFileInputChange(event))
    expect(notifyImageReadError).toHaveBeenCalledTimes(1)
    expect(setFieldValue).not.toHaveBeenCalled()
    expect(event.target.value).toBe("")
  })

  it("keeps the selected filename with successfully read image bytes", async () => {
    const file = new File(["png"], "diagram.png", { type: "image/png" })
    const event = createEvent(file)
    const { result } = renderHook(() =>
      usePlaygroundAttachments({
        captureImageOwnership: () => () => true,
        chatMode: "chat",
        setFieldValue,
        handleFileUpload,
        notifyImageAttachmentDisabled
      })
    )
    await act(async () => result.current.onFileInputChange(event))
    expect(setFieldValue).toHaveBeenCalledWith(
      "image",
      expect.stringMatching(/^data:image\/png;base64,/)
    )
    expect(setFieldValue).toHaveBeenCalledWith("imageFilename", "diagram.png")
    expect(event.target.value).toBe("")
  })

  it("clears the native input value after a document upload", async () => {
    const file = new File(["notes"], "notes.txt", { type: "text/plain" })
    const event = createEvent(file)
    const { result } = renderHook(() =>
      usePlaygroundAttachments({
        captureImageOwnership: () => () => true,
        chatMode: "chat",
        setFieldValue,
        handleFileUpload,
        notifyImageAttachmentDisabled
      })
    )

    await act(async () => {
      await result.current.onFileInputChange(event)
    })

    expect(handleFileUpload).toHaveBeenCalledTimes(1)
    expect(handleFileUpload).toHaveBeenCalledWith(file)
    expect(event.target.value).toBe("")
  })

  it("clears the native input value when RAG mode rejects an image attachment", async () => {
    const file = new File(["png"], "diagram.png", { type: "image/png" })
    const event = createEvent(file)
    const { result } = renderHook(() =>
      usePlaygroundAttachments({
        captureImageOwnership: () => () => true,
        chatMode: "rag",
        setFieldValue,
        handleFileUpload,
        notifyImageAttachmentDisabled
      })
    )

    await act(async () => {
      await result.current.onFileInputChange(event)
    })

    expect(notifyImageAttachmentDisabled).toHaveBeenCalledTimes(1)
    expect(handleFileUpload).not.toHaveBeenCalled()
    expect(setFieldValue).not.toHaveBeenCalled()
    expect(event.target.value).toBe("")
  })
})
