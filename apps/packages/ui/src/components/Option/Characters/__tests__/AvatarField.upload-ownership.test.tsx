import React from "react"
import { Button, Form, message } from "antd"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import { AvatarField, extractAvatarValues, type AvatarFieldValue } from "../AvatarField"

const png =
  "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAQAAAC1HAwCAAAAC0lEQVR42mNk+A8AAQUBAScY42YAAAAASUVORK5CYII="
const dataUrl = "data:image/png;base64," + png
const savedAvatar: AvatarFieldValue = { mode: "upload", base64: png }

function Editor({
  initialAvatar = { mode: "upload" },
  onChange,
  onSave
}: {
  initialAvatar?: AvatarFieldValue
  onChange?: () => void
  onSave?: (value: ReturnType<typeof extractAvatarValues>) => void
}) {
  const [form] = Form.useForm()
  return (
    <Form
      form={form}
      initialValues={{ avatar: initialAvatar }}
      onValuesChange={onChange}
      onFinish={({ avatar }) => onSave?.(extractAvatarValues(avatar))}
    >
      <Form.Item name="avatar">
        <AvatarField />
      </Form.Item>
      <Button htmlType="submit">Save</Button>
      <Button onClick={() => form.resetFields()}>Reset editor</Button>
      <Button
        onClick={() =>
          form.setFieldValue("avatar", { mode: "url", url: "https://example.org/other.png" })
        }
      >
        Load another character
      </Button>
    </Form>
  )
}

function delayReads() {
  const readers: FileReader[] = []
  vi.spyOn(FileReader.prototype, "readAsDataURL").mockImplementation(function (this: FileReader) {
    readers.push(this)
  })
  return async (container: HTMLElement) => {
    const index = readers.length
    const input = container.querySelector<HTMLInputElement>('input[type="file"]')!
    fireEvent.change(input, {
      target: { files: [new File(["png"], "avatar.png", { type: "image/png" })] }
    })
    await waitFor(() => expect(readers).toHaveLength(index + 1))
    return readers[index]
  }
}

async function finish(reader: FileReader, event: "load" | "error" = "load", result = dataUrl) {
  await act(async () => {
    Object.defineProperty(reader, "result", { configurable: true, value: result })
    reader.dispatchEvent(new ProgressEvent(event))
  })
}

afterEach(() => {
  vi.restoreAllMocks()
})

describe("character avatar upload ownership", () => {
  it("reads a valid PNG and submits its original bytes from the active editor", async () => {
    const onSave = vi.fn()
    const { container } = render(<Editor onSave={onSave} />)
    const bytes = Uint8Array.from(atob(png), (character) => character.charCodeAt(0))
    fireEvent.change(container.querySelector('input[type="file"]')!, {
      target: { files: [new File([bytes], "avatar.png", { type: "image/png" })] }
    })
    expect(await screen.findByAltText("Avatar preview")).toHaveAttribute("src", dataUrl)
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    await waitFor(() =>
      expect(onSave).toHaveBeenCalledWith({ image_base64: png, avatar_url: undefined })
    )
  })

  it("saves the selected URL after clearing a stored preview and replacing its pending upload", async () => {
    const start = delayReads()
    const onSave = vi.fn()
    const { container } = render(<Editor initialAvatar={savedAvatar} onSave={onSave} />)
    expect(screen.getByAltText("Avatar preview")).toHaveAttribute("src", dataUrl)
    fireEvent.click(screen.getByRole("button", { name: "Clear" }))
    const pending = await start(container)
    fireEvent.click(screen.getByRole("radio", { name: "URL" }))
    const url = "https://example.org/selected.png"
    fireEvent.change(screen.getByRole("textbox"), { target: { value: url } })
    await finish(pending)
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    await waitFor(() =>
      expect(onSave).toHaveBeenCalledWith({ avatar_url: url, image_base64: undefined })
    )
  })

  it.each(["load", "error"] as const)(
    "ignores a late %s after closing and lets the reopened editor save a fresh upload",
    async (event) => {
      const start = delayReads()
      const changes = vi.fn()
      const error = vi.spyOn(message, "error")
      const first = render(<Editor onChange={changes} />)
      const oldRead = await start(first.container)
      first.unmount()
      const onSave = vi.fn()
      const current = render(<Editor onSave={onSave} />)
      const currentRead = await start(current.container)
      await finish(oldRead, event)
      expect(changes).not.toHaveBeenCalled()
      expect(error).not.toHaveBeenCalled()
      expect(current.container.querySelector('input[type="file"]')).toBeDisabled()
      await finish(currentRead)
      fireEvent.click(screen.getByRole("button", { name: "Save" }))
      await waitFor(() =>
        expect(onSave).toHaveBeenCalledWith({ image_base64: png, avatar_url: undefined })
      )
    }
  )

  it("preserves an externally selected character's avatar when its predecessor finishes reading", async () => {
    const start = delayReads()
    const onSave = vi.fn()
    const { container } = render(<Editor onSave={onSave} />)
    const oldRead = await start(container)
    fireEvent.click(screen.getByRole("button", { name: "Load another character" }))
    await finish(oldRead)
    fireEvent.click(screen.getByRole("button", { name: "Save" }))
    await waitFor(() =>
      expect(onSave).toHaveBeenCalledWith({
        avatar_url: "https://example.org/other.png",
        image_base64: undefined
      })
    )
  })

  it("keeps a new read busy after a form reset and still validates its image signature", async () => {
    const start = delayReads()
    const error = vi.spyOn(message, "error")
    const { container } = render(<Editor />)
    const first = await start(container)
    fireEvent.click(screen.getByRole("button", { name: "Reset editor" }))
    const second = await start(container)
    await finish(first, "error")
    expect(error).not.toHaveBeenCalled()
    expect(container.querySelector('input[type="file"]')).toBeDisabled()
    await finish(second, "load", "data:image/png;base64,bm90IGFuIGltYWdl")
    expect(error).toHaveBeenCalledTimes(1)
    expect(container.querySelector('input[type="file"]')).toBeEnabled()
  })
})
