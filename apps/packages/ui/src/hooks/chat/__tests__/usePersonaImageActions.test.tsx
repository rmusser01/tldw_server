import "./native-plasmo-storage-fixture"

import { Storage } from "@plasmohq/storage"
import { useStorage } from "@plasmohq/storage/hook"
import { act, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"

import { usePersonaImageActions } from "../usePersonaImageActions"

afterEach(() => window.localStorage.clear())

it("publishes acknowledged writes to existing Plasmo preference readers", async () => {
  const storage = new Storage()
  const previous = "data:image/png;base64,b2xk"
  const uploaded = "data:image/png;base64,aW1hZ2U="
  await storage.set("chatUserPersonaImage", previous)
  await storage.set("chatShowCharacterPortraits", false)
  const notification = { error: vi.fn(), success: vi.fn(), warning: vi.fn() }
  const translate = (_key: string, { defaultValue }: { defaultValue: string }) => defaultValue

  function Picker() {
    const { handlePersonaImageFile, removePersonaImage } = usePersonaImageActions(
      translate,
      notification,
      "sidepanel:characterSelect"
    )
    const [messageImage] = useStorage("chatUserPersonaImage", "")
    const [portraitVisible] = useStorage("chatShowCharacterPortraits", true)

    return (
      <>
        <input type="file" aria-label="Persona image" onChange={handlePersonaImageFile} />
        <button type="button" onClick={removePersonaImage}>Remove your image</button>
        <output data-testid="message-image">{messageImage}</output>
        <output data-testid="portrait-visibility">{String(portraitVisible)}</output>
      </>
    )
  }

  render(<Picker />)
  await waitFor(() => expect(screen.getByTestId("message-image")).toHaveTextContent(previous))
  fireEvent.change(screen.getByLabelText("Persona image"), {
    target: { files: [new File(["image"], "persona.png", { type: "image/png" })] }
  })
  await waitFor(() => expect(screen.getByTestId("message-image")).toHaveTextContent(uploaded))
  await waitFor(() => expect(screen.getByTestId("portrait-visibility")).toHaveTextContent("true"))
  expect(await storage.get("chatUserPersonaImage")).toBe(uploaded)

  await act(async () => {
    fireEvent.click(screen.getByRole("button", { name: "Remove your image" }))
  })
  await waitFor(() => expect(screen.getByTestId("message-image")).toBeEmptyDOMElement())
  expect(await storage.get("chatUserPersonaImage")).toBe("")
  expect(notification.success.mock.calls).toEqual([
    [{ message: "Persona image updated" }],
    [{ message: "Persona image removed" }]
  ])
  expect(notification.error).not.toHaveBeenCalled()
})
