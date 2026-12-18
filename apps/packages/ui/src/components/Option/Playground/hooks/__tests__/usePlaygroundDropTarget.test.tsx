import React from "react"
import i18next from "i18next"
import { act, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, expect, it, vi } from "vitest"
import en from "@/assets/locale/en/playground.json"
import { useSimpleForm } from "@/hooks/useSimpleForm"
import { usePlaygroundAttachments } from "../usePlaygroundAttachments"
import { usePlaygroundDropTarget } from "../usePlaygroundDropTarget"

const translations = i18next.createInstance()
void translations.init({ lng: "en", ns: ["playground", "common"], defaultNS: "playground", resources: { en: { playground: en } }, initImmediate: false })
const file = (name: string, type: string) => new File([name], name, { type })

function Composer({ owner }: { owner: string }) {
  const target = usePlaygroundDropTarget(translations.getFixedT("en", ["playground", "common"]))
  const form = useSimpleForm({ initialValues: { image: "", imageFilename: "" } })
  const currentOwner = React.useRef(owner)
  React.useLayoutEffect(() => { currentOwner.current = owner }, [owner])
  const capture = () => () => currentOwner.current === owner
  const attachments = usePlaygroundAttachments({
    chatMode: "normal", captureImageOwnership: capture,
    setFieldValue: form.setFieldValue, handleFileUpload: async document => document,
    notifyImageAttachmentDisabled: vi.fn()
  })
  const pending = attachments.useDroppedFiles(target.droppedFiles, {
    hasImage: () => Boolean(form.getValues().image), captureOwner: capture, onComplete: target.onDropComplete
  })
  return <main {...target.dropHandlers}>
    <p role="status">{target.dropFeedback?.message}</p>
    <button disabled={pending}>Send</button>
    {form.values.image && <img alt={form.values.imageFilename} src={form.values.image}/>}
  </main>
}

afterEach(() => vi.unstubAllGlobals())

it("reports actual accepted files and every omitted filename from the chat surface", async () => {
  const decode = vi.fn().mockResolvedValue(undefined)
  vi.stubGlobal("Image", class { src = ""; decode = decode })
  render(<React.StrictMode><Composer owner="one" /></React.StrictMode>)
  fireEvent.drop(screen.getByRole("main"), { dataTransfer: { files: [
    file("first.png", "image/png"), file("second.png", "image/png"), file("notes.txt", "text/plain"),
    file("table.csv", "text/csv"), file("optional.md", "text/markdown"), file("sixth.txt", "text/plain")
  ] } })
  expect(screen.getByRole("button", { name: "Send" })).toBeDisabled()
  expect(screen.getByRole("status")).toHaveTextContent("Preparing dropped files")
  await screen.findByText(/Attached 4 files.*Send second.png separately.*Drop sixth.txt separately/)
  expect(screen.getByRole("img")).toHaveAccessibleName("first.png")
  expect(screen.getByRole("button", { name: "Send" })).toBeEnabled()
  expect(decode).toHaveBeenCalledTimes(1)
})

it("keeps a second drop and a retired account from changing an outstanding drop", async () => {
  let release!: () => void
  const gate = new Promise<void>(resolve => { release = resolve })
  let started!: () => void
  const decoding = new Promise<void>(resolve => { started = resolve })
  vi.stubGlobal("Image", class { src = ""; decode = () => { started(); return gate } })
  const { rerender } = render(<Composer owner="one" />)
  const drop = (name: string) => fireEvent.drop(screen.getByRole("main"), {
    dataTransfer: { files: [file(name, "image/png")] }
  })
  drop("private.png")
  await act(async () => decoding)
  drop("next.png")
  expect(screen.getByRole("status")).toHaveTextContent("try next.png again")
  rerender(<Composer owner="two" />)
  expect(screen.getByRole("button", { name: "Send" })).toBeEnabled()
  fireEvent.drop(screen.getByRole("main"), { dataTransfer: { files: [file("current.txt", "text/plain")] } })
  await screen.findByText("Attached current.txt.")
  await act(async () => { release(); await gate })
  expect(screen.queryByRole("img")).toBeNull()
  expect(screen.getByRole("status")).toHaveTextContent("Attached current.txt.")
  expect(screen.getByRole("button", { name: "Send" })).toBeEnabled()
})
