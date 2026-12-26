// @vitest-environment jsdom
import React from "react"
import i18next from "i18next"
import { I18nextProvider } from "react-i18next"
import sidepanel from "@/assets/locale/en/sidepanel.json"
import { LiveAnnouncer } from "@/components/a11y/LiveAnnouncer"
import { fireEvent, screen, waitFor } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { mountReady } from "./form.test-harness"
import { tldwClient } from "@/services/tldw/TldwApiClient"

it.each(["casual", "pro"] as const)("explains a rejected attachment check beside the %s side-panel composer", async (mode) => {
  const fixture = await mountReady({ mode })
  try {
    vi.spyOn(tldwClient, "preflightDocumentUpload").mockRejectedValueOnce({
      status: 403,
      message: "internal failure"
    })

    fireEvent.change(screen.getByLabelText("Attach document", { selector: 'input[type="file"]' }), {
      target: { files: [new File(["notes"], "notes.txt", { type: "text/plain" })] }
    })

    expect(await screen.findByText(
      "Could not check this attachment. Your account does not have permission for this action."
    )).toBeVisible()
    expect(screen.queryByText("internal failure")).not.toBeInTheDocument()
  } finally {
    await fixture.cleanup()
  }
})

it("announces rejected and accepted image choices once each", async () => {
  const i18n = i18next.createInstance()
  await i18n.init({ lng: "en", resources: { en: { sidepanel } } })
  const fixture = await mountReady({
    wrapper: ({ children }) => (
      <I18nextProvider i18n={i18n}><LiveAnnouncer>{children}</LiveAnnouncer></I18nextProvider>
    )
  })
  try {
    const input = screen.getByLabelText("Attach image", { selector: 'input[type="file"]' })
    const choose = (name: string, type: string) =>
      fireEvent.change(input, { target: { files: [new File(["data"], name, { type })] } })
    const errors = screen.getByTestId("live-announcer-assertive")
    choose("report.txt", "text/plain")
    choose("archive.zip", "application/zip")
    await waitFor(() => expect(errors.children).toHaveLength(2))
    expect(Array.from(errors.children, node => node.textContent)).toEqual([
      "Please select an image file", "Please select an image file"
    ])
    const decode = vi.fn().mockRejectedValueOnce(new Error("invalid data")).mockResolvedValue(undefined)
    vi.stubGlobal("Image", class { src = ""; decode = decode })
    choose("broken.png", "image/png")
    await waitFor(() => expect(errors.children).toHaveLength(3))
    expect(errors.lastChild).toHaveTextContent("This image could not be opened.")
    choose("chart.png", "image/png")
    const polite = screen.getByTestId("live-announcer-polite")
    await waitFor(() => expect(polite).toHaveTextContent("Image added: chart.png"))
    expect(polite.children).toHaveLength(1)
  } finally {
    await fixture.cleanup()
  }
})
