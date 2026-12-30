// @vitest-environment jsdom
import { fireEvent, screen } from "@testing-library/react"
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
