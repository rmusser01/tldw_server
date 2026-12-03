// @vitest-environment jsdom
import { fireEvent, screen } from "@testing-library/react"
import { expect, it, vi } from "vitest"
import { mountReady } from "./form.test-harness"
import { tldwClient } from "@/services/tldw/TldwApiClient"

it("explains a rejected attachment check beside the side-panel composer", async () => {
  const fixture = await mountReady()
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
