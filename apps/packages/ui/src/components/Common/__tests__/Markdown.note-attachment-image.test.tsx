import React from "react"
import { render, screen, waitFor } from "@testing-library/react"
import { beforeEach, describe, expect, it, vi } from "vitest"

const acquire = vi.hoisted(() => vi.fn())
const release = vi.hoisted(() => vi.fn())

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (_key: string, defaultValue: unknown) =>
    React.useState(defaultValue)
}))

vi.mock("@/services/note-attachment-images", async (importOriginal) => {
  const actual = await importOriginal<typeof import("@/services/note-attachment-images")>()
  return {
    ...actual,
    acquireNoteAttachmentObjectUrl: acquire,
    releaseNoteAttachmentObjectUrl: release
  }
})

import Markdown from "../Markdown"

describe("Markdown note attachment images", () => {
  beforeEach(() => {
    acquire.mockReset()
    release.mockReset()
  })

  it("renders note attachment images via authenticated object URLs", async () => {
    acquire.mockResolvedValue("blob:note-1")

    const { unmount } = render(
      <Markdown message="![shot](/api/v1/notes/22/attachments/shot.png)" />
    )

    expect(await screen.findByRole("img", { name: "shot" })).toHaveAttribute("src", "blob:note-1")
    expect(acquire).toHaveBeenCalledWith("/api/v1/notes/22/attachments/shot.png")

    unmount()

    expect(release).toHaveBeenCalledWith("/api/v1/notes/22/attachments/shot.png")
  })

  it("shows alt text when the attachment cannot be loaded", async () => {
    acquire.mockRejectedValue(new Error("404"))

    render(<Markdown message="![shot](/api/v1/notes/22/attachments/shot.png)" />)

    await waitFor(() => {
      expect(screen.getByText("Image unavailable: shot")).toHaveClass("text-caption", "[overflow-wrap:anywhere]")
    })
  })

  it("does not fetch non-attachment relative paths", () => {
    render(<Markdown message="![x](/api/v1/users/me)" />)

    expect(acquire).not.toHaveBeenCalled()
    expect(screen.getByRole("img", { name: "x" })).toHaveAttribute("src", "/api/v1/users/me")
  })
})
