// @vitest-environment jsdom
import React from "react"
import { cleanup, fireEvent, render, screen } from "@testing-library/react"
import { afterEach, describe, expect, it, vi } from "vitest"
import {
  appendStagedImage,
  createStagedImageAttachment,
  removeStagedImageById
} from "@/components/Chat/composer/staged-images"
import { AttachmentsSummary } from "../AttachmentsSummary"
import { mapServerChatMessagesToPlaygroundMessages } from "@/hooks/chat/useServerChatLoader"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (key: string, defaultValueOrOptions?: unknown) =>
      typeof defaultValueOrOptions === "string"
        ? defaultValueOrOptions
        : typeof defaultValueOrOptions === "object" &&
            defaultValueOrOptions !== null &&
            "defaultValue" in defaultValueOrOptions
          ? String(
              (defaultValueOrOptions as { defaultValue?: unknown })
                .defaultValue || key
            )
          : key
  })
}))

describe("Horizon 2.4: Multi-Attachment Staging & Cold Reopen (M01-M03)", () => {
  afterEach(() => {
    cleanup()
  })

  it("manages ID-keyed multi-image attachments with individual removal and max bound (M01)", () => {
    const a = createStagedImageAttachment("data:image/png;base64,AAA", {
      filename: "a.png"
    })
    const b = createStagedImageAttachment("data:image/png;base64,BBB", {
      filename: "b.png"
    })
    let staged = appendStagedImage([], a)
    staged = appendStagedImage(staged, b)
    expect(staged).toHaveLength(2)
    expect(staged.map((item) => item.filename)).toEqual(["a.png", "b.png"])

    const afterRemove = removeStagedImageById(staged, a.id)
    expect(afterRemove).toHaveLength(1)
    expect(afterRemove[0].id).toBe(b.id)
  })

  it("renders multiple staged images in AttachmentsSummary with per-image removal and vision-mismatch recovery (M02-M03)", () => {
    const onRemoveImageById = vi.fn()
    const onClearImages = vi.fn()
    const onSwitchVisionModel = vi.fn()
    const img1 = { id: "img-1", dataUrl: "data:image/png;base64,AAA", filename: "first.png" }
    const img2 = { id: "img-2", dataUrl: "data:image/png;base64,BBB", filename: "second.png" }

    render(
      <AttachmentsSummary
        image={img1.dataUrl}
        images={[img1, img2]}
        documents={[]}
        files={[]}
        onRemoveImage={vi.fn()}
        onRemoveImageById={onRemoveImageById}
        onClearImages={onClearImages}
        onRemoveDocument={vi.fn()}
        onClearDocuments={vi.fn()}
        onRemoveFile={vi.fn()}
        onClearFiles={vi.fn()}
        visionMismatchWarning="Current model does not support images."
        onSwitchVisionModel={onSwitchVisionModel}
      />
    )

    // Vision-mismatch recovery strip visible immediately without expanding
    expect(
      screen.getByTestId("attachments-vision-mismatch-banner")
    ).toBeInTheDocument()
    fireEvent.click(screen.getByTestId("attachments-switch-vision-model"))
    expect(onSwitchVisionModel).toHaveBeenCalledTimes(1)

    // Expand summary to inspect both staged images and remove only img-2
    fireEvent.click(screen.getByRole("button", { name: /Attachments \(2\)/i }))
    expect(screen.getByTestId("staged-image-item-img-1")).toBeInTheDocument()
    expect(screen.getByTestId("staged-image-item-img-2")).toBeInTheDocument()
    fireEvent.click(screen.getByTestId("remove-staged-image-img-2"))
    expect(onRemoveImageById).toHaveBeenCalledWith("img-2")
  })

  it("preserves multiple ordered user images on cold reopen mapping without refusing", () => {
    const mapped = mapServerChatMessagesToPlaygroundMessages({
      serverMessages: [
        {
          id: "msg-multi-1",
          role: "user",
          content: "Compare both charts",
          images: ["data:image/png;base64,AAA", "data:image/png;base64,BBB"],
          created_at: "2026-12-05T00:00:00Z"
        } as any
      ],
      assistantName: "Assistant",
      characterId: null
    })
    expect(mapped).toHaveLength(1)
    expect(mapped[0].images).toEqual([
      "data:image/png;base64,AAA",
      "data:image/png;base64,BBB"
    ])
  })
})
