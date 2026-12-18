import { it, expect } from "vitest"
import {
  readSavedChatFiles,
  supportsSavedChatDownloads,
  verifySavedChatFile,
  verifySavedChatImages,
  fullyDescribedImages
} from "@/services/saved-chat-files"
import { mapServerChatMessagesToPlaygroundMessages } from "@/hooks/chat/useServerChatLoader"

it("requires a GET operation for saved Chat originals on the connected server", () => {
  const path =
    "/api/v1/chats/{chat_id}/messages/{message_id}/attachments/{position}"
  expect(supportsSavedChatDownloads(null)).toBe(false)
  expect(supportsSavedChatDownloads({ paths: {} })).toBe(false)
  const postOnly = { paths: { [path]: { post: {} } } }
  expect(supportsSavedChatDownloads(postOnly)).toBe(false)
  expect(supportsSavedChatDownloads({ paths: { [path]: { get: {} } } })).toBe(
    true
  )
})

const file = {
  position: 0,
  display_name: "original.txt",
  mime_type: "text/plain",
  size_bytes: 2,
  sha256: "8f434346648f6b96df89dda901c5176b10a6d83961dd3c1ac88b59b2dc327aa4"
}
it("preserves ordered original descriptors from saved history and rejects incomplete manifests", () => {
  expect(readSavedChatFiles([file])).toEqual([file])
  expect(() => readSavedChatFiles([{ ...file, position: 1 }])).toThrow()
  expect(() =>
    readSavedChatFiles([{ ...file, display_name: "../run" }])
  ).toThrow()
  const mapped = mapServerChatMessagesToPlaygroundMessages({
    serverMessages: [
      {
        id: "saved",
        role: "user",
        content: "",
        created_at: "",
        attachments: [file]
      }
    ],
    assistantName: "Helper",
    characterId: null,
    fileOwnerKey: "owner"
  })
  expect(mapped[0].savedChatFiles).toEqual({ ownerKey: "owner", files: [file] })
})
it("verifies exact bytes before download", async () => {
  await expect(
    verifySavedChatFile(file, new TextEncoder().encode("hi").buffer)
  ).resolves.toBeUndefined()
  await expect(
    verifySavedChatFile(file, new TextEncoder().encode("ho").buffer)
  ).rejects.toThrow(/digest/)
  await expect(verifySavedChatFile(file, new ArrayBuffer(1))).rejects.toThrow(
    /size/
  )
})
it("accepts multiple display images only when all inline images match their original sizes and MIME", () => {
  const i = { ...file, mime_type: "image/png", size_bytes: 2 }
  const images = ["data:image/png;base64,aGk=", "data:image/png;base64,aGk="]
  expect(
    fullyDescribedImages({ images, attachments: [i, { ...i, position: 1 }] })
  ).toBe(true)
  expect(fullyDescribedImages({ images, attachments: [i] })).toBe(false)
  expect(
    fullyDescribedImages({
      images: [images[0], "data:image/jpeg;base64,aGk="],
      attachments: [i, { ...i, position: 1 }]
    })
  ).toBe(false)
})

it("sends file-only originals only through explicit native admission", async () => {
  const { nativeHistoryMessagePayload } =
    await import("@/services/chat-history-selection")
  const row = {
    id: "m",
    name: "You",
    history_id: "h",
    role: "user",
    content: "",
    createdAt: 0
  }
  expect(() => nativeHistoryMessagePayload(row)).toThrow()
  const originals = [
    {
      display_name: "example.txt",
      mime_type: "text/plain",
      data_base64: "aGk="
    }
  ]
  expect(nativeHistoryMessagePayload(row, undefined, originals)).toEqual({
    id: "m",
    role: "user",
    attachments: originals
  })
  expect(() =>
    nativeHistoryMessagePayload(
      { ...row, role: "assistant" },
      undefined,
      originals
    )
  ).toThrow()
})

it("rejects substituted inline images even with the same MIME and size", async () => {
  const image = { ...file, mime_type: "image/png" }
  await expect(
    verifySavedChatImages({
      images: ["data:image/png;base64,aG8="],
      attachments: [image]
    })
  ).rejects.toThrow(/digest/)
})
