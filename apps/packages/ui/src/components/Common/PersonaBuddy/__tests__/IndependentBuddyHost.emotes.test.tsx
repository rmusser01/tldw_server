import React from "react"
import { act, cleanup, render, screen } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { IndependentBuddyHost } from "../IndependentBuddyHost"
import { useStoreMessageOption } from "@/store/option"
import { useGuideSlot } from "../guide-slot"
import {
  beginCharacterVisualTurn,
  retireCharacterVisualTurn,
  shareableCharacterStates
} from "@/services/character-visual-state"
import { chatDraftOwnerKey } from "@/utils/chat-draft-owner"

const mocks = vi.hoisted(() => ({
  listBuddies: vi.fn(),
  getBuddyAttachment: vi.fn(),
  listBuddyConversations: vi.fn(),
  fetchWithAuth: vi.fn(),
  isCurrent: vi.fn(),
  connectionOverride: {} as Record<string, string>,
  isSpeaking: false
}))

vi.mock("react-i18next", () => {
  const t = (_key: string, options: { defaultValue: string } | string) =>
    typeof options === "string" ? options : options.defaultValue
  return { useTranslation: () => ({ t, i18n: { resolvedLanguage: "en" } }) }
})
vi.mock("@/services/buddies", async (load) => ({
  ...(await load<typeof import("@/services/buddies")>()),
  ...mocks,
  listBuddyTurns: async () => ({ turns: [] }),
  listBuddyActivity: async () => ({ items: [] })
}))
vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: { fetchWithAuth: mocks.fetchWithAuth }
}))
vi.mock("@/hooks/useTTS", () => ({
  useTTS: () => ({ isSpeaking: mocks.isSpeaking, cancel: vi.fn() })
}))
vi.mock("@/hooks/useSttSettings", () => ({ useSttSettings: () => ({}) }))
vi.mock("@/hooks/useServerDictation", () => ({
  useServerDictation: () => ({ stopServerDictation: vi.fn() })
}))
vi.mock("../BuddyManagementModal", () => ({ BuddyManagementModal: () => null }))
vi.mock("@/context/demo-mode", () => ({ useSafeDemoMode: () => ({ demoEnabled: false }) }))
vi.mock("@/hooks/useConnectionState", () => ({
  useConnectionState: () => ({ isConnected: true, phase: "connected", mode: "normal" })
}))
const scope = {
  config: { serverUrl: "https://chat.test", authMode: "multi-user" as const },
  userId: "alice"
}
const ownerKey = chatDraftOwnerKey(scope)
vi.mock("@/hooks/useChatDraftOwner", () => ({
  useVerifiedChatOwner: () => ({
    ownerKey,
    requestScope: scope,
    isCurrent: mocks.isCurrent
  })
}))
vi.mock("@/hooks/useCanonicalConnectionConfig", () => ({
  useCanonicalConnectionConfig: () => ({
    config: {
      ...scope.config,
      accessToken: `e30.${btoa(JSON.stringify({ sub: "alice" }))}.sig`,
      ...mocks.connectionOverride
    },
    loading: false
  })
}))

const attachment = {
  client_slot: "default",
  version: 3,
  attachment: { buddy_id: "duck", scope_type: "conversation", scope_id: "chat" },
  target: { title: "Research", workspace_id: null }
}
const conversation = {
  id: "chat",
  title: "Research",
  assistant_kind: "character",
  assistant_id: "42"
}
const states = [
  "idle",
  "thinking",
  "speaking",
  "embarrassed",
  "grin",
  "sad_smile",
  "password",
  "broken",
  "wave"
]
const profile = {
  id: "duck",
  name: "Duck",
  display_mode: "dynamic",
  version: 5,
  optional_persona_id: null,
  optional_persona_available: false,
  attribution: {},
  manifest: {
    renderer_type: "sprite_frames",
    manifest_version: 1,
    states: Object.fromEntries(states.map((s) => [s, { animation_id: s }])),
    animations: Object.fromEntries(states.map((s) => [s, { asset_ids: [s] }])),
    fallbacks: { missing: ["grin"] }
  },
  assets: states
    .filter((s) => s !== "broken")
    .map((id) => ({
      id,
      mime_type: id === "wave" ? "image/gif" : "image/png",
      content_url: `/api/v1/buddies/duck/assets/${id}/content`,
      byte_size: 3,
      checksum_sha256: "0".repeat(64),
      width: 64,
      height: 64
    }))
}
const frame = () => screen.getByTestId("persona-visual-frame").dataset.visualState
// One-pixel PNG and two-frame APNG share the same MIME type.
const png = (encoded: string) => ({
  ok: true, data: Array.from(atob(encoded), (byte) => byte.charCodeAt(0))
})
const imageResponse = png("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR4nGP4z8DwHwAFAAH/iZk9HQAAAABJRU5ErkJggg==")
const animatedResponse = png("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAACGFjVEwAAAACAAAAAPONk3AAAAAaZmNUTAAAAAAAAAABAAAAAQAAAAAAAAAAAAEACgAAWn8w0AAAAA1JREFUeJxj+M/A8B8ABQAB/4mZPR0AAAAaZmNUTAAAAAEAAAABAAAAAQAAAAAAAAAAAAEACgAAwQzaBAAAABFmZEFUAAAAAnicY2D4z/AfAAQBAf9i5+mcAAAAAElFTkSuQmCC")
const mount = async () => {
  const view = render(<IndependentBuddyHost />)
  await act(async () => {})
  expect(frame()).toBe("idle")
  return view
}
let attempt = 0
const start = (overrides = {}) =>
  beginCharacterVisualTurn({
    ownerKey,
    conversationId: "chat",
    characterId: "42",
    attemptId: `test-${++attempt}`,
    signal: new AbortController().signal,
    ...overrides
  })
const send = async (labels = ["grin"], overrides = {}, current = () => true) => {
  await act(async () => {
    const turn = start(overrides)
    labels.forEach((state, i) => turn.event({ state, at_char: 0 }, i))
    turn.settle(current)
  })
}
const stream = async (streaming: boolean) => {
  await act(async () => {
    useStoreMessageOption.setState({ streaming })
  })
}
const tick = async (ms: number) => {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(ms)
  })
}

beforeEach(() => {
  vi.useFakeTimers()
  mocks.connectionOverride = {}
  mocks.isSpeaking = false
  mocks.isCurrent.mockReturnValue(true)
  mocks.fetchWithAuth.mockReset().mockResolvedValue(imageResponse)
  mocks.listBuddies.mockResolvedValue({ buddies: [profile] })
  mocks.getBuddyAttachment.mockResolvedValue(attachment)
  mocks.listBuddyConversations.mockResolvedValue({ conversations: [conversation] })
  URL.createObjectURL = vi.fn(() => "blob:duck")
  URL.revokeObjectURL = vi.fn()
})
afterEach(() => {
  cleanup()
  retireCharacterVisualTurn()
  useGuideSlot.setState({ slot: null })
  useStoreMessageOption.setState({ streaming: false })
  vi.restoreAllMocks()
  vi.useRealTimers()
})

it("keeps the closed host thinking until idle, then shows the latest authored state for at most two seconds", async () => {
  await mount()
  const open = screen.getByRole("button", { name: "Open Duck — Research" })
  const dock = screen.getByTestId("independent-buddy")
  const position = dock.getAttribute("style")
  open.focus()
  await stream(true)
  await send(["embarrassed", "grin", "speaking", "missing", "sad-smile"])
  expect(frame()).toBe("thinking")
  await tick(999)
  await stream(false)
  expect(frame()).toBe("grin")
  expect(open).toHaveFocus()
  expect(dock.getAttribute("style")).toEqual(position)
  await tick(1999)
  expect(frame()).toBe("grin")
  await tick(1)
  expect(frame()).toBe("idle")
})

it("rejects unsafe, missing-asset and fallback-only states", async () => {
  await mount()
  await send(["grin", "password", "broken", "missing", "thinking"])
  expect(frame()).toBe("grin")
})

it.each(["static", "reduced"])("requires an authored PNG in %s mode", async (mode) => {
  if (mode === "static") {
    mocks.listBuddies.mockResolvedValue({ buddies: [{ ...profile, display_mode: "static" }] })
  } else {
    const query = window.matchMedia("(prefers-reduced-motion: reduce)")
    vi.spyOn(window, "matchMedia").mockImplementation((media) =>
      media.includes("prefers-reduced-motion") ? { ...query, matches: true } : query
    )
  }
  await mount()
  expect(shareableCharacterStates(ownerKey, "chat", "42")).toEqual(["embarrassed", "grin", "sad_smile"])
  await send(["embarrassed", "wave"])
  expect(frame()).toBe("embarrassed")
  mocks.fetchWithAuth.mockImplementation(async (path: string) =>
    path.endsWith("/grin/content") ? animatedResponse : imageResponse
  )
  await send(["grin"])
  expect(mocks.fetchWithAuth).toHaveBeenCalledWith(
    "/api/v1/buddies/duck/assets/grin/content", expect.anything()
  )
  expect(frame()).toBe("idle")
})

it.each([{ ownerKey: "another-account" }, { conversationId: "other" }, { characterId: "43" }])(
  "ignores another turn target %j",
  async (target) => {
    await mount()
    await send(["grin"], target)
    expect(frame()).toBe("idle")
  }
)

it.each([
  { serverUrl: "https://other.test" },
  { accessToken: `e30.${btoa(JSON.stringify({ sub: "bob" }))}.sig` }
])("discards a cue when the canonical connection changes", async (connectionOverride) => {
  const view = await mount()
  await send()
  expect(frame()).toBe("grin")
  mocks.connectionOverride = connectionOverride
  view.rerender(<IndependentBuddyHost />)
  await act(async () => {})
  await send()
  expect(frame()).toBe("idle")
})

it.each(["workspace", "persona", "missing-kind"])("ignores a %s attachment", async (kind) => {
  if (kind === "workspace") {
    mocks.getBuddyAttachment.mockResolvedValue({
      ...attachment,
      attachment: { ...attachment.attachment, scope_type: "workspace" }
    })
  } else {
    mocks.listBuddyConversations.mockResolvedValue({
      conversations: [{ ...conversation, assistant_kind: kind === "persona" ? kind : null }]
    })
  }
  await mount()
  await send()
  expect(frame()).toBe("idle")
})

it.each(["attachment", "profile", "actor", "unchanged"])(
  "checks the %s revision again at settlement",
  async (change) => {
    await mount()
    const turn = start()
    turn.event({ state: "grin", at_char: 0 }, 0)
    if (change === "profile")
      mocks.listBuddies.mockResolvedValue({ buddies: [{ ...profile, version: 6 }] })
    if (change === "attachment")
      mocks.getBuddyAttachment.mockResolvedValue({ ...attachment, version: 4 })
    if (change === "actor")
      mocks.listBuddyConversations.mockResolvedValue({
        conversations: [{ ...conversation, assistant_id: "43" }]
      })
    await tick(60_000)
    await act(async () => {
      turn.settle(() => true)
    })
    expect(frame()).toBe(change === "unchanged" ? "grin" : "idle")
  }
)

it.each(["timeout", "new turn", "lost route", "guide"])(
  "drops a waiting cue on %s",
  async (reason) => {
    await mount()
    let current = true
    await stream(true)
    await send(["grin"], {}, () => current)
    if (reason === "timeout") await tick(1001)
    if (reason === "new turn")
      act(() => {
        start()
      })
    if (reason === "lost route") current = false
    if (reason === "guide") {
      act(() => useGuideSlot.setState({ slot: document.createElement("div") }))
      act(() => useGuideSlot.setState({ slot: null }))
    }
    await stream(false)
    expect(frame()).toBe("idle")
  }
)

it("immediately removes a cue when voice takes over while the speaking artwork loads", async () => {
  const view = await mount()
  await send()
  expect(frame()).toBe("grin")
  mocks.fetchWithAuth.mockImplementationOnce(() => new Promise(() => {}))
  mocks.isSpeaking = true
  view.rerender(<IndependentBuddyHost />)
  expect(screen.queryByTestId("persona-visual-frame")).toBeNull()
  expect(screen.getByText("Duck")).toBeVisible()
  mocks.isSpeaking = false
  view.rerender(<IndependentBuddyHost />)
  await act(async () => {})
  expect(frame()).toBe("idle")
})

it("cannot restore a delayed expression once its lifetime has ended", async () => {
  await mount()
  let resolve!: (value: unknown) => void
  mocks.fetchWithAuth.mockImplementationOnce(
    () =>
      new Promise((done) => {
        resolve = done
      })
  )
  await send()
  expect(screen.queryByTestId("persona-visual-frame")).toBeNull()
  await tick(2000)
  expect(frame()).toBe("idle")
  await act(async () => {
    resolve(imageResponse)
  })
  expect(frame()).toBe("idle")
})

it.each(["owner", "route", "hidden"])(
  "retires visible artwork when %s ownership is lost",
  async (reason) => {
    await mount()
    let current = true
    await send(["grin"], {}, () => current)
    expect(frame()).toBe("grin")
    if (reason === "owner") mocks.isCurrent.mockReturnValue(false)
    if (reason === "route") current = false
    if (reason === "hidden") {
      vi.spyOn(document, "visibilityState", "get").mockReturnValue("hidden")
      act(() => {
        document.dispatchEvent(new Event("visibilitychange"))
      })
    }
    await tick(20)
    expect(frame()).toBe("idle")
  }
)

it("forgets in-flight requests across an intervening voice interaction", async () => {
  const view = await mount()
  const turn = start()
  turn.event({ state: "grin", at_char: 0 }, 0)
  mocks.isSpeaking = true
  view.rerender(<IndependentBuddyHost />)
  await act(async () => {})
  expect(frame()).toBe("speaking")
  mocks.isSpeaking = false
  view.rerender(<IndependentBuddyHost />)
  await act(async () => {
    turn.settle(() => true)
  })
  expect(frame()).toBe("idle")
})

it("never delivers a prior turn to an identically bound replacement mount", async () => {
  const view = await mount()
  const turn = start()
  turn.event({ state: "grin", at_char: 0 }, 0)
  view.unmount()
  await mount()
  await act(async () => {
    turn.settle(() => true)
  })
  expect(frame()).toBe("idle")
})

it.each([{ renderer_type: "video_clips" }, { manifest_version: 2 }])(
  "ignores unsupported Buddy manifest %j",
  async (overrides) => {
    mocks.listBuddies.mockResolvedValue({
      buddies: [
        {
          ...profile,
          manifest: { ...profile.manifest, ...overrides }
        }
      ]
    })
    await mount()
    await send()
    expect(frame()).toBe("idle")
  }
)

it("will not substitute another Buddy's asset for the attached profile", async () => {
  mocks.listBuddies.mockResolvedValue({
    buddies: [
      {
        ...profile,
        assets: profile.assets.map((asset) =>
          asset.id === "grin"
            ? { ...asset, content_url: "/api/v1/buddies/cat/assets/grin/content" }
            : asset
        )
      }
    ]
  })
  await mount()
  await send(["embarrassed", "grin"])
  expect(frame()).toBe("embarrassed")
})

it("restores the base when a mapped asset cannot be fetched", async () => {
  await mount()
  mocks.fetchWithAuth.mockResolvedValueOnce({ ok: false, status: 404 })
  await send()
  expect(frame()).toBe("idle")
})

it("drops the expression immediately at expiry even during a delayed return to idle", async () => {
  await mount()
  await send()
  expect(frame()).toBe("grin")
  mocks.fetchWithAuth.mockImplementationOnce(() => new Promise(() => {}))
  await tick(2000)
  expect(screen.queryByTestId("persona-visual-frame")).toBeNull()
  expect(screen.getByText("Duck")).toBeVisible()
})
