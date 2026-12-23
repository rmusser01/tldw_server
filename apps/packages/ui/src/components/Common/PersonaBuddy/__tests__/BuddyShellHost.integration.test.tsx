import React from "react"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"
import { MemoryRouter } from "react-router-dom"

import {
  DEFAULT_PERSONA_BUDDY_SHELL_POSITIONS,
  usePersonaBuddyShellStore
} from "@/store/persona-buddy-shell"
import { getPersonaVisualPack, listPersonaVisualPacks } from "@/services/persona-visuals"
import type { PersonaVisualPack } from "@/types/persona-visuals"
import { beginCharacterVisualTurn, retireCharacterVisualTurn, shareableCharacterStates } from "@/services/character-visual-state"
import { getBuddyPreferences } from "@/services/persona-buddy"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { canShareVisualStates, wantsVisualStream } from "@/services/visual-state-permission"
import { chatDraftOwnerKey } from "@/utils/chat-draft-owner"
import CharacterReactionSettings from "../CharacterReactionSettings"
import { useStoreMessageOption } from "@/store/option"
import { useBuddyManagementStore } from "@/store/buddy-management"
import { usePersonaVisualRuntimeStore } from "@/store/persona-visual-runtime"
import type { PersonaBuddyRenderContext } from "@/types/persona-buddy"
import { asPersonaVisualCustomStateId, PERSONA_VISUAL_PACK_ACTIVATED_EVENT } from "@/types/persona-visuals"
import {
  BuddyShellRenderContextProvider,
  useSetBuddyShellRenderContext
} from "../BuddyShellRenderContext"
import { BuddyShellHost } from "../BuddyShellHost"
import { useGuideSlot } from "../guide-slot"

const mocks = vi.hoisted(() => ({
  binding: vi.fn(),
  alpha: vi.fn(),
  reducedMotion: false,
  visualPack: null as Record<string, unknown> | null,
  acquireAsset: vi.fn(),
  waitForVideoFrame: vi.fn(),
  engineReactions: [] as Array<{
    trigger: string
    personaId: string | null
    packId: string | null
    generation: number
  }>
}))

vi.mock("../shellCharacterBinding", async (importOriginal) => ({
  ...(await importOriginal<typeof import("../shellCharacterBinding")>()),
  useShellCharacterBinding: mocks.binding
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({ t: (_: string, fallback: string) => fallback })
}))

vi.mock("@/hooks/chat/useHistorySelection", () => {
  const owner = {
    kind: "native", conversation_id: "conversation", validate_lease: () => true,
    request_scope: { userId: 1, config: { serverUrl: "https://owner.test", authMode: "multi-user" } }
  }
  const getCurrent = () => ({
    owner, view: { conversation_id: owner.conversation_id, view_session_id: "one" }
  })
  return { useHistorySelectionContext: () => ({ ...getCurrent(), getCurrent }) }
})

vi.mock("../personaCompanionEngine", async (importOriginal) => {
  const actual = await importOriginal<typeof import("../personaCompanionEngine")>()
  return {
    ...actual,
    createPersonaCompanionEngine: (...args: Parameters<typeof actual.createPersonaCompanionEngine>) => {
      const engine = actual.createPersonaCompanionEngine(...args)
      const update = engine.update.bind(engine)
      const react = engine.react.bind(engine)
      let personaId: string | null = null
      let packId: string | null = null
      return {
        ...engine,
        update(input: Parameters<typeof engine.update>[0]) {
          personaId = input.personaId
          packId = input.packId
          update(input)
        },
        react(trigger: Parameters<typeof engine.react>[0]) {
          mocks.engineReactions.push({
            trigger,
            personaId,
            packId,
            generation: engine.getSnapshot().generation
          })
          return react(trigger)
        }
      }
    }
  }
})

vi.mock("@/hooks/useMediaQuery", () => ({
  useDesktop: () => true,
  useMediaQuery: () => mocks.reducedMotion
}))

vi.mock("@/hooks/useSetting", () => ({
  useSetting: (_setting: unknown) => [true, vi.fn(), { isLoading: false }]
}))

vi.mock("@/hooks/useSelectedAssistant", () => ({
  useSelectedAssistant: () => [null, vi.fn(), { isLoading: false, setRenderValue: vi.fn() }]
}))

vi.mock("@/services/persona-buddy", () => ({
  getBuddyPreferences: vi.fn(async () => ({
    ambient_mode: "off",
    version: 1,
    stored: true
  })),
  getPersonaBuddyPreferences: vi.fn(async () => ({
    ambient_mode: null,
    version: 1,
    stored: false
  })),
  updateBuddyPreferences: vi.fn(),
  updatePersonaBuddyPreferences: vi.fn()
}))

vi.mock("@/services/persona-visual-assets", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/services/persona-visual-assets")>()),
  acquirePersonaVisualAsset: mocks.acquireAsset,
  PERSONA_VIDEO_MAX_BYTES: 64 * 1024 * 1024
}))

vi.mock("../personaVideoPlayback", () => ({
  probePersonaVideoAlpha: mocks.alpha,
  waitForPersonaVideoFrame: mocks.waitForVideoFrame
}))

vi.mock("@/services/persona-visuals", async (importOriginal) => ({
  ...(await importOriginal<typeof import("@/services/persona-visuals")>()),
  listPersonaVisualPacks: vi.fn(async () => ({
    packs: mocks.visualPack ? [mocks.visualPack] : [],
    active_pack: mocks.visualPack
  })),
  getPersonaVisualPack: vi.fn(async () => mocks.visualPack)
}))

vi.mock("@/hooks/useServerCapabilities", () => ({
  useServerCapabilities: () => ({
    capabilities: { hasPersonaLiveControl: false },
    loading: false,
    error: null
  })
}))

vi.mock("@/hooks/usePersonaLiveControl", () => ({
  usePersonaLiveControl: () => ({
    sessions: [],
    focusedSessionId: null,
    focusedSession: null,
    loading: false,
    error: null,
    lastSendError: null,
    streamState: "closed",
    pendingFocusSessionId: null,
    canSendText: false,
    voiceAvailable: false,
    reload: vi.fn(),
    focusSession: vi.fn(),
    startTextSession: vi.fn(),
    stopSession: vi.fn(),
    sendText: vi.fn()
  })
}))

const clickState = asPersonaVisualCustomStateId("reaction.click")
const dragState = asPersonaVisualCustomStateId("reaction.drag")
const walkState = asPersonaVisualCustomStateId("reaction.walk")

const buildPack = (clickMoves = false) => {
  const behaviorEntries = clickMoves
    ? [{
        state: walkState,
        trigger: "click" as const,
        category: "move" as const,
        movement: {
          direction: "horizontal" as const,
          motion_start_ratio: 0.1,
          motion_end_ratio: 0.9
        }
      }]
    : [
        {
          state: clickState,
          trigger: "click" as const,
          category: "reaction" as const
        },
        {
          state: dragState,
          trigger: "drag" as const,
          category: "reaction" as const
        }
      ]
  const states = clickMoves
    ? { idle: { animation_id: "idle" }, [walkState]: { animation_id: "walk" } }
    : {
        idle: { animation_id: "idle" },
        [clickState]: { animation_id: "click" },
        [dragState]: { animation_id: "drag" }
      }
  const animationIds = clickMoves ? ["idle", "walk"] : ["idle", "click", "drag"]
  const animations = Object.fromEntries(
    animationIds.map((id) => [
      id,
      { frames: [{ asset_id: `${id}-asset`, duration_ms: 100 }] }
    ])
  )
  const assets = Object.fromEntries(
    animationIds.map((id) => [
      `${id}-asset`,
      {
        id: `${id}-asset`,
        url: `/assets/${id}.png`,
        mime_type: "image/png",
        asset_role: "frame",
        width: 24,
        height: 24
      }
    ])
  )

  return {
    id: clickMoves ? "pack-move" : "pack-reactions",
    persona_id: "persona-1",
    title: "Integration buddy",
    renderer_type: "sprite_frames",
    status: "active",
    version: 4,
    manifest: {
      manifest_version: 1,
      renderer_type: "sprite_frames",
      states,
      animations
    },
    assets_by_id: assets,
    companion_behavior: {
      schema_version: 1,
      entries: behaviorEntries
    }
  }
}

const context = {
  surface_id: "persona-garden",
  surface_active: true,
  active_persona_id: "persona-1",
  position_bucket: "web-desktop" as const,
  persona_source: "route-local" as const,
  buddy_summary: {
    has_buddy: true,
    persona_name: "Persona One",
    role_summary: "Keeps the route on track",
    visual: {
      species_id: "owl",
      silhouette_id: "perch",
      palette_id: "dawn"
    }
  },
  live_voice_state: "idle" as const
}

const renderRealHost = () =>
  render(
    <MemoryRouter>
      <BuddyShellRenderContextProvider initialContext={context}>
        <BuddyShellHost root="web" />
      </BuddyShellRenderContextProvider>
    </MemoryRouter>
  )

const ControlledRealHost: React.FC<{
  captureSetContext: (
    setContext: ReturnType<typeof useSetBuddyShellRenderContext>
  ) => void
}> = ({ captureSetContext }) => {
  captureSetContext(useSetBuddyShellRenderContext())
  return <BuddyShellHost root="web" />
}

const renderControllableRealHost = () => {
  let setContext!: ReturnType<typeof useSetBuddyShellRenderContext>
  const view = render(
    <MemoryRouter>
      <BuddyShellRenderContextProvider initialContext={context}>
        <ControlledRealHost captureSetContext={(next) => { setContext = next }} />
      </BuddyShellRenderContextProvider>
    </MemoryRouter>
  )
  return { ...view, setContext: (next: PersonaBuddyRenderContext) => setContext(next) }
}

describe("BuddyShellHost real companion integration", () => {
  let originalWidth: number

  beforeEach(() => {
    originalWidth = window.innerWidth
    Object.defineProperty(window, "innerWidth", { configurable: true, value: 300 })
    mocks.binding.mockReset().mockReturnValue(null)
    mocks.alpha.mockReset().mockResolvedValue(true)
    mocks.reducedMotion = false
    mocks.visualPack = buildPack()
    mocks.engineReactions = []
    mocks.acquireAsset.mockReset().mockImplementation(
      async (asset: { id: string; mime_type: string }) => ({
        url: `blob:${asset.id}`,
        mimeType: asset.mime_type,
        release: vi.fn()
      })
    )
    mocks.waitForVideoFrame.mockReset()
    document.body.innerHTML = '<div id="tldw-portal-root"></div>'
    usePersonaBuddyShellStore.setState({
      isOpen: false,
      firstUseHintDismissed: true,
      positions: {
        "web-desktop": { x: 20, y: 100 },
        "sidepanel-desktop": {
          ...DEFAULT_PERSONA_BUDDY_SHELL_POSITIONS["sidepanel-desktop"]
        }
      }
    })
    usePersonaVisualRuntimeStore.setState({
      override: null,
      runtimeDiagnostics: null
    })
    vi.spyOn(HTMLDivElement.prototype, "getBoundingClientRect").mockReturnValue({
      x: 0,
      y: 0,
      left: 20,
      top: 100,
      right: 84,
      bottom: 164,
      width: 64,
      height: 64,
      toJSON: () => ({})
    } as DOMRect)
  })

  afterEach(() => {
    cleanup()
    retireCharacterVisualTurn()
    useStoreMessageOption.setState({ streaming: false, isProcessing: false })
    useBuddyManagementStore.getState().setAttached(false)
    vi.useRealTimers()
    vi.restoreAllMocks()
    Object.defineProperty(window, "innerWidth", {
      configurable: true,
      value: originalWidth
    })
  })

  it.each(["sprite_frames", "video_clips"])(
    "temporarily presents the active %s pack without changing the dock anchor",
    async (renderer) => {
      if (renderer === "video_clips") {
        const raster = buildPack()
        mocks.visualPack = {
          ...raster,
          renderer_type: "video_clips",
          manifest_version: 1,
          manifest: {
            renderer_type: "video_clips",
            manifest_version: 1,
            states: { idle: { animation_id: "idle" } },
            animations: {
              idle: { asset_id: "idle-video", loop: true, alignment: { baseline: 1 } }
            },
            fallback_manifest: raster.manifest
          },
          assets_by_id: {
            ...raster.assets_by_id,
            "idle-video": { id: "idle-video", url: "/assets/idle.webm", mime_type: "video/webm" }
          }
        }
        mocks.reducedMotion = true
      }
      renderRealHost()
      await screen.findByTestId("persona-visual-frame")
      const slot = document.createElement("span")
      const before = usePersonaBuddyShellStore.getState().positions
      try {
        act(() => useGuideSlot.setState({ slot }))
        await waitFor(() => expect(slot.querySelector('[data-testid="persona-visual-frame"]')).toBeTruthy())
        expect(screen.getByTestId("persona-buddy-dock")).not.toBeVisible()
      } finally {
        act(() => useGuideSlot.setState({ slot: null }))
      }
      expect(screen.getByTestId("persona-buddy-dock")).toBeVisible()
      expect(usePersonaBuddyShellStore.getState().positions).toEqual(before)
    }
  )

  it("selects an authored Space reaction after real focus suspension is active", async () => {
    renderRealHost()
    const buddy = await screen.findByRole("button", { name: "Avatar for Persona One" })
    fireEvent.focus(buddy)
    fireEvent.keyDown(buddy, { key: " " })

    await waitFor(() => {
      expect(screen.getByTestId("persona-visual-frame")).toHaveAttribute(
        "data-visual-state",
        "reaction.click"
      )
    })
  })

  it("selects the authored static PNG reaction through the real engine in reduced motion", async () => {
    mocks.reducedMotion = true
    renderRealHost()
    const buddy = await screen.findByRole("button", { name: "Avatar for Persona One" })
    fireEvent.focus(buddy)
    fireEvent.keyDown(buddy, { key: " " })

    await waitFor(() => {
      expect(screen.getByTestId("persona-visual-frame")).toHaveAttribute(
        "src",
        "blob:click-asset"
      )
    })
    expect(screen.getByTestId("persona-visual-frame")).toHaveAttribute(
      "data-visual-state",
      "reaction.click"
    )
  })

  it("runs the completed-drag reaction only after the real engine leaves drag suspension", async () => {
    renderRealHost()
    const buddy = await screen.findByRole("button", { name: "Avatar for Persona One" })
    fireEvent.pointerDown(buddy, {
      button: 0,
      pointerId: 31,
      clientX: 20,
      clientY: 100
    })
    fireEvent.pointerMove(window, {
      pointerId: 31,
      clientX: 40,
      clientY: 100
    })
    fireEvent.pointerUp(window, {
      pointerId: 31,
      clientX: 40,
      clientY: 100
    })

    await waitFor(() => {
      expect(screen.getByTestId("persona-visual-frame")).toHaveAttribute(
        "data-visual-state",
        "reaction.drag"
      )
    })
  })

  it("drops a completed drag when the real controller is replaced by another Persona", async () => {
    const view = renderControllableRealHost()
    const buddy = await screen.findByRole("button", { name: "Avatar for Persona One" })
    await waitFor(() => {
      expect(screen.getByTestId("persona-visual-frame")).toHaveAttribute(
        "data-visual-state",
        "idle"
      )
    })
    fireEvent.pointerDown(buddy, {
      button: 0,
      pointerId: 34,
      clientX: 20,
      clientY: 100
    })
    fireEvent.pointerMove(window, {
      pointerId: 34,
      clientX: 40,
      clientY: 100
    })
    await act(async () => {})

    const pointerUp = new Event("pointerup")
    Object.defineProperty(pointerUp, "pointerId", { value: 34 })
    act(() => {
      window.dispatchEvent(pointerUp)
      mocks.visualPack = {
        ...buildPack(),
        id: "pack-persona-2",
        persona_id: "persona-2"
      }
      view.setContext({
        ...context,
        active_persona_id: "persona-2",
        buddy_summary: {
          ...context.buddy_summary,
          persona_name: "Persona Two"
        }
      })
    })

    await waitFor(() => {
      expect(screen.getByRole("button", {
        name: "Avatar for Persona Two"
      })).toBeInTheDocument()
      expect(screen.getByTestId("persona-visual-frame")).toHaveAttribute(
        "data-visual-state",
        "idle"
      )
    })
    expect(mocks.engineReactions).not.toContainEqual(
      expect.objectContaining({ trigger: "drag", personaId: "persona-2" })
    )
  })

  it("reactively re-clamps transient movement on resize without persisting it", async () => {
    mocks.visualPack = buildPack(true)
    vi.spyOn(Math, "random").mockReturnValue(0.75)
    renderRealHost()
    const buddy = await screen.findByRole("button", { name: "Avatar for Persona One" })
    vi.useFakeTimers()
    fireEvent.pointerDown(buddy, {
      button: 0,
      pointerId: 32,
      clientX: 20,
      clientY: 100
    })
    fireEvent.pointerUp(window, {
      pointerId: 32,
      clientX: 20,
      clientY: 100
    })
    act(() => vi.advanceTimersByTime(1_200))
    expect(screen.getByTestId("persona-buddy-dock")).toHaveStyle({ left: "68px" })
    expect(usePersonaBuddyShellStore.getState().positions["web-desktop"]).toEqual({
      x: 20,
      y: 100
    })

    Object.defineProperty(window, "innerWidth", { configurable: true, value: 100 })
    fireEvent(window, new Event("resize"))
    await act(async () => {})

    expect(screen.getByTestId("persona-buddy-dock")).toHaveStyle({ left: "20px" })
    expect(usePersonaBuddyShellStore.getState().positions["web-desktop"]).toEqual({
      x: 20,
      y: 100
    })
  })

  it("starts the dock’s native movement only after its current video frame presents", async () => {
    const sprite = buildPack(true)
    mocks.visualPack = {
      ...sprite,
      renderer_type: "video_clips",
      manifest_version: 1,
      manifest: {
        renderer_type: "video_clips",
        manifest_version: 1,
        states: { [walkState]: { animation_id: "walk" } },
        animations: { walk: { asset_id: "walk-clip", loop: true, alignment: { baseline: 1 } } },
        fallback_manifest: sprite.manifest
      },
      assets_by_id: {
        ...sprite.assets_by_id,
        "walk-clip": { id: "walk-clip", url: "/assets/walk.webm", mime_type: "video/webm", duration_ms: 1_000 }
      }
    }
    vi.spyOn(Math, "random").mockReturnValue(0.75)
    vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined)
    vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined)
    vi.spyOn(HTMLMediaElement.prototype, "load").mockImplementation(() => undefined)
    let present!: () => void
    mocks.waitForVideoFrame.mockImplementation(() => new Promise<void>((resolve) => { present = resolve }))
    renderRealHost()
    const buddy = await screen.findByRole("button", { name: "Avatar for Persona One" })
    vi.useFakeTimers()
    await act(async () => fireEvent.keyDown(buddy, { key: " " }))
    const video = screen.getByTestId("persona-buddy-video")
    const dock = screen.getByTestId("persona-buddy-dock")
    expect(video).not.toBeVisible()
    expect(dock).toHaveStyle({ left: "20px" })
    act(() => vi.advanceTimersByTime(1_500))
    expect(dock).toHaveAttribute("data-companion-requested-state", walkState)
    expect(dock).toHaveStyle({ left: "20px" })

    Object.defineProperty(video, "duration", { value: 1 })
    await act(async () => present())
    expect(video).toBeVisible()
    act(() => vi.advanceTimersByTime(400))
    expect(Number(dock.getAttribute("data-companion-transient-offset-x"))).toBeGreaterThan(0)
    await act(async () => { fireEvent.ended(video) })
    expect(dock).toHaveAttribute("data-companion-requested-state", "idle")
    expect(dock).toHaveStyle({ left: "68px" })
    expect(usePersonaBuddyShellStore.getState().positions["web-desktop"]).toEqual({ x: 20, y: 100 })
  })

  it("rebases a roaming offset when drag begins and releases at the persisted anchor", async () => {
    mocks.visualPack = buildPack(true)
    vi.spyOn(Math, "random").mockReturnValue(0.75)
    renderRealHost()
    const buddy = await screen.findByRole("button", { name: "Avatar for Persona One" })
    vi.useFakeTimers()
    fireEvent.pointerDown(buddy, {
      button: 0,
      pointerId: 35,
      clientX: 20,
      clientY: 100
    })
    fireEvent.pointerUp(window, {
      pointerId: 35,
      clientX: 20,
      clientY: 100
    })
    act(() => vi.advanceTimersByTime(1_200))
    expect(screen.getByTestId("persona-buddy-dock")).toHaveStyle({ left: "68px" })

    fireEvent.pointerDown(buddy, {
      button: 0,
      pointerId: 36,
      clientX: 68,
      clientY: 100
    })
    fireEvent.pointerMove(window, {
      pointerId: 36,
      clientX: 88,
      clientY: 100
    })
    expect(screen.getByTestId("persona-buddy-dock")).toHaveAttribute(
      "data-companion-transient-offset-x",
      "0"
    )
    fireEvent.pointerUp(window, {
      pointerId: 36,
      clientX: 88,
      clientY: 100
    })

    expect(usePersonaBuddyShellStore.getState().positions["web-desktop"]).toEqual({
      x: 88,
      y: 100
    })
    expect(screen.getByTestId("persona-buddy-dock")).toHaveStyle({ left: "88px" })
  })

  describe("linked character expressions", () => {
    const decode = vi.fn()
    const originalDecode = HTMLImageElement.prototype.decode
    const target = { ownerKey: "owner", conversationId: "conversation", characterId: "character" }
    const link = {
      ...target,
      personaId: "persona-1",
      requestScope: { userId: "owner", config: { serverUrl: "https://owner.test", authMode: "multi-user" } },
      revision: "link-1",
      buddySummary: context.buddy_summary,
      isCurrent: () => true
    }
    const cue = () => screen.queryByTestId("persona-shell-character-cue")
    const begin = (controller = new AbortController()) => {
      const turn = beginCharacterVisualTurn({ ...target, attemptId: "attempt", signal: controller.signal })
      turn.event({ state: "joy", at_char: 0 }, 0)
      return turn
    }
    const settle = async (turn = begin()) => {
      await act(async () => { turn.settle(() => true) })
    }
    const mount = async () => {
      const view = renderControllableRealHost()
      await screen.findByTestId("persona-visual-frame")
      vi.useFakeTimers()
      return view
    }
    beforeEach(() => {
      HTMLImageElement.prototype.decode = decode.mockReset().mockResolvedValue(undefined)
      mocks.binding.mockReturnValue(link)
      const pack = buildPack()
      mocks.visualPack = {
        ...pack,
        user_id: "owner",
        manifest_version: 1,
        revision_number: 2,
        review: { pack_id: pack.id, user_id: "owner", fingerprint: "f".repeat(64) },
        manifest: {
          ...pack.manifest,
          states: {
            ...pack.manifest.states,
            joy: { animation_id: "click" },
            "sad-smile": { animation_id: "drag" }
          },
          fallbacks: { absent: ["joy"] }
        },
        assets_by_id: Object.fromEntries(Object.entries(pack.assets_by_id).map(([id, asset]) => [
          id, {
            ...asset,
            persona_id: pack.persona_id,
            pack_id: pack.id,
            byte_size: 84,
            checksum_sha256: "f".repeat(64),
            url: `/api/v1/persona/profiles/persona-1/visual-packs/${pack.id}/assets/${id}/content`
          }
        ]))
      }
    })

    afterEach(() => {
      vi.mocked(listPersonaVisualPacks).mockReset()
      HTMLImageElement.prototype.decode = originalDecode
    })

    it.each(["owner", "id", "revision", "version"])("rejects a linked pack with the wrong %s", async (field) => {
      const pack = mocks.visualPack as unknown as PersonaVisualPack
      if (field === "owner") {
        mocks.binding.mockReturnValue({ ...link, requestScope: { ...link.requestScope, userId: 42 } })
      } else {
        const listed = {
          ...pack,
          assets_by_id: undefined,
          ...(field === "id" ? { id: "other" } : {}),
          ...(field === "revision" ? { revision_number: 7 } : {}),
          ...(field === "version" ? { version: 9 } : {})
        }
        vi.mocked(listPersonaVisualPacks).mockResolvedValueOnce({ packs: [listed], active_pack: listed })
      }
      renderRealHost()
      await act(async () => {})
      expect(shareableCharacterStates(target.ownerKey, target.conversationId, target.characterId)).toEqual([])
      expect(mocks.acquireAsset).not.toHaveBeenCalled()
    })

    it("pins list, detail, and raster reads even when a single-user key has no account id", async () => {
      const requestScope = { userId: null, config: {
        serverUrl: "https://one.test", authMode: "single-user", expectedSingleUserApiKeyScope: "scope"
      } }
      mocks.binding.mockReturnValue({ ...link, requestScope })
      const listed = { ...mocks.visualPack, assets_by_id: undefined } as unknown as PersonaVisualPack
      vi.mocked(listPersonaVisualPacks).mockResolvedValueOnce({ packs: [listed], active_pack: listed })
      await mount()
      await settle()
      expect(cue()).toBeVisible()
      expect(listPersonaVisualPacks).toHaveBeenCalledWith(link.personaId, requestScope)
      expect(getPersonaVisualPack).toHaveBeenCalledWith(link.personaId, listed.id, undefined, requestScope)
      expect(mocks.acquireAsset.mock.calls.map(([asset]) => asset.id)).toEqual(
        expect.arrayContaining(["idle-asset", "click-asset"])
      )
      for (const [, options] of mocks.acquireAsset.mock.calls) expect(options.requestScope).toBe(requestScope)
    })

    it.each(["failed", "stalled"])("does not cover the base with a %s image decode", async (kind) => {
      await mount()
      const base = screen.getByTestId("persona-visual-frame")
      let finish!: () => void
      if (kind === "failed") decode.mockRejectedValueOnce(new Error("decode failed"))
      else decode.mockImplementationOnce(() => new Promise<void>((resolve) => { finish = resolve }))
      await settle()
      expect(base).toBeVisible()
      if (kind === "stalled") {
        expect(cue()).not.toBeVisible()
        act(() => vi.advanceTimersByTime(2000))
        await act(async () => finish())
      }
      expect(cue()).toBeNull()
    })

    it("renders one exact cue on a character route while keeping focus, base frame, position and engine state", async () => {
      render(<MemoryRouter><BuddyShellHost root="web" /></MemoryRouter>)
      const base = await screen.findByTestId("persona-visual-frame")
      const input = document.body.appendChild(document.createElement("input"))
      input.focus()
      const turn = begin()
      turn.event({ state: "sad-smile", at_char: 1 }, 1)
      turn.event({ state: "absent", at_char: 2 }, 2)
      turn.event({ state: "unknown", at_char: 3 }, 3)
      expect(cue()).toBeNull()
      await settle(turn)
      await settle(turn)
      expect(cue()).toHaveAttribute("data-visual-state", "sad-smile")
      expect(cue()?.querySelector("img")).toHaveAttribute("src", "blob:drag-asset")
      expect(base).toBeInTheDocument()
      expect(base).toHaveAttribute("src", "blob:idle-asset")
      expect(input).toHaveFocus()
      expect(screen.getByTestId("persona-buddy-dock")).toHaveStyle({ left: "20px", top: "100px" })
      expect(screen.getByTestId("persona-buddy-dock")).toHaveAttribute("data-companion-requested-state", "idle")
    })

    it("keeps the checked sharing choice through an automatic action without replaying busy cues", async () => {
      const previous = useStoreMessageOption.getState()
      const scope = { userId: 1, config: { serverUrl: "https://owner.test", authMode: "multi-user" as const } }
      const address = { ownerKey: chatDraftOwnerKey(scope), conversationId: "conversation", characterId: "42" }
      mocks.binding.mockReturnValue({ ...link, ...address, requestScope: scope })
      mocks.visualPack = {
        ...mocks.visualPack, user_id: "1",
        review: { pack_id: mocks.visualPack?.id, user_id: "1", fingerprint: "f".repeat(64) },
        companion_behavior: {
          schema_version: 1, entries: [{ state: clickState, trigger: "ambient", category: "reaction" }]
        }
      }
      vi.mocked(getBuddyPreferences).mockResolvedValueOnce({ ambient_mode: "expressive", version: 1, stored: true })
      vi.spyOn(tldwClient, "getChat").mockResolvedValue({
        id: "conversation", title: "Conversation", created_at: "2026-01-01",
        scope_type: "global", character_id: 42, assistant_kind: "character", assistant_id: "42"
      })
      vi.spyOn(Math, "random").mockReturnValue(0)
      vi.useFakeTimers()
      useStoreMessageOption.setState({
        serverChatId: "conversation", serverChatCharacterId: 42, serverChatAssistantKind: "character",
        temporaryChat: false, selectedModel: "tldw:openai:gpt-4o-mini"
      })
      try {
        const view = renderControllableRealHost()
        render(<CharacterReactionSettings conversationId="conversation" characterId="42" />)
        await act(async () => {})
        fireEvent.click(screen.getByText("Avatar reactions"))
        await act(async () => { fireEvent.click(screen.getByRole("checkbox")) })
        expect(screen.getByRole("checkbox")).toBeChecked()
        await act(async () => { vi.advanceTimersByTime(30_000) })
        expect(screen.getByTestId("persona-buddy-dock")).toHaveAttribute("data-companion-phase", "action")
        expect(screen.getByRole("checkbox")).toBeChecked()
        const startTurn = () => beginCharacterVisualTurn({
          ...address,
          attemptId: "246ea67c-161a-4e10-a5b7-23eff9ce724b",
          signal: new AbortController().signal,
          allowSharing: (names) => canShareVisualStates(
            address.ownerKey, "conversation", "42", names, "gpt-4o-mini"
          )
        })
        const during = startTurn()
        expect(during.offer).toBeUndefined()
        during.event({ state: "joy", at_char: 0 }, 0)
        await act(async () => { vi.advanceTimersByTime(3000) })
        expect(screen.getByTestId("persona-buddy-dock")).toHaveAttribute("data-companion-phase", "idle")
        await settle(during)
        expect(cue()).toBeNull()
        const after = startTurn()
        expect(after.offer).toBeDefined()
        after.cancel()
        act(() => view.setContext({ ...context, live_voice_is_listening: true }))
        expect(screen.getByRole("checkbox")).toBeChecked()
        expect(wantsVisualStream(address.ownerKey, "conversation", "42", "gpt-4o-mini")).toBe(true)
      } finally {
        cleanup()
        useStoreMessageOption.setState(previous)
      }
    })

    it.each(["replaced", "archived", "deleted", "failed"])(
      "revalidates on visibility return without a local activation event (%s)",
      async (change) => {
        await mount()
        const visibility = vi.spyOn(document, "visibilityState", "get")
        const names = () => shareableCharacterStates(target.ownerKey, target.conversationId, target.characterId)
        expect(names()).toContain("joy")
        const pack = mocks.visualPack as unknown as PersonaVisualPack
        const replacement = {
          ...pack, revision_number: 3,
          manifest: { ...pack.manifest, states: { idle: { animation_id: "idle" }, wave: { animation_id: "drag" } } }
        } as PersonaVisualPack
        let finish!: () => void
        vi.mocked(listPersonaVisualPacks).mockClear().mockImplementationOnce(() => new Promise((resolve, reject) => {
          finish = () => {
            if (change === "failed") reject(new Error("offline"))
            else if (change === "deleted") resolve({ packs: [], active_pack: null })
            else if (change === "archived") resolve({ packs: [{ ...pack, status: "archived" }], active_pack: null })
            else resolve({ packs: [replacement], active_pack: replacement })
          }
        }))
        await act(async () => {
          visibility.mockReturnValue("hidden")
          document.dispatchEvent(new Event("visibilitychange"))
          visibility.mockReturnValue("visible")
          document.dispatchEvent(new Event("visibilitychange"))
        })
        expect(names()).toEqual([])
        expect(listPersonaVisualPacks).toHaveBeenCalledWith(link.personaId, link.requestScope)
        const pending = begin()
        await act(async () => finish())
        expect(names()).toEqual(change === "replaced" ? ["wave"] : [])
        await settle(pending)
        expect(cue()).toBeNull()
        await settle()
        expect(cue()).toBeNull()
      }
    )

    it("offers exact custom state names and honors only the negotiated cue", async () => {
      await mount()
      const attemptId = crypto.randomUUID()
      const turn = beginCharacterVisualTurn({
        ...target,
        attemptId,
        signal: new AbortController().signal,
        allowSharing: () => true
      })
      expect(JSON.parse(turn.offer ?? "{}").states).toEqual(["joy", "reaction.click", "reaction.drag", "sad-smile"])
      turn.frame({ tldw_visual_mode_v1: { attempt_id: attemptId, mode: "tool" } }, true)
      turn.frame({ tldw_visual_state_v1: { attempt_id: attemptId, call_id: "call1", state: "reaction.drag" } }, true)
      turn.event({ state: "joy", at_char: 2 }, 0)
      await settle(turn)
      expect(cue()).toHaveAttribute("data-visual-state", "reaction.drag")
    })

    it.each([999, 1000])("waits strictly under a second for main chat idle (%i ms)", async (delay) => {
      await mount()
      act(() => useStoreMessageOption.setState({ streaming: true }))
      await settle()
      expect(cue()).toBeNull()
      act(() => vi.advanceTimersByTime(delay))
      await act(async () => useStoreMessageOption.setState({ streaming: false }))
      if (delay === 999) {
        expect(cue()).toBeVisible()
        act(() => vi.advanceTimersByTime(1999))
        expect(cue()).toBeVisible()
        act(() => vi.advanceTimersByTime(1))
      }
      expect(cue()).toBeNull()
    })

    it.each(["late mount", "stop", "superseded", "pack", "hidden", "relink", "unmount", "attached", "lease"])(
      "discards the captured turn after %s",
      async (reason) => {
        const controller = new AbortController()
        const early = reason === "late mount" ? begin(controller) : null
        let current = true
        mocks.binding.mockReturnValue({ ...link, isCurrent: () => current })
        const view = await mount()
        const turn = early ?? begin(controller)
        await act(async () => {
          if (reason === "stop") controller.abort()
          if (reason === "superseded") begin()
          if (reason === "unmount") view.unmount()
          if (reason === "lease") current = false
          if (reason === "attached") useBuddyManagementStore.getState().setAttached(true)
          if (reason === "pack") {
            mocks.visualPack = { ...mocks.visualPack, revision_number: 3 }
            window.dispatchEvent(new CustomEvent(PERSONA_VISUAL_PACK_ACTIVATED_EVENT, {
              detail: { personaId: link.personaId }
            }))
          }
          if (reason === "hidden") {
            const visibility = vi.spyOn(document, "visibilityState", "get")
            visibility.mockReturnValue("hidden")
            document.dispatchEvent(new Event("visibilitychange"))
            visibility.mockReturnValue("visible")
            document.dispatchEvent(new Event("visibilitychange"))
          }
          if (reason === "relink") {
            mocks.binding.mockReturnValue({ ...link, revision: "link-2" })
            view.setContext({ ...context, surface_id: "relinked" })
          }
        })
        await settle(turn)
        expect(cue()).toBeNull()
        expect(mocks.acquireAsset.mock.calls.map(([asset]) => asset.id)).not.toContain("click-asset")
      }
    )

    it.each(["voice", "tool", "recovery", "manual", "drag", "action", "controls", "turn", "lease"])(
      "retires a visible expression on %s",
      async (reason) => {
        let current = true
        mocks.binding.mockReturnValue({ ...link, isCurrent: () => current })
        const view = await mount()
        await settle()
        expect(cue()).toBeVisible()
        const avatar = screen.getByRole("button", { name: "Avatar for Persona One" })
        await act(async () => {
          if (reason === "voice") view.setContext({ ...context, live_voice_is_listening: true })
          if (reason === "tool") view.setContext({ ...context, active_tool_name: "search" })
          if (reason === "recovery") view.setContext({ ...context, recovery_mode: "retry" })
          if (reason === "manual") usePersonaVisualRuntimeStore.getState().setOverride({
            personaId: link.personaId, state: "idle", sessionId: null, reason: null, expiresAt: Date.now() + 5000
          })
          if (reason === "action") fireEvent.keyDown(avatar, { key: " " })
          if (reason === "controls") usePersonaBuddyShellStore.getState().setOpen(true)
          if (reason === "turn") begin()
          if (reason === "lease") {
            current = false
            vi.advanceTimersByTime(20)
          }
          if (reason === "drag") {
            fireEvent.pointerDown(avatar, { button: 0, pointerId: 31, clientX: 20, clientY: 100 })
            fireEvent.pointerMove(window, { pointerId: 31, clientX: 40, clientY: 100 })
          }
        })
        expect(cue()).toBeNull()
        if (reason === "action") expect(screen.getByTestId("persona-buddy-dock"))
          .toHaveAttribute("data-companion-requested-state", clickState)
      }
    )

    it("retains the base on failure or stalled media and releases a late asset", async () => {
      await mount()
      const base = screen.getByTestId("persona-visual-frame")
      mocks.acquireAsset.mockRejectedValueOnce(new Error("failed"))
      await settle()
      expect(cue()).toBeNull()
      const release = vi.fn()
      let finish!: () => void
      mocks.acquireAsset.mockImplementationOnce(() => new Promise((resolve) => {
        finish = () => resolve({ url: "blob:late", release })
      }))
      await settle()
      expect(base).toBeVisible()
      act(() => vi.advanceTimersByTime(2000))
      await act(async () => finish())
      expect(release).toHaveBeenCalledOnce()
      expect(cue()).toBeNull()
      expect(base).toBeVisible()
    })

    it.each(["video", "codec unavailable", "reduced motion"])("uses exact reviewed raster and video (%s)", async (mode) => {
      const raster = mocks.visualPack as ReturnType<typeof buildPack>
      mocks.visualPack = {
        ...raster,
        renderer_type: "video_clips",
        manifest: {
          manifest_version: 1,
          renderer_type: "video_clips",
          fallback_manifest: raster.manifest,
          states: { joy: { animation_id: "smile" } },
          animations: { smile: { asset_id: "clip", loop: false, alignment: { baseline: 1 } } }
        },
        assets_by_id: {
          ...raster.assets_by_id,
          clip: {
            id: "clip", pack_id: raster.id, persona_id: raster.persona_id, mime_type: "video/webm",
            byte_size: 150, checksum_sha256: "a".repeat(64),
            url: `/api/v1/persona/profiles/persona-1/visual-packs/${raster.id}/assets/clip/content`
          }
        }
      }
      mocks.reducedMotion = mode === "reduced motion"
      mocks.alpha.mockResolvedValue(mode !== "codec unavailable")
      mocks.waitForVideoFrame.mockResolvedValue(undefined)
      vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined)
      vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined)
      vi.spyOn(HTMLMediaElement.prototype, "load").mockImplementation(() => undefined)
      await mount()
      await settle()
      expect(cue()?.querySelector("img")).toHaveAttribute("src", "blob:click-asset")
      if (mode === "video") {
        expect(cue()?.querySelector("video")).toBeVisible()
        expect(mocks.acquireAsset).toHaveBeenCalledWith(
          expect.objectContaining({ id: "clip" }), expect.objectContaining({ requestScope: link.requestScope })
        )
      }
      else expect(cue()?.querySelector("img")).toBeVisible()
      if (mocks.reducedMotion) {
        expect(mocks.alpha).not.toHaveBeenCalled()
        expect(mocks.acquireAsset).toHaveBeenCalledWith(
          expect.objectContaining({ id: "click-asset" }),
          expect.objectContaining({ stillPngOnly: true })
        )
      }
    })
  })
})
