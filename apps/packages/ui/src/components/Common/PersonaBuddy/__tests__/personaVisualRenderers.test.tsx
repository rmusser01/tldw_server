import React from "react"
import { act, cleanup, fireEvent, render, screen, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest"

import {
  asPersonaVisualCustomStateId,
  type PersonaVideoManifest,
  type PersonaVisualAsset,
  type PersonaVisualPack
} from "@/types/persona-visuals"

import {
  canRenderPersonaVisualPack,
  getPersonaVisualRenderer,
  PersonaVisualRendererHost
} from "../personaVisualRenderers"

const assetLoader = vi.hoisted(() => vi.fn())
const videoPlayback = vi.hoisted(() => ({
  probePersonaVideoAlpha: vi.fn(async () => true),
  waitForPersonaVideoFrame: vi.fn()
}))

vi.mock("../personaVideoPlayback", () => videoPlayback)

vi.mock("@/services/persona-visual-assets", () => ({
  acquirePersonaVisualAsset: assetLoader,
  PERSONA_VIDEO_MAX_BYTES: 64 * 1024 * 1024
}))

beforeEach(() => {
  videoPlayback.probePersonaVideoAlpha.mockClear()
  videoPlayback.waitForPersonaVideoFrame.mockReset().mockResolvedValue(undefined)
  assetLoader.mockReset().mockImplementation(async (asset: PersonaVisualAsset) => ({
    url: `blob:${asset.id}`,
    mimeType: asset.mime_type,
    release: vi.fn()
  }))
})

const buildAsset = (
  id: string,
  overrides: Partial<PersonaVisualAsset> = {}
): PersonaVisualAsset => ({
  id,
  pack_id: "pack-1",
  persona_id: "persona-1",
  asset_role: "frame",
  storage_key: `persona-1/pack-1/${id}`,
  url: `/assets/${id}.png`,
  original_filename: `${id}.png`,
  mime_type: "image/png",
  byte_size: 1,
  checksum_sha256: "0".repeat(64),
  width: null,
  height: null,
  duration_ms: null,
  provenance: "uploaded",
  created_at: "2026-08-23T00:00:00Z",
  last_modified: "2026-08-23T00:00:00Z",
  version: 1,
  ...overrides
})

const buildPack = (
  overrides: Partial<PersonaVisualPack> = {}
): PersonaVisualPack => ({
  id: "pack-1",
  persona_id: "persona-1",
  user_id: "user-1",
  title: "Sprite Buddy",
  renderer_type: "sprite_frames",
  status: "active",
  manifest_version: 1,
  manifest: {
    manifest_version: 1,
    renderer_type: "sprite_frames",
    states: {
      idle: { animation_id: "idle" }
    },
    animations: {
      idle: {
        frames: [{ asset_id: "idle-1" }]
      }
    }
  },
  companion_behavior: null,
  review: null,
  parent_pack_id: null,
  revision_number: 1,
  provenance: "uploaded",
  active_at: "2026-08-23T00:00:00Z",
  assets: [],
  assets_by_id: {
    "idle-1": buildAsset("idle-1", { width: 32, height: 32 })
  },
  created_at: "2026-08-23T00:00:00Z",
  last_modified: "2026-08-23T00:00:00Z",
  version: 1,
  ...overrides
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe("persona visual renderer registry", () => {
  it("registers sprites and reviewed transparent video", () => {
    expect(getPersonaVisualRenderer("sprite_frames")).toEqual(
      expect.objectContaining({ rendererType: "sprite_frames" })
    )
    expect(getPersonaVisualRenderer("live2d")).toBeNull()
    expect(getPersonaVisualRenderer("video_clips")?.rendererType).toBe("video_clips")
    expect(getPersonaVisualRenderer("__proto__")).toBeNull()
  })

  it("reports renderability from the registered renderer", () => {
    expect(canRenderPersonaVisualPack(buildPack())).toBe(true)
    expect(
      canRenderPersonaVisualPack(
        buildPack({
          renderer_type: "live2d",
          manifest: {
            ...buildPack().manifest,
            renderer_type: "live2d"
          }
        })
      )
    ).toBe(false)
    expect(
      canRenderPersonaVisualPack(
        buildPack({
          assets_by_id: {
            "other-asset": buildAsset("other-asset")
          }
        })
      )
    ).toBe(false)
  })

  it("normalizes legacy asset_ids before checking renderability", () => {
    const basePack = buildPack()

    expect(
      canRenderPersonaVisualPack(
        buildPack({
          manifest: {
            ...basePack.manifest,
            animations: {
              idle: {
                asset_ids: [" idle-1 "]
              }
            }
          }
        })
      )
    ).toBe(true)
  })

  it("reports atlas-backed sprite frame packs as renderable", () => {
    const basePack = buildPack()

    expect(
      canRenderPersonaVisualPack({
        ...basePack,
        manifest: {
          ...basePack.manifest,
          animations: {
            idle: {
              frames: [
                {
                  asset_id: "idle-1",
                  region: { x: 0, y: 0, width: 16, height: 16 }
                }
              ]
            }
          }
        }
      })
    ).toBe(true)
  })

  it("keeps renderability coarse so atlas region errors can be reported", () => {
    const basePack = buildPack()

    expect(
      canRenderPersonaVisualPack({
        ...basePack,
        manifest: {
          ...basePack.manifest,
          animations: {
            idle: {
              frames: [
                {
                  asset_id: "idle-1",
                  region: { x: 0, y: 0, width: 0, height: 16 }
                }
              ]
            }
          }
        }
      })
    ).toBe(true)
  })

  it("renders sprite frame packs through the registered component", async () => {
    const onRenderError = vi.fn()

    render(
      <PersonaVisualRendererHost
        pack={buildPack()}
        requestedState="idle"
        generation={1}
        reducedMotion={false}
        fallbackLabel="Buddy"
        onRenderError={onRenderError}
      />
    )

    expect(await screen.findByTestId("persona-visual-frame")).toHaveAttribute(
      "src",
      "blob:idle-1"
    )
    expect(onRenderError).toHaveBeenCalledWith(null)
  })

  it("renders sprite atlas regions through the registered sprite frame renderer", async () => {
    const onRenderError = vi.fn()

    render(
      <PersonaVisualRendererHost
        pack={buildPack({
          manifest: {
            ...buildPack().manifest,
            animations: {
              idle: {
                frames: [
                  {
                    asset_id: "sheet-1",
                    region: { x: 16, y: 8, width: 24, height: 32 }
                  }
                ]
              }
            }
          },
          assets_by_id: {
            "sheet-1": buildAsset("sheet-1", {
              asset_role: "sprite_sheet",
              url: "/assets/sheet.png",
              width: 96,
              height: 64
            })
          }
        })}
        requestedState="idle"
        generation={1}
        reducedMotion={false}
        fallbackLabel="Buddy"
        onRenderError={onRenderError}
      />
    )

    expect(await screen.findByTestId("persona-visual-frame")).toHaveStyle({
      backgroundImage: "url(blob:sheet-1)",
      backgroundPosition: "-16px -8px",
      backgroundSize: "96px 64px",
      width: "24px",
      height: "32px"
    })
    expect(onRenderError).toHaveBeenCalledWith(null)
  })

  it("mounts supported renderers so they can report render errors", () => {
    const onRenderError = vi.fn()

    render(
      <PersonaVisualRendererHost
        pack={buildPack({
          assets_by_id: {
            "other-asset": buildAsset("other-asset")
          }
        })}
        requestedState="idle"
        generation={1}
        reducedMotion={false}
        fallbackLabel="Buddy"
        onRenderError={onRenderError}
      />
    )

    expect(screen.getByText("Buddy")).toBeInTheDocument()
    expect(screen.queryByTestId("persona-visual-frame")).not.toBeInTheDocument()
    expect(onRenderError).toHaveBeenCalledWith("missing_asset")
  })

  it("keeps unsupported sprite atlas regions fail-soft through the registered renderer", () => {
    const onRenderError = vi.fn()

    render(
      <PersonaVisualRendererHost
        pack={buildPack({
          manifest: {
            ...buildPack().manifest,
            animations: {
              idle: {
                frames: [
                  {
                    asset_id: "sheet-1",
                    region: { x: 80, y: 0, width: 32, height: 32 }
                  }
                ]
              }
            }
          },
          assets_by_id: {
            "sheet-1": buildAsset("sheet-1", {
              asset_role: "sprite_sheet",
              url: "/assets/sheet.png",
              width: 96,
              height: 64
            })
          }
        })}
        requestedState="idle"
        generation={1}
        reducedMotion={false}
        fallbackLabel="Buddy"
        onRenderError={onRenderError}
      />
    )

    expect(screen.getByText("Buddy")).toBeInTheDocument()
    expect(screen.queryByTestId("persona-visual-frame")).not.toBeInTheDocument()
    expect(onRenderError).toHaveBeenCalledWith("unsupported_region")
  })

  it("falls back for unsupported renderer packs", () => {
    const unsupportedPack = buildPack({
      renderer_type: "live2d",
      manifest: {
        ...buildPack().manifest,
        renderer_type: "live2d"
      }
    })

    render(
      <PersonaVisualRendererHost
        pack={unsupportedPack}
        requestedState="idle"
        generation={1}
        reducedMotion={false}
        fallbackLabel="Buddy"
      />
    )

    expect(screen.getByText("Buddy")).toBeInTheDocument()
    expect(screen.queryByTestId("persona-visual-frame")).not.toBeInTheDocument()
  })
})

const videoPack = () => {
  const sprite = buildPack()
  return buildPack({
    renderer_type: "video_clips",
    manifest: {
      renderer_type: "video_clips",
      manifest_version: 1,
      states: { idle: { animation_id: "idle" } },
      animations: { idle: { asset_id: "clip", loop: true, alignment: { baseline: 0.9 } } },
      fallback_manifest: sprite.manifest
    } as unknown as PersonaVisualPack["manifest"],
    assets_by_id: {
      ...sprite.assets_by_id,
      clip: buildAsset("clip", { url: "/assets/clip.webm", mime_type: "video/webm" })
    }
  })
}

it("renders a sprite until the authenticated video presents a frame", async () => {
  const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined)
  vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined)
  vi.spyOn(HTMLMediaElement.prototype, "load").mockImplementation(() => undefined)
  let present!: () => void
  videoPlayback.waitForPersonaVideoFrame.mockImplementation(() => new Promise<void>((resolve) => {
    present = resolve
  }))
  render(<PersonaVisualRendererHost
    pack={videoPack()} requestedState="idle" generation={1}
    reducedMotion={false} fallbackLabel="Migu"
  />)
  await waitFor(() => expect(play).toHaveBeenCalledTimes(1))
  expect(screen.getByRole("img", { name: "Migu" })).toBeVisible()
  const video = screen.getByTestId("persona-buddy-video") as HTMLVideoElement
  expect(video).not.toBeVisible()
  expect(video.getAttribute("src")).toBe("blob:clip")
  expect(video.muted && video.playsInline && !video.controls).toBe(true)
  await act(async () => present())
  expect(video).toBeVisible()
})

it("keeps the PNG and bypasses the probe and video fetch with reduced motion", async () => {
  render(<PersonaVisualRendererHost
    pack={videoPack()} requestedState="idle" generation={1}
    reducedMotion fallbackLabel="Migu"
  />)
  expect(await screen.findByRole("img", { name: "Migu" })).toBeVisible()
  expect(videoPlayback.probePersonaVideoAlpha).not.toHaveBeenCalled()
  expect(assetLoader.mock.calls.every(([asset]) => asset.mime_type === "image/png")).toBe(true)
  expect(screen.queryByTestId("persona-buddy-video")).toBeNull()
})

it("discards first-frame work from a previous generation even when the next action uses the same clip", async () => {
  const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined)
  vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined)
  vi.spyOn(HTMLMediaElement.prototype, "load").mockImplementation(() => undefined)
  const frames: { resolve: () => void; signal: AbortSignal }[] = []
  videoPlayback.waitForPersonaVideoFrame.mockImplementation((_video, signal) => new Promise<void>((resolve) => {
    frames.push({ resolve, signal })
  }))
  const pack = videoPack()
  const firstPresentation = vi.fn()
  const firstComplete = vi.fn()
  const nextPresentation = vi.fn()
  const nextComplete = vi.fn()
  const view = render(<PersonaVisualRendererHost pack={pack} requestedState="idle" generation={1} actionToken={12}
    reducedMotion={false} fallbackLabel="Migu" onVideoPresented={firstPresentation} onComplete={firstComplete} />)
  await waitFor(() => expect(play).toHaveBeenCalledTimes(1))
  const obsolete = screen.getByTestId("persona-buddy-video")
  view.rerender(<PersonaVisualRendererHost pack={pack} requestedState="idle" generation={2} actionToken={13}
    reducedMotion={false} fallbackLabel="Migu" onVideoPresented={nextPresentation} onComplete={nextComplete} />)
  await waitFor(() => expect(play).toHaveBeenCalledTimes(2))
  expect(frames[0].signal.aborted).toBe(true)
  await act(async () => {
    frames[0].resolve()
    fireEvent.ended(obsolete)
  })
  expect(firstPresentation).not.toHaveBeenCalled()
  expect(firstComplete).not.toHaveBeenCalled()
  expect(nextPresentation).not.toHaveBeenCalled()
  expect(nextComplete).not.toHaveBeenCalled()
  const video = screen.getByTestId("persona-buddy-video")
  expect(video).not.toBeVisible()
  Object.defineProperties(video, {
    duration: { value: 1.25 },
    currentTime: { value: 0.1 }
  })
  await act(async () => frames[1].resolve())
  expect(nextPresentation).toHaveBeenCalledExactlyOnceWith({ durationMs: 1250, elapsedMs: 100 })
  expect(video).toBeVisible()
  expect(video).not.toHaveAttribute("loop")
  await act(async () => { fireEvent.ended(video) })
  expect(nextComplete).toHaveBeenCalledTimes(1)
})

it("keeps an already presented semantic clip playing through a same-state generation change", async () => {
  const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined)
  vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined)
  vi.spyOn(HTMLMediaElement.prototype, "load").mockImplementation(() => undefined)
  const pack = videoPack()
  const view = render(<PersonaVisualRendererHost pack={pack} requestedState="idle" generation={1}
    reducedMotion={false} fallbackLabel="Migu" />)
  await waitFor(() => expect(screen.getByTestId("persona-buddy-video")).toBeVisible())
  const video = screen.getByTestId("persona-buddy-video")
  view.rerender(<PersonaVisualRendererHost pack={pack} requestedState="idle" generation={2}
    reducedMotion={false} fallbackLabel="Migu" />)
  await act(async () => {})
  expect(screen.getByTestId("persona-buddy-video")).toBe(video)
  expect(video).toBeVisible()
  expect(play).toHaveBeenCalledTimes(1)
})

it("keeps a previous painted clip visible without letting its end complete the next action", async () => {
  vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined)
  vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined)
  vi.spyOn(HTMLMediaElement.prototype, "load").mockImplementation(() => undefined)
  const completePrevious = vi.fn()
  const completeNext = vi.fn()
  const releasePrevious = vi.fn()
  const pack = videoPack()
  const view = render(<PersonaVisualRendererHost pack={pack} requestedState="idle" generation={1} actionToken={42}
    reducedMotion={false} fallbackLabel="Migu" onComplete={completePrevious} />)
  await waitFor(() => expect(screen.getByTestId("persona-buddy-video")).toBeVisible())
  const previous = screen.getByTestId("persona-buddy-video")
  let presentRaster!: () => void
  assetLoader.mockImplementationOnce(() => new Promise((resolve) => {
    presentRaster = () => resolve({ url: "blob:next-fallback", mimeType: "image/png", release: releasePrevious })
  }))
  view.rerender(<PersonaVisualRendererHost pack={pack} requestedState="idle" generation={2} actionToken={43}
    reducedMotion={false} fallbackLabel="Migu" onComplete={completeNext} />)
  expect(previous).toBeVisible()
  await act(async () => { fireEvent.ended(previous) })
  expect(completePrevious).not.toHaveBeenCalled()
  expect(completeNext).not.toHaveBeenCalled()

  await act(async () => presentRaster())
  const current = screen.getByTestId("persona-buddy-video")
  expect(current).not.toBe(previous)
  expect(current).toBeVisible()
  await act(async () => { fireEvent.ended(current) })
  expect(completeNext).toHaveBeenCalledTimes(1)
})

it("retries a retained same-state clip once and leaves the fallback visible after another stall", async () => {
  const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined)
  vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined)
  vi.spyOn(HTMLMediaElement.prototype, "load").mockImplementation(() => undefined)
  const pack = videoPack()
  const failed = vi.fn()
  const view = render(<PersonaVisualRendererHost pack={pack} requestedState="idle" generation={1}
    reducedMotion={false} fallbackLabel="Migu" onFailure={failed} />)
  await waitFor(() => expect(screen.getByTestId("persona-buddy-video")).toBeVisible())
  const video = screen.getByTestId("persona-buddy-video")
  view.rerender(<PersonaVisualRendererHost pack={pack} requestedState="idle" generation={2}
    reducedMotion={false} fallbackLabel="Migu" onFailure={failed} />)
  await act(async () => { fireEvent.stalled(video) })
  expect(screen.getByTestId("persona-buddy-video")).toBe(video)
  expect(play).toHaveBeenCalledTimes(2)

  await act(async () => { fireEvent.stalled(video) })
  expect(failed).toHaveBeenCalledExactlyOnceWith("video_playback_failed")
  expect(screen.queryByTestId("persona-buddy-video")).not.toBeInTheDocument()
  expect(screen.getByRole("img", { name: "Migu" })).toBeVisible()
  view.rerender(<PersonaVisualRendererHost pack={pack} requestedState="idle" generation={3}
    reducedMotion={false} fallbackLabel="Migu" onFailure={failed} />)
  await act(async () => {})
  expect(play).toHaveBeenCalledTimes(2)
})

it("completes the raster action after a decode error and on another invocation of the corrupt clip", async () => {
  const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined)
  vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined)
  vi.spyOn(HTMLMediaElement.prototype, "load").mockImplementation(() => undefined)
  const pack = videoPack()
  const onVideoFallback = vi.fn()
  const onComplete = vi.fn()
  const onFailure = vi.fn()
  const action = (generation: number) => <PersonaVisualRendererHost pack={pack}
    requestedState="idle" generation={generation} actionToken={generation}
    reducedMotion={false} fallbackLabel="Migu" onVideoFallback={onVideoFallback}
    onComplete={onComplete} onFailure={onFailure} />
  const view = render(action(1))
  await waitFor(() => expect(screen.getByTestId("persona-buddy-video")).toBeVisible())
  await act(async () => { fireEvent.error(screen.getByTestId("persona-buddy-video")) })
  expect(onVideoFallback).toHaveBeenCalledTimes(1)
  await waitFor(() => expect(onComplete).toHaveBeenCalledTimes(1))
  expect(screen.getByRole("img", { name: "Migu" })).toBeVisible()

  view.rerender(action(2))
  await waitFor(() => expect(onComplete).toHaveBeenCalledTimes(2))
  expect(onVideoFallback).toHaveBeenCalledTimes(2)
  expect(onFailure).not.toHaveBeenCalled()
  expect(play).toHaveBeenCalledTimes(1)
})

it("reports a video-only action as failed while keeping the idle raster visible", async () => {
  vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined)
  vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined)
  vi.spyOn(HTMLMediaElement.prototype, "load").mockImplementation(() => undefined)
  const pack = videoPack()
  const state = asPersonaVisualCustomStateId("reaction.click")
  const manifest = pack.manifest as unknown as PersonaVideoManifest
  manifest.states[state] = { animation_id: "idle" }
  const onFailure = vi.fn()
  const onVideoFallback = vi.fn()
  const onComplete = vi.fn()
  render(<PersonaVisualRendererHost pack={pack} requestedState={state} generation={1} actionToken={1}
    reducedMotion={false} fallbackLabel="Migu" onVideoFallback={onVideoFallback}
    onComplete={onComplete} onFailure={onFailure} />)
  await waitFor(() => expect(screen.getByTestId("persona-buddy-video")).toBeVisible())
  await act(async () => { fireEvent.error(screen.getByTestId("persona-buddy-video")) })
  expect(onFailure).toHaveBeenCalledExactlyOnceWith("video_playback_failed")
  expect(onVideoFallback).not.toHaveBeenCalled()
  expect(onComplete).not.toHaveBeenCalled()
  expect(screen.getByRole("img", { name: "Migu" })).toBeVisible()
})

it("stops waiting for a native frame when the engine requests the raster action", async () => {
  const play = vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined)
  vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined)
  vi.spyOn(HTMLMediaElement.prototype, "load").mockImplementation(() => undefined)
  let frameSignal: AbortSignal | undefined
  videoPlayback.waitForPersonaVideoFrame.mockImplementation((_video, signal) => {
    frameSignal = signal
    return new Promise<void>(() => undefined)
  })
  const pack = videoPack()
  const onComplete = vi.fn()
  const view = render(<PersonaVisualRendererHost pack={pack} requestedState="idle" generation={1}
    actionToken={1} reducedMotion={false} fallbackLabel="Migu" onComplete={onComplete} />)
  await waitFor(() => expect(frameSignal).toBeDefined())
  view.rerender(<PersonaVisualRendererHost pack={pack} requestedState="idle" generation={2} actionToken={2}
    rasterFallback reducedMotion={false} fallbackLabel="Migu" onComplete={onComplete} />)
  await waitFor(() => expect(onComplete).toHaveBeenCalledTimes(1))
  expect(frameSignal?.aborted).toBe(true)
  expect(screen.queryByTestId("persona-buddy-video")).not.toBeInTheDocument()
  expect(play).toHaveBeenCalledTimes(1)
})

it("reports a late native retry and the first frame of the resumed action", async () => {
  vi.spyOn(HTMLMediaElement.prototype, "play").mockResolvedValue(undefined)
  vi.spyOn(HTMLMediaElement.prototype, "pause").mockImplementation(() => undefined)
  vi.spyOn(HTMLMediaElement.prototype, "load").mockImplementation(() => undefined)
  const onVideoRetry = vi.fn()
  const onVideoPresented = vi.fn()
  let presentRetry!: () => void
  videoPlayback.waitForPersonaVideoFrame
    .mockImplementationOnce(async (video) => {
      Object.defineProperty(video, "duration", { value: 1 })
    })
    .mockImplementationOnce(() => new Promise<void>((resolve) => { presentRetry = resolve }))
  render(<PersonaVisualRendererHost pack={videoPack()} requestedState="idle" generation={1} actionToken={51}
    reducedMotion={false} fallbackLabel="Migu" onVideoRetry={onVideoRetry} onVideoPresented={onVideoPresented} />)
  await waitFor(() => expect(screen.getByTestId("persona-buddy-video")).toBeVisible())
  const video = screen.getByTestId("persona-buddy-video") as HTMLVideoElement
  video.currentTime = 0.95
  await act(async () => { fireEvent.stalled(video) })
  expect(onVideoRetry).toHaveBeenCalledTimes(1)
  expect(onVideoPresented).toHaveBeenCalledTimes(1)
  expect(video).not.toBeVisible()

  await act(async () => presentRetry())
  expect(video).toBeVisible()
  expect(onVideoPresented).toHaveBeenNthCalledWith(2, { durationMs: 1000, elapsedMs: 950 })
})
