import React, { StrictMode, useRef } from "react"
import { act, render } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"

import WaveformCanvas from "../WaveformCanvas"

const contexts: TestAudioContext[] = []
let boundElements: WeakSet<HTMLMediaElement>
let frames: Set<number>
let nextFrame = 0

function node(context: TestAudioContext) {
  return {
    context,
    connect: vi.fn((destination: { context: TestAudioContext }) => {
      if (destination.context !== context) {
        throw new DOMException("Cannot connect nodes from different audio contexts", "InvalidAccessError")
      }
    }),
    disconnect: vi.fn()
  }
}

class TestAudioContext {
  destination = node(this)
  close = vi.fn(async () => {})
  resume = vi.fn(async () => {})
  createAnalyser = vi.fn(() => ({
    ...node(this), fftSize: 0, frequencyBinCount: 2, getByteTimeDomainData: vi.fn()
  }))
  createMediaElementSource = vi.fn((element: HTMLMediaElement) => {
    if (boundElements.has(element)) {
      throw new DOMException("The media element already has a source", "InvalidStateError")
    }
    boundElements.add(element)
    return node(this)
  })
  createMediaStreamSource = vi.fn(() => node(this))
  constructor() { contexts.push(this) }
}

function Player({ active }: { active: boolean }) {
  const audio = useRef<HTMLAudioElement>(null)
  return <><audio ref={audio} /><WaveformCanvas audioRef={audio} active={active} /></>
}

beforeEach(() => {
  contexts.length = 0
  boundElements = new WeakSet()
  frames = new Set()
  vi.stubGlobal("AudioContext", TestAudioContext)
  vi.stubGlobal("requestAnimationFrame", () => {
    frames.add(++nextFrame)
    return nextFrame
  })
  vi.stubGlobal("cancelAnimationFrame", (id: number) => frames.delete(id))
  vi.spyOn(HTMLCanvasElement.prototype, "getContext").mockReturnValue({
    clearRect: vi.fn(), beginPath: vi.fn(), moveTo: vi.fn(), lineTo: vi.fn(), stroke: vi.fn()
  } as unknown as CanvasRenderingContext2D)
})

afterEach(() => {
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

it("retains the media element's source through StrictMode replay and pause/resume, then closes on exit", async () => {
  const view = render(<StrictMode><Player active /></StrictMode>)
  const [context] = contexts
  expect(contexts).toHaveLength(1)
  expect(context.createMediaElementSource).toHaveBeenCalledTimes(1)
  expect(frames.size).toBe(1)

  view.rerender(<StrictMode><Player active={false} /></StrictMode>)
  expect(frames.size).toBe(0)
  view.rerender(<StrictMode><Player active /></StrictMode>)
  expect(context.createMediaElementSource).toHaveBeenCalledTimes(1)
  expect(context.close).not.toHaveBeenCalled()
  expect(frames.size).toBe(1)

  view.unmount()
  await act(async () => {})
  expect(context.close).toHaveBeenCalledTimes(1)
  expect(frames.size).toBe(0)
})

it("disconnects a recording stream and closes its analyser context without stopping the caller's track", async () => {
  const stop = vi.fn()
  const stream = { getTracks: () => [{ stop }] } as unknown as MediaStream
  const view = render(<WaveformCanvas stream={stream} active />)
  const [context] = contexts
  const source = context.createMediaStreamSource.mock.results[0].value
  const analyser = context.createAnalyser.mock.results[0].value
  expect(source.connect).toHaveBeenCalledWith(analyser)
  expect(analyser.connect).not.toHaveBeenCalled()

  view.unmount()
  await act(async () => {})
  expect(source.disconnect).toHaveBeenCalled()
  expect(analyser.disconnect).toHaveBeenCalled()
  expect(context.close).toHaveBeenCalledTimes(1)
  expect(frames.size).toBe(0)
  expect(stop).not.toHaveBeenCalled()
})
