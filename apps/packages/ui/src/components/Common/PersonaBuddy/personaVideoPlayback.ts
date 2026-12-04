import { PERSONA_VIDEO_FRAME_TIMEOUT_MS } from "./personaVisualTypes"

// 32×16, silent VP9. Left half is fully transparent, right half is white.
// Generated with the FFmpeg color, drawbox, format=rgba and colorkey filters.
const ALPHA_SAMPLE = "GkXfo59ChoEBQveBAULygQRC84EIQoKEd2VibUKHgQJChYECGFOAZwEAAAAAAAM0EU2bdLpNu4tTq4QVSalmU6yBoU27i1OrhBZUrmtTrIHYTbuMU6uEElTDZ1OsggEpTbuMU6uEHFO7a1OsggMe7AEAAAAAAABZAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAVSalmsirXsYMPQkBNgI1MYXZmNjIuMTIuMTAwV0GNTGF2ZjYyLjEyLjEwMESJiECPQAAAAAAAFlSua8yuAQAAAAAAAEPXgQFzxYjaxz72E1RVsZyBACK1nIN1bmSIgQCGhVZfVlA5g4EBI+ODhAnvIarglLCBILqBEJqBAlPAgQFVsIRVuYEBElTDZ0CAc3OgY8CAZ8iaRaOHRU5DT0RFUkSHjUxhdmY2Mi4xMi4xMDBzc9pjwItjxYjaxz72E1RVsWfIpUWjh0VOQ09ERVJEh5hMYXZjNjIuMjguMTAwIGxpYnZweC12cDlnyKFFo4hEVVJBVElPTkSHkzAwOjAwOjAxLjAwMDAwMDAwMAAfQ7Z1QWnngQCg4KGygQAAAIJJg0IAAfAA9gA4JBwYSgAAMGAAAAVb/+qR///oTIf////5LW2s////7dZbEAB1oammp+6BAaWigkmDQgAB8AD2ADgkHBhKAAAwYAAABH///tLmP//+2oAAAKCyoZOBAKcAhgBAkpwAUAAAAyAAABYkdaGWppTugQGlj4YAQJKcAFAAAAMgAAAWJPuC/1mgsqGTgQFNAIYAQJKcAE7gAAMgAAAWJHWhlqaU7oEBpY+GAECSnABO4AADIAAAFiT7gv9aoLKhk4EB9ACGAECSnABQAAADIAAAFiR1oZamlO6BAaWPhgBAkpwAUAAAAyAAABYk+4L/WaCyoZOBApsAhgBAkpwATUAAAyAAABYkdaGWppTugQGlj4YAQJKcAE1AAAMgAAAWJPuC/1mgsqGTgQNBAIYAQJKcAFAAAAMgAAAWJHWhlqaU7oEBpY+GAECSnABQAAADIAAAFiT7gv9aHFO7a5G7j7OBALeK94EB8YIBr/CBAw=="

/** Resolve only after a frame is available to present. */
export const waitForPersonaVideoFrame = (
  video: HTMLVideoElement,
  signal: AbortSignal
): Promise<void> => new Promise((resolve, reject) => {
  let frame: number | undefined
  const cleanup = () => {
    window.clearTimeout(timer)
    if (frame !== undefined) video.cancelVideoFrameCallback?.(frame)
    video.removeEventListener("loadeddata", check)
    video.removeEventListener("playing", check)
    video.removeEventListener("error", failed)
    signal.removeEventListener("abort", aborted)
  }
  const ready = () => {
    cleanup()
    resolve()
  }
  const failed = () => {
    cleanup()
    reject(new Error("video_decode_failed"))
  }
  const aborted = () => {
    cleanup()
    reject(new DOMException("Video presentation ended", "AbortError"))
  }
  const check = () => {
    if (video.readyState >= 2 && video.videoWidth > 0 && !video.paused) ready()
  }
  const timer = window.setTimeout(() => {
    cleanup()
    reject(new Error("video_stall"))
  }, PERSONA_VIDEO_FRAME_TIMEOUT_MS)
  if (signal.aborted) {
    aborted()
    return
  }
  signal.addEventListener("abort", aborted, { once: true })
  video.addEventListener("error", failed, { once: true })
  if (typeof video.requestVideoFrameCallback === "function") {
    frame = video.requestVideoFrameCallback(ready)
  } else {
    video.addEventListener("loadeddata", check)
    video.addEventListener("playing", check)
    check()
  }
})

let alphaProbe: Promise<boolean> | undefined

/** Cache a real decoded alpha check for the browser document. */
export const probePersonaVideoAlpha = (): Promise<boolean> =>
  alphaProbe ??= (async () => {
    const video = document.createElement("video")
    if (!video.canPlayType('video/webm; codecs="vp9"')) return false
    const bytes = Uint8Array.from(atob(ALPHA_SAMPLE), (char) => char.charCodeAt(0))
    const url = URL.createObjectURL(new Blob([bytes], { type: "video/webm" }))
    const controller = new AbortController()
    video.muted = true
    video.playsInline = true
    video.loop = true
    video.style.cssText = "position:fixed;left:0;top:0;width:1px;height:1px;opacity:0;pointer-events:none"
    video.setAttribute("aria-hidden", "true")
    video.src = url
    document.body.append(video)
    try {
      await Promise.all([waitForPersonaVideoFrame(video, controller.signal), video.play()])
      const canvas = document.createElement("canvas")
      canvas.width = 32
      canvas.height = 16
      const ctx = canvas.getContext("2d")
      if (!ctx) return false
      ctx.drawImage(video, 0, 0, 32, 16)
      return ctx.getImageData(4, 8, 1, 1).data[3] < 16
        && ctx.getImageData(24, 8, 1, 1).data[3] > 240
    } catch {
      return false
    } finally {
      controller.abort()
      video.pause()
      video.removeAttribute("src")
      video.load()
      video.remove()
      URL.revokeObjectURL(url)
    }
  })()
