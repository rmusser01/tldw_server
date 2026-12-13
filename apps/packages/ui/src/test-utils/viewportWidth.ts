import { afterEach, beforeEach } from "vitest"

/**
 * Render a test file at a given window width. The shared matchMedia stub
 * (vitest.setup.ts) answers width queries from window.innerWidth, which jsdom
 * leaves at 1024 px. Call at the top level of a file or inside a describe.
 */
export function setTestViewportWidth(width: number): void {
  let original = 1024
  beforeEach(() => {
    original = window.innerWidth
    Object.defineProperty(window, "innerWidth", { configurable: true, writable: true, value: width })
  })
  afterEach(() => {
    Object.defineProperty(window, "innerWidth", { configurable: true, writable: true, value: original })
  })
}
