import { describe, expect, it } from "vitest"
import { placeGuide } from "../TutorialGuide"

describe("avatar placement", () => {
  const bubble = new DOMRect(450, 250, 350, 180)
  it("points to a free edge even when the preferred side is blocked", () => {
    const target = new DOMRect(340, 300, 90, 48)
    const spot = placeGuide(target, bubble, 960, 680)
    expect(spot?.tipX).toBe(target.left)
    expect(spot?.tipY).toBe(324)
    expect(spot!.x + 72).toBeLessThan(target.left)
  })

  it("uses the inline portrait when no safe edge fits", () => {
    expect(placeGuide(new DOMRect(0, 0, 960, 680), bubble, 960, 680)).toBeNull()
    expect(placeGuide(new DOMRect(10, 20, 60, 40), bubble, 360, 650)).toBeNull()
  })

  it("prefers open space over a neighboring control and falls back when surrounded", () => {
    const target = new DOMRect(240, 120, 100, 60)
    const spot = placeGuide(target, bubble, 960, 680, (x) => x > 340)
    expect(spot?.tipX).toBe(240)
    expect(placeGuide(target, bubble, 960, 680, () => true)).toBeNull()
  })

  it("never parks outside the viewport or over the step and its controls", () => {
    for (let x = -25; x < 960; x += 55) {
      for (let y = -25; y < 680; y += 55) {
        const target = new DOMRect(x, y, 80, 60)
        const spot = placeGuide(target, bubble, 960, 680)
        if (!spot) continue
        expect(
          spot.x >= 0 && spot.x + 72 <= 960 && spot.y >= 0 && spot.y + 72 <= 680
        ).toBe(true)
        for (const box of [target, bubble]) {
          expect(
            spot.x >= box.right ||
              spot.x + 72 <= box.left ||
              spot.y >= box.bottom ||
              spot.y + 72 <= box.top
          ).toBe(true)
        }
      }
    }
  })
})
