import { describe, it, expect } from "vitest"
import { generateWorld, worldEvents, validWorld } from "../world-generator"

const options = {
  seed: "salt",
  climate: "coast",
  danger: "high",
  count: 3
} as const

describe("generated atlas", () => {
  it("repeats the preview and responds to each preference", () => {
    const world = generateWorld(options)
    expect(generateWorld({ ...options })).toEqual(world)
    expect(generateWorld({ ...options, seed: "south" })).not.toEqual(world)
    expect(generateWorld({ ...options, climate: "hills" }).terrain).not.toEqual(
      world.terrain
    )
    expect(
      generateWorld({ ...options, danger: "low" }).sites[0].encounter
    ).not.toEqual(world.sites[0].encounter)
    expect(validWorld({ ...world, name: "  " })).toBe(false)
    expect(
      validWorld({
        ...world,
        sites: world.sites.map((s) => ({ ...s, faction: " " }))
      })
    ).toBe(false)
  })
  it("connects every private settlement to the party across seeds and sizes", () => {
    for (let i = 0; i < 100; i++) {
      const count = 2 + (i % 4)
      const world = generateWorld({ ...options, seed: "潮" + i, count })
      const reached = new Set(["0,0"])
      const todo = [[0, 0]]
      while (todo.length) {
        const [x, y] = todo.pop()!
        for (const [a, b] of [
          [x - 1, y],
          [x + 1, y],
          [x, y + 1],
          [x, y - 1]
        ]) {
          const key = a + "," + b
          if (
            reached.has(key) ||
            ![".", "^", "~"].includes(world.terrain[b]?.[a])
          )
            continue
          reached.add(key)
          todo.push([a, b])
        }
      }
      expect(validWorld(world)).toBe(true)
      expect(new Set(world.sites.map((s) => s.region)).size).toBe(count)
      expect(new Set(world.sites.map((s) => s.settlement)).size).toBe(count)
      const events = worldEvents(world)
      expect(events).toHaveLength(count + 1)
      for (const [n, site] of world.sites.entries()) {
        expect(reached.has(site.x + "," + site.y)).toBe(true)
        expect(events[n + 1].event_payload).toMatchObject({
          public: false,
          x: site.x,
          y: site.y
        })
      }
    }
  })
})
