import type { RpgEvent } from "@/services/tldw/rpg"

export const landscapes = {
  coast: {
    tiles: "....~~~^#",
    names: ["Sound", "Bight", "Shoals", "Banks", "Reach"]
  },
  hills: {
    tiles: "...^^^^~#",
    names: ["Peaks", "Pass", "Vale", "Ridge", "Crags"]
  },
  plains: {
    tiles: "......^~#",
    names: ["Fields", "Downs", "Prairie", "Steppe", "Heath"]
  }
}
const hooks = {
  low: [
    "Guide a lost courier home",
    "Mediate a dispute over a spring",
    "Find a missing surveyor",
    "Repair the warning bell",
    "Follow a trail of painted stones"
  ],
  high: [
    "Rescue hostages from raiders",
    "Hold a crossing against a siege",
    "Evacuate a crumbling shrine",
    "Break an ambush on the old road",
    "Stop a rival patrol before nightfall"
  ]
}
export type WorldOptions = {
  seed: string
  climate: keyof typeof landscapes
  danger: keyof typeof hooks
  count: number
}
type Site = {
  x: number
  y: number
  region: string
  settlement: string
  faction: string
  encounter: string
}
export type WorldDraft = { name: string; terrain: string[]; sites: Site[] }

// Integer arithmetic keeps a seed reproducible across browsers.
function sequence(seed: string) {
  let state = 2166136261
  for (const char of seed)
    state = Math.imul(state ^ char.codePointAt(0)!, 16777619)
  return (size: number) => {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0
    return Math.floor((state / 4294967296) * size)
  }
}

export function generateWorld({
  seed,
  climate,
  danger,
  count
}: WorldOptions): WorldDraft {
  if (!seed.trim() || !Number.isInteger(count) || count < 2 || count > 5)
    throw new Error("Choose a seed and two to five regions.")
  const next = sequence(seed.trim())
  const landscape = landscapes[climate]
  const draw = (pool: string[]) => pool.splice(next(pool.length), 1)[0]
  const titles = [
    "Amber",
    "Cinder",
    "Glass",
    "Wind",
    "Star",
    "Copper",
    "Moon",
    "Brine",
    "Iron",
    "Mist",
    "Snow",
    "Ember"
  ]
  const towns = [
    "Alder",
    "Lark",
    "Rowan",
    "Pearl",
    "Fox",
    "Gull",
    "Black",
    "Ash",
    "Red",
    "East"
  ]
  const trades = [
    "Keepers",
    "Riders",
    "Cartographers",
    "Wardens",
    "Couriers",
    "Outriders",
    "Shepherds"
  ]
  const ends = ["haven", "fall", "wick", "ford", "gate", "mere"]
  const encounters = [...hooks[danger]]
  const terrain = Array.from({ length: 7 }, () =>
    Array.from(
      { length: count * 3 },
      () => landscape.tiles[next(landscape.tiles.length)]
    )
  )
  const name = draw(titles) + " Marches"
  const sites: Site[] = []
  // One settlement per band. Carve a continuous road from the previous stop.
  let x = 0,
    y = 0
  terrain[0][0] = "."
  for (let band = 0; band < count; band++) {
    const goalX = band * 3 + 1 + next(2),
      goalY = 1 + next(5)
    while (x < goalX) terrain[y][++x] = "."
    while (y !== goalY) {
      y += Math.sign(goalY - y)
      terrain[y][x] = "."
    }
    const prefix = draw(titles)
    sites.push({
      x,
      y,
      region: prefix + " " + landscape.names[next(landscape.names.length)],
      settlement: draw(towns) + ends[next(ends.length)],
      faction: prefix + " " + draw(trades),
      encounter: draw(encounters)
    })
  }
  return { name, terrain: terrain.map((row) => row.join("")), sites }
}

export const siteFields = {
  region: 26,
  settlement: 30,
  faction: 70,
  encounter: 260
}
export const siteKeys = Object.keys(siteFields) as (keyof typeof siteFields)[]

export function validWorld(world: WorldDraft) {
  return (
    !!world.name.trim() &&
    world.name.length <= 120 &&
    world.sites.every((site) =>
      siteKeys.every(
        (key) => site[key].trim() && site[key].length <= siteFields[key]
      )
    )
  )
}

export function worldEvents(world: WorldDraft): RpgEvent[] {
  const atlas_id = world.name.trim()
  return [
    {
      event_type: "atlas.set",
      event_payload: { atlas_id, terrain: world.terrain }
    },
    ...world.sites.map(({ x, y, region, settlement, faction, encounter }) => ({
      event_type: "atlas.marked",
      event_payload: {
        atlas_id,
        x,
        y,
        public: false,
        label: region.trim() + " · " + settlement.trim(),
        note: faction.trim() + " — " + encounter.trim()
      }
    }))
  ]
}
