// percentages, formatRecipe and randomMix are ported from
// soundglade/kokoro-voice-mixer (MIT), src/mixer/mix.ts.

export type MixVoice = { id: string; weight: number }

export const MAX_MIX_VOICES = 5
export const SPEED_MIN = 0.6
export const SPEED_MAX = 1.3
export const SPEED_STEP = 0.05
export const DEFAULT_SPEED = 0.9

const RANDOM_SPEEDS = [0.8, 0.85, 0.9, 0.95, 1]
const PART_PATTERN = /^([A-Za-z0-9_]+)(?:\((\d*\.?\d+)\))?$/

export const isMixVoiceId = (id?: string): boolean =>
  typeof id === "string" && id.startsWith("mix:")

/** Whole percentages that always add up to 100 (largest remainder). */
export function percentages(voices: MixVoice[]): number[] {
  const total = voices.reduce((sum, v) => sum + v.weight, 0)
  const exact = voices.map((v) => (v.weight / total) * 100)
  const rounded = exact.map(Math.floor)
  let missing = 100 - rounded.reduce((sum, n) => sum + n, 0)
  const byRemainder = exact
    .map((value, index) => ({ index, remainder: value - Math.floor(value) }))
    .sort((a, b) => b.remainder - a.remainder)
  for (const { index } of byRemainder) {
    if (missing <= 0) break
    rounded[index]++
    missing--
  }
  return rounded
}

/** "af_nicole+af_aoede(0.2)": weights relative to the strongest voice, which needs none. */
export function formatRecipe(voices: MixVoice[]): string {
  if (voices.length === 1) return voices[0].id
  const max = Math.max(...voices.map((v) => v.weight))
  return voices
    .map((v) => {
      const weight = Math.max(0.01, Number((v.weight / max).toFixed(2)))
      return weight === 1 ? v.id : `${v.id}(${weight})`
    })
    .join("+")
}

/** Inverse of formatRecipe; weights become integers 1-100. Returns [] for an invalid recipe. */
export function parseRecipe(recipe: string): MixVoice[] {
  const parts = recipe.split("+").map((p) => p.trim())
  if (parts.length > MAX_MIX_VOICES) return []
  const voices: MixVoice[] = []
  for (const part of parts) {
    const match = PART_PATTERN.exec(part)
    if (!match || voices.some((v) => v.id === match[1])) return []
    const weight = match[2] === undefined ? 1 : Number(match[2])
    if (!(weight > 0)) return []
    voices.push({ id: match[1], weight })
  }
  const max = Math.max(...voices.map((v) => v.weight))
  return voices.map((v) => ({
    id: v.id,
    weight: Math.max(1, Math.round((v.weight / max) * 100))
  }))
}

/** Moves the voice at `index` to the front; the base voice decides language. */
export function makeBase(voices: MixVoice[], index: number): MixVoice[] {
  if (index < 0 || index >= voices.length) return voices
  return [voices[index], ...voices.filter((_, i) => i !== index)]
}

/** Random base (weight 70-100) plus 1-2 others (15-60). `rand` returns [0, 1). */
export function randomMix(
  voiceIds: string[],
  rand: () => number = Math.random
): { voices: MixVoice[]; speed: number } {
  const int = (min: number, max: number) =>
    Math.floor(rand() * (max - min + 1)) + min
  const pool = [...voiceIds]
  const take = () => pool.splice(Math.floor(rand() * pool.length), 1)[0]
  const base = take()
  const others = Math.min(int(1, 2), pool.length)
  const voices: MixVoice[] = base ? [{ id: base, weight: int(70, 100) }] : []
  for (let i = 0; i < others; i++) voices.push({ id: take(), weight: int(15, 60) })
  return { voices, speed: RANDOM_SPEEDS[Math.floor(rand() * RANDOM_SPEEDS.length)] }
}
