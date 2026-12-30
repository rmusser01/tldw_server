export type VisualTarget = {
  ownerKey: string
  conversationId: string
  characterId: string
  isCurrent: () => boolean
}

type Permission = VisualTarget & { names: string[]; model: string }
let grant: Permission | null = null
const listeners = new Set<() => void>()

export function subscribeVisualStatePermission(listener: () => void) {
  listeners.add(listener)
  return () => {
    listeners.delete(listener)
  }
}

// Consent belongs to this open view. Neither history nor persisted settings can grant it.
export function permitVisualStates(
  target: VisualTarget,
  states: readonly string[],
  model: string
) {
  if (
    !target.isCurrent() ||
    !model ||
    !states.length ||
    states.length > 16 ||
    new Set(states).size !== states.length
  )
    throw new Error("invalid_visual_state_consent")
  const next = { ...target, names: [...states].sort(), model }
  grant = next
  listeners.forEach((listener) => listener())
  return () => {
    if (grant !== next) return
    grant = null
    listeners.forEach((listener) => listener())
  }
}

// An identical replacement is a new decision, even if it names the same model.
export function captureVisualStreamPermission() {
  const original = grant
  return () => !!original && grant === original && original.isCurrent()
}

export function wantsVisualStream(
  ownerKey: string,
  conversationId: string,
  characterId: string,
  model?: string
) {
  return (
    !!grant &&
    grant.ownerKey === ownerKey &&
    grant.conversationId === conversationId &&
    grant.characterId === characterId &&
    (model === undefined || grant.model === model) &&
    grant.isCurrent()
  )
}

export function canShareVisualStates(
  ownerKey: string,
  conversationId: string,
  characterId: string,
  states: readonly string[],
  model?: string
): boolean {
  const permission = grant
  return (
    !!permission &&
    wantsVisualStream(ownerKey, conversationId, characterId, model) &&
    states.length === permission.names.length &&
    [...states].sort().every((id, i) => id === permission.names[i])
  )
}
