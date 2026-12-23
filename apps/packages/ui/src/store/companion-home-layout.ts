import type { CompanionHomeSurface } from "@/services/companion-home"

export type CompanionHomeCardId =
  | "inbox-preview"
  | "needs-attention"
  | "resume-work"
  | "goals-focus"
  | "recent-activity"
  | "reading-queue"

export type CompanionHomeLayoutCard = {
  id: CompanionHomeCardId
  title: string
  kind: "system" | "core"
  fixed: boolean
  visible: boolean
}

export type WebHomeZoneId =
  | "action-center"
  | "companions"
  | "continue-working"
  | "workspace-hub"
  | "system-health"

export type WebHomeZoneCard = {
  id: WebHomeZoneId
  title: string
  column: "primary" | "secondary"
  kind: "system" | "core"
  fixed: boolean
  visible: boolean
}

type StoredLayoutOverride<Id extends string> = {
  order: Id[]
  hidden: Id[]
}

const STORAGE_KEY_PREFIX = "tldw:companion-home-layout:"
const WEB_LAYOUT_STORAGE_KEY_PREFIX = "tldw:web-home-layout:"

export const DEFAULT_COMPANION_HOME_LAYOUT: CompanionHomeLayoutCard[] = [
  {
    id: "inbox-preview",
    title: "Inbox Preview",
    kind: "system",
    fixed: true,
    visible: true
  },
  {
    id: "needs-attention",
    title: "Needs Attention",
    kind: "system",
    fixed: true,
    visible: true
  },
  {
    id: "resume-work",
    title: "Resume Work",
    kind: "core",
    fixed: false,
    visible: true
  },
  {
    id: "goals-focus",
    title: "Goals / Focus",
    kind: "core",
    fixed: false,
    visible: true
  },
  {
    id: "recent-activity",
    title: "Recent Activity",
    kind: "core",
    fixed: false,
    visible: true
  },
  {
    id: "reading-queue",
    title: "Reading Queue",
    kind: "core",
    fixed: false,
    visible: true
  }
]

export const DEFAULT_WEB_HOME_LAYOUT: WebHomeZoneCard[] = [
  {
    id: "action-center",
    title: "Action Center",
    column: "primary",
    kind: "system",
    fixed: true,
    visible: true
  },
  {
    id: "companions",
    title: "Companions",
    column: "secondary",
    kind: "core",
    fixed: false,
    visible: true
  },
  {
    id: "continue-working",
    title: "Continue Working",
    column: "primary",
    kind: "core",
    fixed: false,
    visible: true
  },
  {
    id: "workspace-hub",
    title: "Workspace Hub",
    column: "secondary",
    kind: "core",
    fixed: false,
    visible: true
  },
  {
    id: "system-health",
    title: "System Health",
    column: "secondary",
    kind: "core",
    fixed: false,
    visible: true
  }
]

const sanitizeStoredOverride = <Id extends string>(
  value: unknown,
  allowedIds: readonly Id[]
): StoredLayoutOverride<Id> | null => {
  if (!value || typeof value !== "object") {
    return null
  }

  const record = value as Partial<StoredLayoutOverride<Id>>
  const order = Array.isArray(record.order)
    ? record.order.filter((id): id is Id => allowedIds.includes(id as Id))
    : []
  const hidden = Array.isArray(record.hidden)
    ? record.hidden.filter((id): id is Id => allowedIds.includes(id as Id))
    : []

  return { order, hidden }
}

const getStorageKey = (surface: CompanionHomeSurface): string =>
  `${STORAGE_KEY_PREFIX}${surface}`

const getWebLayoutStorageKey = (scope?: string | null): string =>
  `${WEB_LAYOUT_STORAGE_KEY_PREFIX}${scope?.trim() || "default"}`

const readRawStoredOverride = async <Id extends string>(
  key: string,
  allowedIds: readonly Id[]
): Promise<StoredLayoutOverride<Id> | null> => {
  try {
    if (typeof chrome !== "undefined" && chrome.storage?.local) {
      const result = await chrome.storage.local.get(key)
      return sanitizeStoredOverride(result[key], allowedIds)
    }
  } catch {
    // Fall back to localStorage below.
  }

  try {
    const raw = localStorage.getItem(key)
    return sanitizeStoredOverride(raw ? JSON.parse(raw) : null, allowedIds)
  } catch {
    return null
  }
}

const writeRawStoredOverride = async <Id extends string>(
  key: string,
  override: StoredLayoutOverride<Id>
): Promise<void> => {
  try {
    if (typeof chrome !== "undefined" && chrome.storage?.local) {
      await chrome.storage.local.set({ [key]: override })
      return
    }
  } catch {
    // Fall back to localStorage below.
  }

  try {
    localStorage.setItem(key, JSON.stringify(override))
  } catch {
    // Ignore persistence failures for local-only layout settings.
  }
}

const removeRawStoredOverride = async (key: string): Promise<void> => {
  try {
    if (typeof chrome !== "undefined" && chrome.storage?.local?.remove) {
      await chrome.storage.local.remove(key)
      return
    }
  } catch {
    // Fall back to localStorage below.
  }

  try {
    localStorage.removeItem(key)
  } catch {
    // Ignore cleanup failures.
  }
}

const buildLayoutFromOverride = <
  Id extends string,
  Card extends { id: Id; fixed: boolean; visible: boolean }
>(
  defaults: readonly Card[],
  override: StoredLayoutOverride<Id> | null
): Card[] => {
  const orderedIds = override?.order ?? []
  const hiddenIds = new Set(override?.hidden ?? [])
  const fixedCardIds = defaults.filter((card) => card.fixed).map((card) => card.id)
  const movableCardIds = defaults.filter((card) => !card.fixed).map((card) => card.id)
  const seen = new Set<Id>()
  const mergedMovableOrder = [...orderedIds, ...movableCardIds].filter((id) => {
    if (fixedCardIds.includes(id)) {
      return false
    }
    if (seen.has(id)) return false
    seen.add(id)
    return true
  })
  const mergedOrder = [...fixedCardIds, ...mergedMovableOrder]

  return mergedOrder.map((id) => {
    const card = defaults.find((entry) => entry.id === id)
    if (!card) {
      throw new Error(`Unknown home layout card id: ${id}`)
    }
    if (card.fixed) {
      return {
        ...card,
        visible: true
      }
    }
    return {
      ...card,
      visible: !hiddenIds.has(card.id)
    }
  })
}

const createStoredOverride = <
  Id extends string,
  Card extends { id: Id; fixed: boolean; visible: boolean }
>(
  layout: readonly Card[]
): StoredLayoutOverride<Id> => ({
  order: layout
    .map((card) => card.id)
    .filter((id, index, items) => items.indexOf(id) === index),
  hidden: layout
    .filter((card) => !card.fixed && !card.visible)
    .map((card) => card.id)
})

const DEFAULT_CARD_IDS = DEFAULT_COMPANION_HOME_LAYOUT.map((card) => card.id)
const DEFAULT_WEB_ZONE_IDS = DEFAULT_WEB_HOME_LAYOUT.map((card) => card.id)

export const loadCompanionHomeLayout = async (
  surface: CompanionHomeSurface
): Promise<CompanionHomeLayoutCard[]> => {
  const override = await readRawStoredOverride(
    getStorageKey(surface),
    DEFAULT_CARD_IDS
  )
  return buildLayoutFromOverride(DEFAULT_COMPANION_HOME_LAYOUT, override)
}

export const saveCompanionHomeLayout = async (
  surface: CompanionHomeSurface,
  layout: CompanionHomeLayoutCard[]
): Promise<void> => {
  await writeRawStoredOverride(getStorageKey(surface), createStoredOverride(layout))
}

export const loadWebHomeLayout = async (
  scope?: string | null
): Promise<WebHomeZoneCard[]> => {
  const override = await readRawStoredOverride(
    getWebLayoutStorageKey(scope),
    DEFAULT_WEB_ZONE_IDS
  )
  return buildLayoutFromOverride(DEFAULT_WEB_HOME_LAYOUT, override)
}

export const saveWebHomeLayout = async (
  layout: WebHomeZoneCard[],
  scope?: string | null
): Promise<void> => {
  await writeRawStoredOverride(
    getWebLayoutStorageKey(scope),
    createStoredOverride(layout)
  )
}

export const resetWebHomeLayout = async (
  scope?: string | null
): Promise<WebHomeZoneCard[]> => {
  await removeRawStoredOverride(getWebLayoutStorageKey(scope))
  return DEFAULT_WEB_HOME_LAYOUT.map((card) => ({ ...card }))
}

export const setCompanionHomeCardVisibility = <
  Id extends string,
  Card extends { id: Id; fixed: boolean; visible: boolean }
>(
  layout: Card[],
  cardId: Id,
  visible: boolean
): Card[] =>
  layout.map((card) =>
    card.id === cardId && !card.fixed
      ? {
          ...card,
          visible
        }
      : card.fixed
        ? {
            ...card,
            visible: true
          }
        : card
  )

export const moveCompanionHomeCard = <
  Id extends string,
  Card extends { id: Id; fixed: boolean; visible: boolean }
>(
  layout: Card[],
  cardId: Id,
  direction: "up" | "down"
): Card[] => {
  const currentIndex = layout.findIndex((card) => card.id === cardId)
  if (currentIndex === -1 || layout[currentIndex]?.fixed) {
    return layout
  }

  let targetIndex = -1
  if (direction === "up") {
    for (let index = currentIndex - 1; index >= 0; index -= 1) {
      if (!layout[index]?.fixed) {
        targetIndex = index
        break
      }
    }
  } else {
    for (let index = currentIndex + 1; index < layout.length; index += 1) {
      if (!layout[index]?.fixed) {
        targetIndex = index
        break
      }
    }
  }

  if (targetIndex === -1) {
    return layout
  }

  const nextLayout = [...layout]
  const [card] = nextLayout.splice(currentIndex, 1)
  nextLayout.splice(targetIndex, 0, card)
  return nextLayout
}
