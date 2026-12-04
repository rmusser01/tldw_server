import { useEffect, useMemo, useState, useSyncExternalStore } from "react"

import {
  createPersonaCompanionEngine,
  type PersonaCompanionEngine,
  type PersonaCompanionInput,
  type PersonaCompanionReactionTrigger,
  type PersonaCompanionRuntime,
  type PersonaCompanionSnapshot
} from "./personaCompanionEngine"
import type { PersonaVisualVideoPresentation } from "./personaVisualTypes"

export type UsePersonaCompanionInput = PersonaCompanionInput & {
  runtime?: PersonaCompanionRuntime
}

export type PersonaCompanionController = {
  snapshot: PersonaCompanionSnapshot
  react: (trigger: PersonaCompanionReactionTrigger) => boolean
  completeAction: (actionToken: number, succeeded: boolean) => void
  videoActionPresented: PersonaCompanionEngine["videoActionPresented"]
  videoActionRetrying: PersonaCompanionEngine["videoActionRetrying"]
  videoActionUsingFallback: PersonaCompanionEngine["videoActionUsingFallback"]
}

const INITIAL_SNAPSHOT: PersonaCompanionSnapshot = Object.freeze({
  generation: 0,
  phase: "idle",
  actionToken: null,
  requestedState: "idle",
  facing: "right",
  transientOffsetX: 0,
  suspension: "none"
})

const createHookStore = () => {
  let engine: PersonaCompanionEngine | null = null
  let snapshot = INITIAL_SNAPSHOT
  let unsubscribeEngine: (() => void) | null = null
  const listeners = new Set<() => void>()
  const publish = (next: PersonaCompanionSnapshot) => {
    if (next === snapshot) return
    snapshot = next
    listeners.forEach((listener) => listener())
  }

  return {
    attach(nextEngine: PersonaCompanionEngine) {
      unsubscribeEngine?.()
      engine = nextEngine
      unsubscribeEngine = nextEngine.subscribe(() =>
        publish(nextEngine.getSnapshot())
      )
    },
    detach(expectedEngine: PersonaCompanionEngine) {
      if (engine !== expectedEngine) return
      unsubscribeEngine?.()
      unsubscribeEngine = null
      engine = null
    },
    update(input: PersonaCompanionInput) {
      engine?.update(input)
    },
    react: (trigger: PersonaCompanionReactionTrigger) =>
      engine?.react(trigger) ?? false,
    completeAction: (actionToken: number, succeeded: boolean) =>
      engine?.completeAction(actionToken, succeeded),
    videoActionPresented: (generation: number, actionToken: number, presentation: PersonaVisualVideoPresentation) =>
      engine?.videoActionPresented(generation, actionToken, presentation),
    videoActionRetrying: (generation: number, actionToken: number) =>
      engine?.videoActionRetrying(generation, actionToken),
    videoActionUsingFallback: (generation: number, actionToken: number) =>
      engine?.videoActionUsingFallback(generation, actionToken),
    subscribe(listener: () => void) {
      listeners.add(listener)
      return () => listeners.delete(listener)
    },
    getSnapshot: () => snapshot
  }
}

export const usePersonaCompanion = ({
  runtime,
  ...input
}: UsePersonaCompanionInput): PersonaCompanionController => {
  const [store] = useState(createHookStore)

  useEffect(() => {
    const engine = createPersonaCompanionEngine(runtime)
    store.attach(engine)
    return () => {
      store.detach(engine)
      engine.dispose()
    }
  }, [runtime, store])

  useEffect(() => store.update(input), [input, store])

  const snapshot = useSyncExternalStore(
    store.subscribe,
    store.getSnapshot,
    store.getSnapshot
  )

  return useMemo(
    () => ({
      snapshot,
      react: store.react,
      completeAction: store.completeAction,
      videoActionPresented: store.videoActionPresented,
      videoActionRetrying: store.videoActionRetrying,
      videoActionUsingFallback: store.videoActionUsingFallback
    }),
    [snapshot, store]
  )
}
