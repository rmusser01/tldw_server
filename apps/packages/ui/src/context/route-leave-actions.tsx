import React from "react"

// Only the current page may attach work to its own leave decision.
export type LeaveActions = {
  guarding: boolean
  pending: { destination: string; commit: () => boolean } | null
  settling: boolean
}

export const RouteLeaveActions = React.createContext<React.MutableRefObject<LeaveActions> | null>(null)

export function RouteLeaveScope({ children }: React.PropsWithChildren) {
  const actions = React.useRef<LeaveActions>({ guarding: false, pending: null, settling: false })
  return <RouteLeaveActions.Provider value={actions}>{children}</RouteLeaveActions.Provider>
}
