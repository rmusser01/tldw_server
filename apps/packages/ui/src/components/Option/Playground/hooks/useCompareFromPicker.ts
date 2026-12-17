import React from "react"

/**
 * The model picker's "Compare with another model…": turns Compare on (and says so) only when it
 * is off, and opens Add models every time. `addModelsRequest` feeds CompareToggle's openAddModelsRequest.
 */
export function useCompareFromPicker({ active, toggle, announce }: {
  active: boolean
  toggle: () => void
  announce: () => void
}): { addModelsRequest: number; start: () => void } {
  const [addModelsRequest, setAddModelsRequest] = React.useState(0)
  React.useEffect(() => {
    if (!active) setAddModelsRequest(0)
  }, [active])
  const start = () => {
    if (!active) {
      toggle()
      announce()
    }
    setAddModelsRequest((n) => n + 1)
  }
  return { addModelsRequest, start }
}
