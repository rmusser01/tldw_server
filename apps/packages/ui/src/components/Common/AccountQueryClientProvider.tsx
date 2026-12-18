import React, { useSyncExternalStore } from "react"
import { QueryClientProvider } from "@tanstack/react-query"
import { getQueryAccountGeneration, getQueryClient, subscribeQueryAccount } from "@/services/query-client"

export function AccountQueryClientProvider({ children }: React.PropsWithChildren) {
  const generation = useSyncExternalStore(subscribeQueryAccount, getQueryAccountGeneration, () => 0)
  // A mounted query observer keeps the client with which it was created.
  return <QueryClientProvider key={generation} client={getQueryClient()}>{children}</QueryClientProvider>
}
