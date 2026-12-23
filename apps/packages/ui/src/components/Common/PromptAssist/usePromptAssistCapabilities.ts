import { useQuery, useQueryClient } from "@tanstack/react-query"
import React from "react"

import { useRecipePersistenceOwner } from "@/hooks/useRecipePersistenceOwner"
import {
  fetchPromptCapabilities,
  revalidatePromptCapabilities
} from "@/services/prompts-api"
import type { PromptAssistCapability } from "./PromptAssistMenu"

/** Whether this backend offers Improve, and its limits. */
export function usePromptImproveCapability(
  backendKey: string | null,
  authorizationRevision: string | null
) {
  const { data: promptCapabilities } = useQuery({
    queryKey: ["promptCapabilities", backendKey, authorizationRevision],
    queryFn: fetchPromptCapabilities,
    enabled: Boolean(backendKey),
    retry: false
  })
  const capability: PromptAssistCapability = !promptCapabilities
    ? "unknown"
    : promptCapabilities.availability === "available" &&
        promptCapabilities.prompt_improvement_v1?.supported
      ? "supported"
      : "unsupported"
  const limits =
    promptCapabilities?.prompt_improvement_v1?.supported === true
      ? promptCapabilities.prompt_improvement_v1.limits
      : null
  return { capability, limits }
}

/**
 * Recipe capabilities, released only once this open's owner has been
 * re-authorized, so a stale owner's saved recipes never show.
 */
export function useAuthorizedRecipeCapabilities(active: boolean) {
  const { owner: recipeOwner, loading: recipeOwnerLoading } =
    useRecipePersistenceOwner(active)
  const [authorizedRecipeOwner, setAuthorizedRecipeOwner] =
    React.useState<typeof recipeOwner>(null)
  const {
    data: resolvedRecipeCapabilities,
    isFetching: recipeCapabilitiesFetching,
    isError: recipeCapabilitiesError,
    refetch: refetchRecipeCapabilities
  } = useQuery({
    queryKey: [
      "promptCapabilities",
      recipeOwner?.ownerId ?? null,
      recipeOwner?.authorizationRevision ?? null
    ],
    queryFn: revalidatePromptCapabilities,
    enabled: false,
    retry: false
  })
  const recipeQueryClient = useQueryClient()
  React.useEffect(() => {
    if (!recipeOwner) return
    let current = true
    // An earlier open's initial fetch may still be in flight. Do not deduplicate
    // this open's authorization check onto that older request.
    void recipeQueryClient
      .cancelQueries({
        queryKey: [
          "promptCapabilities",
          recipeOwner.ownerId,
          recipeOwner.authorizationRevision
        ],
        exact: true
      })
      .then(async () => {
        if (!current) return
        const result = await refetchRecipeCapabilities()
        if (current && result.isSuccess) setAuthorizedRecipeOwner(recipeOwner)
      })
    return () => {
      current = false
    }
  }, [recipeOwner, recipeQueryClient, refetchRecipeCapabilities])
  const recipeCapabilities =
    recipeOwner &&
    !recipeOwnerLoading &&
    authorizedRecipeOwner === recipeOwner &&
    !recipeCapabilitiesFetching &&
    !recipeCapabilitiesError
      ? resolvedRecipeCapabilities
      : undefined
  return { recipeOwner, recipeCapabilities }
}
