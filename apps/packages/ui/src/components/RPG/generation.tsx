import {
  createContext,
  useContext,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode
} from "react"
import { useQueryClient, type InfiniteData } from "@tanstack/react-query"
import { getAuthConnectionRevision } from "@/services/tldw/auth-connection-target"
import {
  rpg,
  type GenerationConfig,
  type GenerationKind,
  type RpgCampaign,
  type RpgPage
} from "@/services/tldw/rpg"
import { newUuid } from "@/utils/uuid"
import { GenerationSettings } from "./GenerationSettings"

export const generationDefaults: GenerationConfig = {
  budget_cents: null,
  extraction_model: "",
  image_backend: "",
  speech_model: "kokoro",
  transcription_model: "",
  rates: { narration: 0, extraction: 0, imagery: 0, voice: 0 }
}

export type Reserve = (
  kind: GenerationKind,
  model: string,
  signal: AbortSignal
) => Promise<void>
export class GenerationBlocked extends Error {}

const Generation = createContext<{
  config: GenerationConfig
  reserve?: Reserve
  controls?: ReactNode
}>({ config: generationDefaults })

export const useGeneration = () => useContext(Generation)

/** A changed campaign default applies until the player makes an explicit selection. */
export function useCampaignModel(
  field:
    | "image_backend"
    | "speech_model"
    | "transcription_model"
    | "extraction_model"
) {
  const { config } = useGeneration()
  const [selected, setSelected] = useState<string>()
  return [selected ?? config[field], setSelected] as const
}

/** Owner workspace only. A multi-chapter export can reserve again before React repaints. */
export function GenerationProvider({
  campaign,
  children
}: {
  campaign: RpgCampaign
  children: ReactNode
}) {
  const cache = useQueryClient()
  const revision = getAuthConnectionRevision()
  const key = ["rpg", revision, "campaigns"]
  const current = useRef(campaign)
  const [notice, message] = useState("")
  useLayoutEffect(() => {
    if (campaign.version >= current.current.version) current.current = campaign
  }, [campaign])
  const config = campaign.generation?.config ?? generationDefaults
  async function update(
    body: Parameters<typeof rpg.updateGeneration>[2],
    signal?: AbortSignal
  ) {
    const latest = current.current
    signal?.throwIfAborted()
    if (revision !== getAuthConnectionRevision())
      throw new Error("Account changed")
    try {
      const result = await rpg.updateGeneration(newUuid(), latest, body, signal)
      if (
        revision !== getAuthConnectionRevision() ||
        result.id !== latest.id ||
        result.version <= latest.version ||
        !result.generation
      )
        throw new Error("Campaign changed")
      // A list read that began before this PATCH could overwrite the saved
      // settings while the next reservation already uses the new version.
      await cache.cancelQueries({ queryKey: key, exact: true })
      if (revision !== getAuthConnectionRevision())
        throw new Error("Account changed")
      current.current = result
      cache.setQueryData<InfiniteData<RpgPage<RpgCampaign>, number>>(
        key,
        (old) => {
          if (!old) return old
          // A creation receipt can mount the workspace before the first
          // post-create list read finishes. Promote that receipt on save.
          const created = !old.pages.some((page) =>
            page.items.some((item) => item.id === result.id)
          )
          return {
            ...old,
            pageParams: created
              ? old.pageParams.map((offset, index) =>
                  index === 0 ? offset : offset + 1
                )
              : old.pageParams,
            pages: old.pages.map((page, index) => ({
              ...page,
              total_count: page.total_count + (created ? 1 : 0),
              items:
                created && index === 0
                  ? [result, ...page.items]
                  : page.items.map((item) =>
                      item.id === result.id && item.version < result.version
                        ? result
                        : item
                    )
            }))
          }
        }
      )
      message("")
    } catch (error) {
      if (revision === getAuthConnectionRevision())
        void cache.invalidateQueries({ queryKey: key })
      throw error
    }
  }
  const reserve: Reserve = async (kind, model, signal) => {
    signal.throwIfAborted()
    const state = current.current.generation
    const policy = state?.config ?? generationDefaults
    const rate = policy.rates[kind]
    const spent = Object.values(state?.usage ?? {}).reduce(
      (sum, row) => sum + row.estimated_cents,
      0
    )
    try {
      if (
        rate > 0 &&
        policy.budget_cents !== null &&
        spent + rate > policy.budget_cents
      )
        throw new GenerationBlocked(
          "This request exceeds the campaign budget. Review generation settings."
        )
      await update({ generation_request: { kind, model } }, signal)
      signal.throwIfAborted()
    } catch (error) {
      signal.throwIfAborted()
      const blocked =
        error instanceof GenerationBlocked
          ? error
          : new GenerationBlocked(
              "Could not reserve a request. Check campaign access and generation settings before retrying."
            )
      message(blocked.message)
      throw blocked
    }
  }
  const controls = (
    <>
      <GenerationSettings
        config={config}
        usage={campaign.generation?.usage ?? {}}
        readOnly={campaign.status !== "active"}
        save={(generation_config) => update({ generation_config })}
      />
      {notice && <p role="alert">{notice}</p>}
    </>
  )
  return (
    <Generation.Provider value={{ config, reserve, controls }}>
      {children}
    </Generation.Provider>
  )
}
