/** One isolated NPC request. Generated text can only be queued for a GM decision. */
import { z } from "zod"
import { loadServicePromptSnapshot } from "@/services/service-prompts"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import type { RpgEvent, RpgSession } from "@/services/tldw/rpg"
import { assertCurrent } from "./publication"
import { record } from "./Roll"
import type { World } from "./solo-state"

const action = z.enum(["speak", "act", "wait"])
export const npcProfile = z.object({
  npc_id: z.string().min(1).max(120),
  goal: z.string().trim().min(1).max(300),
  voice: z.string().trim().min(1).max(120),
  memory: z.string().max(700),
  actions: z
    .array(action)
    .min(1)
    .max(3)
    .refine((items) => new Set(items).size === items.length),
  max_tokens: z.number().int().min(64).max(512)
})
const response = z
  .object({ action, text: z.string().trim().min(1).max(500) })
  .strict()

export async function generateIntent(
  session: RpgSession,
  state: World,
  options: {
    reserve?: import("./generation").Reserve
    npcId: string
    model: string
    provider: string
    direction: string
  },
  cancel: AbortSignal
): Promise<RpgEvent> {
  const { npcId } = options
  const npc =
    record(state.npcs) && Object.hasOwn(state.npcs, npcId)
      ? state.npcs[npcId]
      : null
  const settings = npcProfile.safeParse(
    record(state.npc_profiles) && Object.hasOwn(state.npc_profiles, npcId)
      ? state.npc_profiles[npcId]
      : null
  )
  const model = options.model.trim(),
    direction = options.direction.trim(),
    provider = options.provider.trim()
  if (
    !record(npc) ||
    (npc.discovered !== undefined && npc.discovered !== true) ||
    typeof npc.name !== "string" ||
    !npc.name.trim() ||
    npc.name.length > 200 ||
    !settings.success ||
    settings.data.npc_id !== npcId ||
    !model ||
    model.toLowerCase() === "auto" ||
    model.length > 200 ||
    provider.length > 120 ||
    !direction ||
    direction.length > 500
  )
    throw new Error("Review the contact, model and direction.")
  const { goal, voice, memory, actions, max_tokens } = settings.data
  const scope = await loadServicePromptSnapshot([], { signal: cancel })
  try {
    const signal = AbortSignal.any([cancel, scope.scopeSignal])
    await assertCurrent(session, signal)
    signal.throwIfAborted()
    if (options.reserve) {
      await options.reserve("extraction", model, signal)
      await assertCurrent(session, signal)
    }
    signal.throwIfAborted()
    const result = await tldwClient.createChatCompletion(
      {
        model,
        api_provider: provider || undefined,
        isolated_prompt: true,
        stream: false,
        save_to_db: false,
        max_tokens,
        tool_choice: "none",
        messages: [
          {
            role: "system",
            content:
              'Play just this NPC. Use only the supplied knowledge. Choose one permitted action. Describe an attempt, never resolve another character or change game state. Reply only with a JSON object containing "action" and "text" (1 to 500 characters).'
          },
          {
            role: "user",
            content: JSON.stringify({
              name: npc.name,
              goal,
              voice,
              memory,
              actions,
              direction
            })
          }
        ]
      },
      { signal, requestScope: scope.requestScope }
    )
    signal.throwIfAborted()
    const body = await result.json()
    const raw = body?.choices?.[0]?.message?.content
    if (typeof raw !== "string" || raw.length > 4096)
      throw new Error("Invalid NPC response.")
    const decision = response.parse(JSON.parse(raw))
    if (!actions.includes(decision.action))
      throw new Error("Action not allowed.")
    await assertCurrent(session, signal)
    signal.throwIfAborted()
    return {
      event_type: "npc.intent",
      event_payload: { npc_id: npcId, ...decision }
    }
  } finally {
    scope.release()
  }
}
