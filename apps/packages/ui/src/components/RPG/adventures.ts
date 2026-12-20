import {
  rpg,
  type RpgCampaign,
  type RpgSessionSummary,
  type RpgEvent
} from "@/services/tldw/rpg"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { getAuthConnectionRevision } from "@/services/tldw/auth-connection-target"
import { newUuid } from "@/utils/uuid"

export const starter = {
  genre: "Fantasy",
  title: "The Bell Beneath the Bay",
  hero: "Ira Vale",
  scene: "The drowned tollhouse",
  hook: "The toll bell rings under six fathoms of water. A dry road rises from the bay, lined with footprints leading out to sea.",
  objective: "Bring the missing bell keeper home before the tide turns",
  npc: "Sella, the last ferryman",
  gear: ["Tide chart", "Coil of silver cord"],
  complication: "The road sinks a little with every chime.",
  choices: [
    "Follow the freshest footprints.",
    "Ask Sella who last paid the toll."
  ]
}
export const adventures: (typeof starter)[] = [
  starter,
  {
    genre: "Science fiction",
    title: "Borrowed Orbit",
    hero: "Pax Arun",
    scene: "Dock Seven",
    hook: "A cargo pod returns from a moon that was never charted. Inside, a garden is growing in hard vacuum.",
    objective: "Trace the pod's return address before the station ejects it",
    npc: "Kito, a salvage pilot",
    gear: ["Hull scanner", "Grapple line"],
    complication: "The plants bend toward the crew quarters.",
    choices: [
      "Scan the root system through the hatch.",
      "Ask Kito to stall the launch crew."
    ]
  },
  {
    genre: "Mystery",
    title: "A Seat for the Rain",
    hero: "Noor Bell",
    scene: "The last tram",
    hook: "A lost property ticket in your own handwriting claims an umbrella containing a judge’s sealed confession.",
    objective: "Identify who deposited the umbrella",
    npc: "Em, the night conductor",
    gear: ["Brass ticket punch", "Pocket camera"],
    complication: "The ticket is dated tomorrow and the ink is still wet.",
    choices: [
      "Compare the ticket punch with the conductor’s.",
      "Ask Em who rode in the empty carriage."
    ]
  },
  {
    genre: "Horror",
    title: "The Ninth Bed",
    hero: "Cal Reed",
    scene: "Ward Eight",
    hook: "A voice from the linen chute reads the names of everyone on duty. One name belongs to a patient buried last winter.",
    objective: "Locate the ninth bed and silence the roll call",
    npc: "Oren, the hospital porter",
    gear: ["Ward keys", "Wind-up lantern"],
    complication: "Each time a name is called, another door locks.",
    choices: [
      "Lower the lantern down the chute.",
      "Ask Oren to show me the old floor plan."
    ]
  }
]
type Setup = {
  adventure: typeof starter
  title: string
  hero: string
  system: string
  gm?: { character_id: number; provider?: string; model?: string }
}

function starterSheet(system: string) {
  const fate = system === "fate"
  const capacity = fate ? 3 : 12
  return {
    system,
    level: fate ? 0 : 1,
    attributes: fate
      ? { Notice: 3, Investigate: 2, Athletics: 2, Rapport: 1 }
      : system === "pf2e"
        ? { str: 1, dex: 3, con: 2, int: 1, wis: 2, cha: 0 }
        : { str: 12, dex: 16, con: 14, int: 12, wis: 14, cha: 10 },
    resources: {
      [fate ? "fate_points" : "hp"]: { current: capacity, maximum: capacity }
    },
    abilities: []
  }
}

export function starterEvents({
  adventure: a,
  hero,
  system
}: Setup): RpgEvent[] {
  return [
    {
      event_type: "actor.upserted",
      event_payload: {
        actor_id: "hero",
        name: hero,
        sheet: starterSheet(system)
      }
    },
    {
      event_type: "quest.upserted",
      event_payload: {
        quest_id: "opening",
        title: a.objective,
        status: "active"
      }
    },
    {
      event_type: "npc.upserted",
      event_payload: { npc_id: "contact", name: a.npc }
    },
    ...a.gear.map((name, i) => ({
      event_type: "inventory.item.upserted",
      event_payload: {
        item_id: "kit-" + i,
        name,
        actor_id: "hero",
        quantity: 1
      }
    })),
    {
      event_type: "scene.updated",
      event_payload: {
        scene_id: "opening",
        title: a.scene,
        summary: a.hook + " " + a.complication,
        opening_choices: a.choices,
        opening_at: a.gear.length + 4
      }
    }
  ]
}

// One closure per launch. Reuse the same keys and versions after a lost response.
export function launchAdventure(input: Setup, signal?: AbortSignal) {
  const revision = getAuthConnectionRevision()
  const campaignKey = newUuid(),
    sessionKey = newUuid(),
    seedKey = newUuid(),
    chatId = newUuid()
  let campaign: RpgCampaign | undefined
  let session: RpgSessionSummary | undefined
  let seeded = false
  let chatReady = false
  let pendingLink: { version: number; manual: boolean; key: string } | undefined
  function check() {
    signal?.throwIfAborted()
    if (getAuthConnectionRevision() !== revision)
      throw new Error("Account changed")
  }
  return async (manual = false) => {
    check()
    campaign ??= await rpg.createCampaign(
      campaignKey,
      input.title,
      input.system
    )
    check()
    session ??= await rpg.createSession(
      sessionKey,
      campaign,
      input.adventure.scene
    )
    check()
    if (!seeded) {
      await rpg.recordBatch(seedKey, session, starterEvents(input))
      seeded = true
    }
    check()
    if (!input.gm) return { campaign, manual: true }
    if (!manual && !chatReady) {
      const chat = await tldwClient.createChat(
        { id: chatId, title: input.title, source: "rpg", ...input.gm },
        { scope: { type: "global" }, signal }
      )
      check()
      if (chat.id !== chatId || chat.resume_eligible !== true)
        throw new Error("GM unavailable")
      chatReady = true
    }
    // A failed PATCH may already have committed. Reconcile before retrying or
    // switching to manual play, and never replace a different conversation.
    const current = await rpg.session(
      session.id,
      signal ?? new AbortController().signal
    )
    check()
    if (current.linked_chat_id != null && current.linked_chat_id !== chatId)
      throw new Error("Link changed")
    const desired = manual ? null : chatId
    if (current.linked_chat_id !== desired) {
      if (
        pendingLink?.version !== current.version ||
        pendingLink.manual !== manual
      )
        pendingLink = { version: current.version, manual, key: newUuid() }
      await rpg.updateSession(pendingLink.key, current, {
        linked_chat_id: desired
      })
      check()
    }
    return { campaign, manual }
  }
}
