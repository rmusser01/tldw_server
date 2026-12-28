import { describe, it, vi, expect, beforeEach } from "vitest"
import { rpg } from "@/services/tldw/rpg"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { launchAdventure, starter, starterEvents } from "../adventures"
import { getAuthConnectionRevision } from "@/services/tldw/auth-connection-target"

vi.mock("@/services/tldw/rpg", () => ({
  rpg: {
    createCampaign: vi.fn(),
    createSession: vi.fn(),
    recordBatch: vi.fn(),
    session: vi.fn(),
    updateSession: vi.fn()
  }
}))
vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: { createChat: vi.fn() }
}))
vi.mock("@/services/tldw/auth-connection-target", () => ({
  getAuthConnectionRevision: vi.fn(() => 1)
}))
const input = {
  adventure: starter,
  title: "My voyage",
  hero: "Jun",
  system: "fate",
  gm: { character_id: 4, provider: "local", model: "story" }
}
const session = {
  id: 2,
  campaign_id: 1,
  title: "Start",
  adapter_key: "fate",
  version: 1,
  status: "active",
  current_snapshot_version: 0,
  last_event_sequence: 0,
  pending_proposal_count: 0,
  linked_chat_id: null
}
beforeEach(() => {
  vi.clearAllMocks()
  vi.mocked(getAuthConnectionRevision).mockReturnValue(1)
  vi.mocked(rpg.createCampaign).mockResolvedValue({
    id: 1,
    title: input.title,
    default_adapter_key: "fate",
    version: 1,
    status: "active"
  })
  vi.mocked(rpg.createSession).mockResolvedValue(session)
  vi.mocked(rpg.session).mockResolvedValue({ ...session, version: 2 })
  vi.mocked(tldwClient.createChat).mockImplementation(async ({ id }) => ({
    id,
    created_at: "",
    title: "GM",
    resume_eligible: true
  }))
})
describe("Quick Play", () => {
  it("reuses the setup keys after an ambiguous save and links a separate GM using the post-seed version", async () => {
    vi.mocked(rpg.recordBatch).mockRejectedValueOnce(new Error("timeout"))
    const start = launchAdventure(input)
    await expect(start()).rejects.toThrow("timeout")
    expect(tldwClient.createChat).not.toHaveBeenCalled()
    await expect(start()).resolves.toEqual({
      campaign: expect.objectContaining({ id: 1 }),
      manual: false
    })
    expect(vi.mocked(rpg.recordBatch).mock.calls[0]).toEqual(
      vi.mocked(rpg.recordBatch).mock.calls[1]
    )
    expect(rpg.createCampaign).toHaveBeenCalledTimes(1)
    expect(tldwClient.createChat).toHaveBeenCalledWith(
      expect.objectContaining({ ...input.gm, id: expect.any(String) }),
      expect.anything()
    )
    expect(rpg.updateSession).toHaveBeenCalledWith(
      expect.any(String),
      expect.objectContaining({ version: 2 }),
      { linked_chat_id: vi.mocked(tldwClient.createChat).mock.calls[0][0].id }
    )
  })
  it.each([true, false])(
    "reconciles an already saved GM link when retrying with manual=%s",
    async (manual) => {
      const start = launchAdventure(input)
      vi.mocked(rpg.updateSession).mockRejectedValueOnce(
        new Error("lost receipt")
      )
      await expect(start()).rejects.toThrow("lost receipt")
      const linked = {
        ...session,
        version: 3,
        linked_chat_id: vi.mocked(tldwClient.createChat).mock.calls[0][0].id
      }
      vi.mocked(rpg.session).mockResolvedValue(linked)
      await expect(start(manual)).resolves.toMatchObject({ manual })
      if (manual)
        expect(rpg.updateSession).toHaveBeenLastCalledWith(
          expect.any(String),
          linked,
          { linked_chat_id: null }
        )
      else expect(rpg.updateSession).toHaveBeenCalledTimes(1)
      expect(tldwClient.createChat).toHaveBeenCalledTimes(1)
    }
  )
  it("leaves a concurrently changed link alone during recovery", async () => {
    const start = launchAdventure(input)
    vi.mocked(rpg.updateSession).mockRejectedValueOnce(new Error("conflict"))
    await expect(start()).rejects.toThrow("conflict")
    vi.mocked(rpg.session).mockResolvedValue({
      ...session,
      linked_chat_id: "other"
    })
    await expect(start(true)).rejects.toThrow("Link changed")
    await expect(start()).rejects.toThrow("Link changed")
    expect(rpg.updateSession).toHaveBeenCalledTimes(1)
  })
  it("never continues setup as a different account", async () => {
    const start = launchAdventure(input)
    vi.mocked(getAuthConnectionRevision).mockReturnValue(2)
    await expect(start()).rejects.toThrow()
    expect(rpg.createCampaign).not.toHaveBeenCalled()
  })
  it("works offline from any model and seeds a usable sheet", async () => {
    await expect(
      launchAdventure({ ...input, gm: undefined })()
    ).resolves.toEqual({
      campaign: expect.objectContaining({ id: 1 }),
      manual: true
    })
    expect(tldwClient.createChat).not.toHaveBeenCalled()
    for (const system of ["dnd5e_srd", "fate", "pf2e"]) {
      const events = starterEvents({ ...input, system })
      expect(
        events.find((e) => e.event_type === "actor.upserted")?.event_payload
      ).toMatchObject({
        name: "Jun",
        sheet: {
          system,
          resources: {
            [system === "fate" ? "fate_points" : "hp"]: {
              current: expect.any(Number)
            }
          }
        }
      })
      expect(events.map((e) => e.event_type)).toEqual(
        expect.arrayContaining([
          "scene.updated",
          "inventory.item.upserted",
          "quest.upserted"
        ])
      )
    }
  })
})
