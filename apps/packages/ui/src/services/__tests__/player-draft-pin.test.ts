import { expect, it, vi } from "vitest"
import { resolveDraftPlayer, setDraftPlayer, watchDraftPlayer } from "../player-draft-pin"
import type { PlayerLibrary } from "../player-personas"
import type { ChatDraftAddress } from "@/utils/chat-draft-address"

vi.mock("../player-personas", () => ({
  resolvePlayerDefault: (lib: PlayerLibrary) => ({ profile: lib.profiles[0], source: "account" })
}))
const library = {
  profiles: ["base", "override"].map((id) => ({ id, name: id, description: "" })),
  characters: {}
} as PlayerLibrary
const address: ChatDraftAddress = {
  kind: "fresh",
  id: "a",
  scope: { type: "global" },
  temporary: false
}

it("keeps a draft pin local to the account, character and chat, with live fallback", () => {
  const listener = vi.fn()
  const cancel = watchDraftPlayer(listener)
  setDraftPlayer("owner", "1", address, "override")
  expect(resolveDraftPlayer(library, "owner", "1", { ...address })).toMatchObject({
    source: "chat",
    profile: { name: "override" }
  })
  expect(resolveDraftPlayer(library, "other", "1", address)?.source).toBe("account")
  expect(resolveDraftPlayer(library, "owner", "2", address)?.source).toBe("account")
  expect(resolveDraftPlayer(library, "owner", "1", { ...address, id: "b" })?.source).toBe("account")
  expect(
    resolveDraftPlayer(
      { ...library, profiles: library.profiles.slice(0, 1) },
      "owner",
      "1",
      address
    )?.source
  ).toBe("account")
  cancel()
  setDraftPlayer("owner", "1", address, null)
  expect(listener).toHaveBeenCalledTimes(1)
  expect(resolveDraftPlayer(library, "owner", "1", address)?.source).toBe("account")
})
it("does not offer a player to temporary, local or workspace drafts", () => {
  for (const target of [
    { ...address, temporary: true },
    { ...address, scope: { type: "workspace", workspaceId: "1" } },
    { kind: "local", id: "a", profileId: "p" }
  ] as ChatDraftAddress[]) {
    expect(resolveDraftPlayer(library, "owner", "1", target)).toBeNull()
  }
})
