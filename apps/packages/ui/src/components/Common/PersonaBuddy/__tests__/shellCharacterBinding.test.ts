import { describe, expect, it, vi } from "vitest"
import { chatDraftOwnerKey } from "@/utils/chat-draft-owner"
import {
  linkShellCharacter,
  useShellCharacterBinding
} from "../shellCharacterBinding"
import { renderHook, act } from "@testing-library/react"
import type { NativeHistoryOwnerV1 } from "@/services/chat-history-selection"

const scope = {
  userId: null,
  config: {
    serverUrl: "http://127.0.0.1",
    authMode: "single-user" as const,
    expectedSingleUserApiKeyScope: "key1"
  }
}
const chat = {
  id: "c1",
  title: "chat",
  created_at: "",
  scope_type: "global" as const,
  assistant_kind: "character" as const,
  assistant_id: "42",
  character_id: 42
}
const profile = {
  id: "p1",
  buddy_summary: {
    has_buddy: true,
    persona_name: "Mira",
    role_summary: null,
    visual: null
  }
}
function context() {
  const owner: NativeHistoryOwnerV1 = {
    kind: "native",
    conversation_id: chat.id,
    request_scope: structuredClone(scope),
    validate_lease: vi.fn(() => true)
  }
  return {
    owner,
    ownerKey: chatDraftOwnerKey(scope),
    conversationId: "c1",
    characterId: "42",
    isCurrent: vi.fn(() => true)
  }
}
describe("shell conversation link", () => {
  it("accepts a scoped explicit choice and revokes even an identical relink", () => {
    const { result } = renderHook(() => useShellCharacterBinding())
    const target = context()
    let unlink: () => void
    act(() => {
      unlink = linkShellCharacter(target, "p1", chat, profile)
    })
    const first = result.current!
    expect(first.isCurrent()).toBe(true)
    let retire: () => void
    act(() => {
      retire = linkShellCharacter(target, "p1", chat, profile)
    })
    expect(result.current!.revision).not.toBe(first.revision)
    act(() => unlink())
    expect(first.isCurrent()).toBe(false)
    expect(result.current!.isCurrent()).toBe(true)
    Object.assign(target.owner.request_scope.config, {
      expectedSingleUserApiKeyScope: "key2"
    })
    expect(result.current!.isCurrent()).toBe(false)
    act(() => retire())
    expect(result.current).toBeNull()
  })
  it("fails closed on changed owner, scope, actor, Persona or unavailable artwork", () => {
    const t = context()
    for (const reject of [
      () =>
        linkShellCharacter({ ...t, ownerKey: "other" }, "p1", chat, profile),
      () =>
        linkShellCharacter(
          {
            ...t,
            owner: {
              ...t.owner,
              scope: { type: "workspace", workspaceId: "x" }
            }
          },
          "p1",
          chat,
          profile
        ),
      () => linkShellCharacter(t, "p1", { ...chat, id: "other" }, profile),
      () =>
        linkShellCharacter(t, "p1", { ...chat, assistant_id: "17" }, profile),
      () => linkShellCharacter(t, "p1", { ...chat, character_id: 17 }, profile),
      () =>
        linkShellCharacter(
          t,
          "p1",
          { ...chat, scope_type: "workspace" },
          profile
        ),
      () => linkShellCharacter(t, "wrong", chat, profile),
      () => linkShellCharacter(t, "p1", chat, { id: "p1" }),
      () =>
        linkShellCharacter(
          { ...t, isCurrent: () => false },
          "p1",
          chat,
          profile
        ),
      () =>
        linkShellCharacter(
          { ...t, owner: { ...t.owner, validate_lease: () => false } },
          "p1",
          chat,
          profile
        )
    ])
      expect(reject).toThrow()
  })
  it("never accepts a source card or a different child for a snapshot", () => {
    const t = context()
    const copy = {
      ...chat,
      assistant_id: "snapshot:c1",
      character_id: null,
      parent_conversation_id: "source"
    }
    expect(() => linkShellCharacter(t, "p1", copy, profile)).toThrow()
    expect(() =>
      linkShellCharacter(
        { ...t, characterId: "snapshot:c2" },
        "p1",
        { ...copy, assistant_id: "snapshot:c2" },
        profile
      )
    ).toThrow()
    expect(() =>
      linkShellCharacter(
        t,
        "p1",
        { ...chat, parent_conversation_id: "source" },
        profile
      )
    ).toThrow()
    const unlink = linkShellCharacter(
      { ...t, characterId: "snapshot:c1" },
      "p1",
      copy,
      profile
    )
    unlink()
  })
})
