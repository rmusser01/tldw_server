import React from "react"
import { render, screen, waitFor } from "@testing-library/react"
import { expect, vi } from "vitest"
import { PlaygroundChat } from "@/components/Option/Playground/PlaygroundChat"
import { IndependentBuddySession } from "@/components/Common/PersonaBuddy/IndependentBuddyHost"
import { useStoreMessageOption } from "@/store/option"
import { chatDraftOwnerKey } from "@/utils/chat-draft-owner"
import { clearVisualIdentityResolverCaches } from "@/hooks/useVisualIdentityResolver"
import type { PersonaVisualAsset } from "@/types/persona-visuals"
import { tldwClient } from "@/services/tldw/TldwApiClient"

// Keep the actual selection, send, expression resolver, stage, Buddy subscription
// and frame renderer mounted together. Stub network, shell and message actions.
export const visualScope = {
  config: {
    serverUrl: "https://character.test",
    authMode: "multi-user" as const,
    authSource: "cookie-session" as const
  },
  userId: 1
}
const isCurrent = () => true
vi.mock("@/components/Option/Playground/PlaygroundEmpty", () => ({ PlaygroundEmpty: () => null }))
vi.mock("@/hooks/useChatDraftOwner", async (original) => ({
  ...(await original<typeof import("@/hooks/useChatDraftOwner")>()),
  useVerifiedChatOwner: () => ({
    ownerKey: chatDraftOwnerKey(visualScope), requestScope: visualScope, isCurrent
  })
}))
vi.mock("@/hooks/useMessageOption", () => ({
  useMessageOption: () => ({
    ...useStoreMessageOption(),
    serverChatCharacterId: "12",
    selectedAssistant: { kind: "character", id: "12", name: "River", metadata: { selectionMode: "tracked" } }
  })
}))
vi.mock("@tanstack/react-query", async (original) => {
  const actual = await original<typeof import("@tanstack/react-query")>()
  const client = new actual.QueryClient()
  return { ...actual, useQueryClient: () => client, useQuery: () => ({ data: [] }) }
})
vi.mock("@plasmohq/storage/hook", () => ({ useStorage: (_key: string, initial: unknown) => [initial, vi.fn()] }))
vi.mock("@/hooks/useAntdNotification", () => ({ useAntdNotification: () => ({}) }))
const api = vi.hoisted(() => ({
  listBuddies: vi.fn(),
  listBuddyConversations: vi.fn(),
  getBuddyAttachment: vi.fn()
}))
vi.mock("@/services/buddies", async (original) => ({
  ...(await original<typeof import("@/services/buddies")>()), ...api,
  listBuddyTurns: async () => ({ turns: [] }),
  listBuddyActivity: async () => ({ items: [] })
}))
vi.mock("@/components/Common/PersonaBuddy/BuddyManagementModal", () => ({ BuddyManagementModal: () => null }))
vi.mock("@/hooks/useTTS", () => ({ useTTS: () => ({ isSpeaking: false, cancel: vi.fn() }) }))
vi.mock("@/hooks/useSttSettings", () => ({ useSttSettings: () => ({}) }))
vi.mock("@/hooks/useServerDictation", () => ({ useServerDictation: () => ({ stopServerDictation: vi.fn() }) }))
vi.mock("@/components/Common/Markdown", () => ({ default: ({ message }: { message: string }) => <span>{message}</span> }))
vi.mock("@/components/Common/Playground/MessageActionsBar", () => ({ MessageActionsBar: () => null }))
vi.mock("@/components/Common/PersonaBuddy/usePersonaVisualAssetUrls", () => ({
  usePersonaVisualAssetUrls: () => (asset: PersonaVisualAsset) => asset.url
}))

export async function mountEmoteSurfaces(conversationId: string, cue: string) {
  clearVisualIdentityResolverCaches()
  tldwClient.resolveVisualIdentityBinding = vi.fn(async ({ actor_id, expression_key }) => ({
    actor_kind: "character" as const, actor_id, pack_id: 1, pack_version_id: 2,
    requested_expression_key: expression_key, expression_key, asset_id: 1,
    storage_relpath: null, fallback_reason: "requested" as const, is_animated: false,
    content_type: "image/png", asset_url: "/art/" + expression_key, preview_url: null
  }))
  const ids = ["idle", cue]
  api.listBuddies.mockResolvedValue({ buddies: [{
    id: "duck", name: "Duck", display_mode: "dynamic", version: 1,
    manifest: {
      manifest_version: 1, renderer_type: "sprite_frames",
      states: Object.fromEntries(ids.map(id => [id, { animation_id: id }])),
      animations: Object.fromEntries(ids.map(id => [id, { asset_ids: [id] }]))
    },
    assets: ids.map(id => ({
      id, content_url: "/api/v1/buddies/duck/assets/" + id + "/content", mime_type: "image/png"
    }))
  }] })
  api.getBuddyAttachment.mockResolvedValue({
    version: 1, client_slot: "default",
    attachment: { buddy_id: "duck", scope_type: "conversation", scope_id: conversationId }
  })
  api.listBuddyConversations.mockResolvedValue({ conversations: [{
    id: conversationId, title: "River", assistant_kind: "character", assistant_id: "12"
  }] })
  const view = render(<>
    <PlaygroundChat />
    <IndependentBuddySession connection={visualScope.config} />
  </>)
  await screen.findByTestId("persona-visual-frame")
  return {
    unmount: view.unmount,
    async expectLive(expression: string | null) {
      await waitFor(() => {
        expect(screen.getByTestId("visual-identity-stage").querySelector("img"))
          .toHaveAttribute("src", "/art/" + (expression ?? "neutral"))
        if (expression) expect(view.container.querySelectorAll('img[src="/art/' + expression + '"]')).toHaveLength(2)
      })
    },
    async expectResult(text: string, expression: string) {
      await waitFor(() => {
        expect(view.container).toHaveTextContent(text)
        expect(view.container.querySelectorAll('img[src="/art/' + expression + '"]')).toHaveLength(2)
        expect(screen.getByTestId("visual-identity-stage").querySelector("img"))
          .toHaveAttribute("src", "/art/" + expression)
        expect(screen.getByTestId("persona-visual-frame")).toHaveAttribute("data-visual-state", cue)
      })
    }
  }
}
