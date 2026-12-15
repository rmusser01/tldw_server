import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { fireEvent, render, screen, waitFor } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import {
  canResumeTrackedPersonaContinuity,
  isRoleplayImpersonationScopedToConversation,
  resolveRoleplayTurnSender
} from "@/utils/roleplay-identity"
import { DictionaryDebugPanel } from "@/components/Common/Settings/DictionaryDebugPanel"
import { LorebookDebugPanel } from "@/components/Common/Settings/LorebookDebugPanel"
import { tldwClient } from "@/services/tldw/TldwApiClient"

describe("H4.6 R01 Roleplay Persona Continuity & Impersonation + R02 Dictionaries", () => {
  it("scopes impersonation strictly to roleplay chats and keeps ordinary neutral chats uncontaminated (R01)", () => {
    const impersonateCfg = {
      mode: "impersonate_character" as const,
      speakerName: "Captain Ada",
      personaId: "p-ada"
    }

    // Ordinary neutral chat ignores impersonation completely
    expect(
      isRoleplayImpersonationScopedToConversation(impersonateCfg, {
        isRoleplayChat: false,
        characterId: null
      })
    ).toBe(false)
    expect(
      resolveRoleplayTurnSender(impersonateCfg, {
        isRoleplayChat: false,
        defaultUserName: "Alice"
      })
    ).toEqual({
      mode: "user",
      senderName: "Alice",
      impersonated: false,
      personaId: null
    })

    // Roleplay chat applies explicit impersonation cleanly
    expect(
      resolveRoleplayTurnSender(impersonateCfg, {
        isRoleplayChat: true,
        characterId: 7,
        characterName: "Ada"
      })
    ).toEqual({
      mode: "impersonate_character",
      senderName: "Captain Ada",
      impersonated: true,
      personaId: "p-ada"
    })

    // Tracked persona continuity check
    expect(
      canResumeTrackedPersonaContinuity(
        { kind: "persona", id: "p-1", name: "Guide", metadata: { selectionMode: "tracked" } },
        { isSavedConversation: true, hasExplicitBinding: true }
      )
    ).toBe(true)
    expect(
      canResumeTrackedPersonaContinuity(
        { kind: "persona", id: "p-1", name: "Guide", metadata: { selectionMode: "tracked" } },
        { isSavedConversation: true, hasExplicitBinding: false }
      )
    ).toBe(false)
  })

  it("DictionaryDebugPanel evaluates real backend ProcessTextResponse and resolves entry labels (R02)", async () => {
    vi.spyOn(tldwClient, "processDictionary").mockResolvedValueOnce({
      original_text: "Welcome to City.",
      processed_text: "Welcome to Neo-Alexandria.",
      replacements: 1,
      iterations: 1,
      entries_used: [42],
      token_budget_exceeded: false,
      token_budget_used: 500,
      processing_time_ms: 1.4
    })
    vi.spyOn(tldwClient, "listDictionaryEntries").mockResolvedValueOnce({
      entries: [
        {
          id: 42,
          dictionary_id: 3,
          pattern: "City",
          replacement: "Neo-Alexandria",
          type: "literal"
        }
      ]
    })

    const qc = new QueryClient({
      defaultOptions: { queries: { retry: false } }
    })
    render(
      <QueryClientProvider client={qc}>
        <DictionaryDebugPanel
          sampleText="Welcome to City."
          dictionaryIds={[3]}
          enabled
        />
      </QueryClientProvider>
    )

    await waitFor(() => {
      expect(screen.getByText(/1 applied/)).toBeTruthy()
    })
    expect(screen.getByText("City")).toBeTruthy()
    expect(screen.getByText("→ Neo-Alexandria")).toBeTruthy()
    expect(screen.getByText("Dictionary #3")).toBeTruthy()
    expect(screen.getByText("Welcome to Neo-Alexandria.")).toBeTruthy()
  })

  it("DictionaryDebugPanel renders numeric entries_used cleanly when listDictionaryEntries is unavailable (R02)", async () => {
    vi.spyOn(tldwClient, "processDictionary").mockResolvedValueOnce({
      original_text: "Meet at Harbor.",
      processed_text: "Meet at Starport.",
      replacements: 2,
      iterations: 1,
      entries_used: [77],
      token_budget_exceeded: true,
      token_budget_used: 256,
      processing_time_ms: 2.1
    })
    vi.spyOn(tldwClient, "listDictionaryEntries").mockRejectedValueOnce(
      new Error("offline")
    )

    const qc = new QueryClient({
      defaultOptions: { queries: { retry: false } }
    })
    render(
      <QueryClientProvider client={qc}>
        <DictionaryDebugPanel
          sampleText="Meet at Harbor."
          dictionaryIds={[5]}
          enabled
        />
      </QueryClientProvider>
    )

    await waitFor(() => {
      expect(screen.getByText(/2 applied/)).toBeTruthy()
    })
    expect(screen.getByText("Entry #77")).toBeTruthy()
    expect(screen.getByText("Meet at Starport.")).toBeTruthy()
    expect(screen.getByText(/token budget was exceeded/i)).toBeTruthy()
  })

  it("LorebookDebugPanel preserves budget_exhausted from serverTurnDiagnostics and passes query-returned scan text and dictionaries cleanly", async () => {
    vi.spyOn(tldwClient, "getChat").mockResolvedValue({
      id: "chat-lb-1",
      character_id: 9
    } as never)
    vi.spyOn(tldwClient, "listChatMessages").mockResolvedValue([
      { role: "user", content: "Tell me about the Citadel." }
    ] as never)
    vi.spyOn(tldwClient, "getChatSettings").mockResolvedValue({
      settings: { chat_dictionary_ids: [4] }
    } as never)
    vi.spyOn(tldwClient, "listCharacterWorldBooks").mockResolvedValue([
      { id: 10, name: "Realm Atlas" }
    ] as never)
    vi.spyOn(tldwClient, "processDictionary").mockResolvedValue({
      original_text: "user: Tell me about the Citadel.",
      processed_text: "user: Tell me about the Spire.",
      replacements: 1,
      iterations: 1,
      entries_used: [99],
      token_budget_exceeded: false
    } as never)
    vi.spyOn(tldwClient, "listDictionaryEntries").mockResolvedValue({
      entries: []
    } as never)

    const qc = new QueryClient({
      defaultOptions: { queries: { retry: false } }
    })
    render(
      <QueryClientProvider client={qc}>
        <LorebookDebugPanel
          serverChatId="chat-lb-1"
          settingsFingerprint="fp-1"
          tokenBudget={100}
          serverTurnDiagnostics={[
            {
              entry_id: 1,
              world_book_id: 10,
              keyword: "Citadel",
              activation_reason: "keyword_match",
              regex_match: false,
              token_cost: 120,
              content_preview: "Citadel lore",
              skipped_due_to_budget: true
            } as never
          ]}
        />
      </QueryClientProvider>
    )

    fireEvent.click(screen.getByRole("button", { name: /Lorebook Debug/i }))
    await waitFor(() => {
      expect(screen.getByText(/Budget warning/i)).toBeTruthy()
    })
    await waitFor(() => {
      expect(screen.getByText(/1 applied/)).toBeTruthy()
    })
    expect(screen.getByText("Entry #99")).toBeTruthy()
  })
})
