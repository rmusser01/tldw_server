import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { render, screen, waitFor } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import {
  canResumeTrackedPersonaContinuity,
  isRoleplayImpersonationScopedToConversation,
  resolveRoleplayTurnSender
} from "@/utils/roleplay-identity"
import { DictionaryDebugPanel } from "@/components/Common/Settings/DictionaryDebugPanel"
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

  it("DictionaryDebugPanel evaluates active conversation dictionaries and shows matched replacements (R02)", async () => {
    vi.spyOn(tldwClient, "processDictionary").mockResolvedValueOnce({
      processed_text: "Welcome to Neo-Alexandria.",
      entries_applied: 1,
      matches: [
        {
          dictionary_id: 3,
          dictionary_name: "Setting Glossary",
          key: "City",
          replacement: "Neo-Alexandria",
          applied: true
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
    expect(screen.getByText("Setting Glossary")).toBeTruthy()
    expect(screen.getByText("Welcome to Neo-Alexandria.")).toBeTruthy()
  })
})
