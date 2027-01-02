import {
  buildChatSurfaceScopeKeyFromConfig,
  deriveSingleUserApiKeyCredentialScope,
} from "@/services/chat-surface-scope"
import { describe, expect, it } from "vitest"

import {
  createServicePromptScopeChangedError,
  isServicePromptRequestPath,
  servicePromptSingleUserApiKeyScopeMatches,
  servicePromptTargetsMatch
} from "../service-prompt-scope-error"
describe("B09 scoped analysis versions", () => {
  it.each([
    ["/api/v1/media/42/versions", "POST", true],
    ["/api/v1/media/42/versions/2", "POST", false],
    ["/api/v1/media/42/versions", "PUT", false],
    ["/api/v1/media/a%2fb/versions", "POST", false],
    ["/api/v1/media/../versions", "POST", false]
  ])("bounds %s %s", (path, method, allowed) => expect(isServicePromptRequestPath(path, method)).toBe(allowed))
})
describe("Service Prompt scope policy", () => {
  it.each([
    ["/api/v1/research-workspace/citations/verify", "POST", true],
    ["/api/v1/research-workspace/citations/context", "POST", true],
    ["/api/v1/research-workspace/citations/context", "GET", false],
    ["/api/v1/research-workspace/citations/verify", "GET", false],
    ["/api/v1/research-workspace/citations/verify", "PUT", false],
    ["/api/v1/research-workspace/citations/verify/extra", "POST", false],
    ["/api/v1/research-workspace/citations/../verify", "POST", false],
    ["https://other.test/api/v1/research-workspace/citations/verify", "POST", false]
  ])("bounds captured citation verification %s %s", (path, method, allowed) => {
    expect(isServicePromptRequestPath(path, method)).toBe(allowed)
  })
  it.each([
    ["/api/v1/media/7/outline", "GET", true],
    ["/api/v1/media/7/navigation?include_generated_fallback=false", "GET", true],
    ["/api/v1/media/7/outline", "POST", false],
    ["/api/v1/media/7/navigation", "DELETE", false],
    ["/api/v1/media/7/navigation/generated_toc%3A18/content?format=auto", "GET", true],
    ["/api/v1/media/7/navigation/other/content", "POST", false],
    ["/api/v1/media/7/navigation/other/content/extra", "GET", false],
    ["/api/v1/media/7/navigation/a%2fb/content", "GET", false],
    ["/api/v1/media/0/navigation", "GET", false],
    ["/api/v1/media/7%2fother/outline", "GET", false],
    ["https://other.test/api/v1/media/7/navigation", "GET", false]
  ])("bounds captured document Contents %s %s", (path, method, allowed) => {
    expect(isServicePromptRequestPath(path, method)).toBe(allowed)
  })

  it.each([
    ["/api/v1/messages/12345678-1234-4123-8123-123456789abc?scope_type=global&include_history_recovery_v1=true", "GET", true],
    ["/api/v1/messages/12345678-1234-4123-8123-123456789abc?scope_type=workspace&workspace_id=original&include_history_recovery_v1=true", "GET", true],
    ["/api/v1/messages/not-a-uuid?scope_type=global&include_history_recovery_v1=true", "GET", false],
    ["/api/v1/messages/12345678-1234-4123-8123-123456789abc?scope_type=global&expected_version=1&include_history_recovery_v1=true", "PUT", false],
    ["/api/v1/messages/12345678-1234-4123-8123-123456789abc?scope_type=global&include_history_recovery_v1=true&include_history_recovery_v1=false", "GET", false],
    ["/api/v1/messages/12345678-1234-4123-8123-123456789abc", "POST", false],
    ["/api/v1/messages/12345678-1234-4123-8123-123456789abc", "PUT", false],
    ["/api/v1/messages/12345678-1234-4123-8123-123456789abc", "DELETE", false],
    ["/api/v1/messages/12345678-1234-4123-8123-123456789abc/", "GET", false],
    ["/api/v1/messages/12345678-1234-4123-8123-123456789abc/extra", "GET", false],
    ["/api/v1/messages/not-a-uuid", "GET", false],
    ["/api/v1/messages/a%2fb", "GET", false],
    ["/api/v1/messages/%2e%2e", "GET", false],
  ])("bounds the captured recovery message read %s %s", (path, method, allowed) => {
    expect(isServicePromptRequestPath(path, method)).toBe(allowed)
  })
  it.each([
    ["/api/v1/workspaces/ws-1", ["GET", "PUT"]],
    ["/api/v1/workspaces/ws-1/sources", ["GET", "POST"]],
    ["/api/v1/workspaces/ws-1/notes", ["GET"]]
  ] as const)("bounds activation and source operations for %s", (path, allowed) => {
    for (const method of ["GET", "POST", "PUT", "PATCH", "DELETE"]) {
      expect(isServicePromptRequestPath(path, method)).toBe(allowed.some(value => value === method))
    }
  })
  it("allows the owned artifact collection read and create, not other methods", () => {
    const path = "/api/v1/workspaces/ws-1/artifacts"
    expect(isServicePromptRequestPath(path, "GET")).toBe(true)
    expect(isServicePromptRequestPath(path, "POST")).toBe(true)
    for (const method of ["PUT", "PATCH", "DELETE"]) {
      expect(isServicePromptRequestPath(path, method)).toBe(false)
    }
  })
  it.each(["/api/v1/workspaces", "/api/v1/workspaces/"])(
    "allows only GET for the canonical workspace list %s",
    (path) => {
      expect(isServicePromptRequestPath(path, "GET")).toBe(true)
      for (const method of ["POST", "PUT", "PATCH", "DELETE"]) {
        expect(isServicePromptRequestPath(path, method)).toBe(false)
      }
    }
  )
  it.each([
    "/api/v1/workspaces/ws-1/settings",
    "/api/v1/workspaces/ws-1/sources/status", "/api/v1/workspaces/ws-1/notes/extra",
    "/api/v1/workspaces/a%2fb", "/api/v1/workspaces/a%5cb/notes",
    "/api/v1/workspaces/%2e%2e/artifacts", "/api/v1/workspaces/../sources",
    "/api/v1/workspaces//sources", "/api/v1/workspaces/ws-1/notes/"
  ])("rejects noncanonical or unapproved activation read %s", (path) => {
    expect(isServicePromptRequestPath(path, "GET")).toBe(false)
  })
  it.each([
    ["/api/v1/workspaces/ws-1/sources/s1/preview?max_chars=3000&chunk_limit=3", "GET", true],
    ["/api/v1/workspaces/ws%20one/sources/source%20one/preview", "GET", true],
    ["/api/v1/workspaces/ws-1/sources/s1/preview", "POST", false],
    ["/api/v1/workspaces/ws-1/sources/s1/preview", "DELETE", false],
    ["/api/v1/workspaces/ws-1/sources/s1", "GET", false],
    ["/api/v1/workspaces/ws-1/sources/s1/preview/extra", "GET", false],
    ["/api/v1/workspaces/ws-1/sources/a%2fb/preview", "GET", false],
    ["/api/v1/workspaces/%2e%2e/sources/s1/preview", "GET", false],
    ["/api/v1/workspaces/ws-1/sources//preview", "GET", false]
  ])("bounds captured source preview %s %s", (path, method, allowed) => {
    expect(isServicePromptRequestPath(path, method)).toBe(allowed)
  })

  it.each([
    ["/api/v1/chatbooks/export", "POST"],
    ["/api/v1/chatbooks/export/jobs/export-1", "GET"],
    ["/api/v1/chatbooks/download/export-1", "GET"],
    ["/api/v1/chatbooks/import", "POST"],
    ["/api/v1/chatbooks/import/jobs/import-1", "GET"],
    ["/api/v1/workspaces/restored-workspace", "PUT"],
    ["/api/v1/workspaces/restored-workspace/sources", "GET"],
    ["/api/v1/workspaces/restored-workspace/sources", "POST"],
    ["/api/v1/workspaces/restored-workspace/artifacts", "GET"],
    ["/api/v1/workspaces/restored-workspace/artifacts", "POST"],
    ["/api/v1/workspaces/restored-workspace/artifacts/restored-artifact", "PUT"],
    ["/api/v1/notes/search/?tokens=workspace%3Aowned", "GET"],
    ["/api/v1/notes/restored-note", "GET"],
    ["/api/v1/notes/restored-note", "PUT"]
  ])("permits captured research-pack operation %s %s", (path, method) => {
    expect(isServicePromptRequestPath(path, method)).toBe(true)
  })

  it.each([
    ["/api/v1/chatbooks/import", "GET"],
    ["/api/v1/chatbooks/import", "DELETE"],
    ["/api/v1/chatbooks/import/extra", "POST"],
    ["/api/v1/chatbooks/export/jobs", "GET"],
    ["/api/v1/chatbooks/export/jobs/export-1", "POST"],
    ["/api/v1/chatbooks/export/jobs/export-1", "DELETE"],
    ["/api/v1/chatbooks/import/jobs/import-1", "PUT"],
    ["/api/v1/chatbooks/import/jobs/import-1/remove", "GET"],
    ["/api/v1/chatbooks/import/jobs/a%2fb", "GET"],
    ["/api/v1/chatbooks/import/jobs/%2e%2e", "GET"],
    ["/api/v1/chatbooks/import/jobs//", "GET"],
    ["/api/v1/workspaces/restored-workspace/sources", "DELETE"],
    ["/api/v1/workspaces/restored-workspace/sources/extra", "POST"],
    ["/api/v1/workspaces/a%2fb/sources", "POST"],
    ["https://other.test/api/v1/chatbooks/import", "POST"]
  ])("rejects unrelated research-pack authority %s %s", (path, method) => {
    expect(isServicePromptRequestPath(path, method)).toBe(false)
  })

  it.each([
    ["/api/v1/buddies/import-preview", "POST", true],
    ["/api/v1/buddies/import", "POST", true],
    ["/api/v1/buddies/import", "GET", false],
    ["/api/v1/buddies/import/extra", "POST", false],
    ["https://other.invalid/api/v1/buddies/import", "POST", false]
  ])("bounds reviewed Buddy archive upload %s %s", (path, method, allowed) => {
    expect(isServicePromptRequestPath(path, method)).toBe(allowed)
  })

  it.each([
    ["/api/v1/config/docs-info", "GET", true],
    ["/api/v1/config/docs-info", "POST", false],
    ["/api/v1/config/docs-info/extra", "GET", false],
    ["/api/v1/chats/owned/roleplay/messages", "POST", true],
    ["/api/v1/chats/owned/roleplay/messages", "GET", false],
    ["/api/v1/chats/owned/roleplay/messages/extra", "POST", false],
    ["/api/v1/chats/a%2fb/roleplay/messages", "POST", false],
    ["/api/v1/chats/%2e%2e/roleplay/messages", "POST", false],
    ["/api/v1/chats//roleplay/messages", "POST", false]
  ])("bounds original-scope Roleplay %s %s", (path, method, allowed) => {
    expect(isServicePromptRequestPath(path, method)).toBe(allowed)
  })

  it.each([
    ["/api/v1/files/create", "POST", true],
    ["/api/v1/files/create", "GET", false],
    ["/api/v1/files/create", "PUT", false],
    ["/api/v1/files/create/extra", "POST", false],
    ["/api/v1/files/create/", "POST", false],
    ["/api/v1/files/../create", "POST", false],
    ["/api/v1/files%2fcreate", "POST", false],
    ["https://other.test/api/v1/files/create", "POST", false]
  ])("bounds captured image creation %s %s", (path, method, allowed) => {
    expect(isServicePromptRequestPath(path, method)).toBe(allowed)
  })

  it.each([
    ["/api/v1/media/389", "PUT", true],
    ["/api/v1/media/389/metadata", "PATCH", true],
    ["/api/v1/media/389/reprocess", "POST", true],
    ["/api/v1/media/389/metadata", "PUT", false],
    ["/api/v1/media/389/reprocess", "GET", false],
    ["/api/v1/media/389/reprocess/extra", "POST", false],
    ["/api/v1/media/389%2fother", "PUT", false],
    ["/api/v1/media/../settings", "PUT", false],
  ])("bounds owned Content Review commit %s %s", (path, method, allowed) => {
    expect(isServicePromptRequestPath(path, method)).toBe(allowed)
  })

  it.each([
    ["/api/v1/chats/owned/complete-v2", "POST", true],
    ["/api/v1/chats/owned/complete-v2?scope_type=workspace&workspace_id=w", "POST", true],
    ["/api/v1/chats/owned/complete-v2", "GET", false],
    ["/api/v1/chats/owned/complete-v2", "PUT", false],
    ["/api/v1/chats/owned/complete", "POST", false],
    ["/api/v1/chats/owned/complete-v2/extra", "POST", false],
    ["/api/v1/chats//complete-v2", "POST", false],
    ["/api/v1/chats/a%2fb/complete-v2", "POST", false],
    ["/api/v1/chats/%2e%2e/complete-v2", "POST", false]
  ])("bounds captured Character generation %s %s", (path, method, allowed) => {
    expect(isServicePromptRequestPath(path, method)).toBe(allowed)
  })

  it.each([
    ["/api/v1/chats/owned/completions/persist", "POST", true],
    ["/api/v1/chats/other-owned/completions/persist?scope_type=global", "POST", true],
    ["/api/v1/chats/owned/completions/persist", "GET", false],
    ["/api/v1/chats/owned/completions/persist", "PUT", false],
    ["/api/v1/chats/owned/completions", "POST", false],
    ["/api/v1/chats/owned/completions/persist/extra", "POST", false],
    ["/api/v1/chats//completions/persist", "POST", false],
    ["/api/v1/chats/a%2fb/completions/persist", "POST", false],
    ["/api/v1/chats/%2e%2e/completions/persist", "POST", false]
  ])("bounds character recovery %s %s", (path, method, allowed) => {
    expect(isServicePromptRequestPath(path, method)).toBe(allowed)
  })

  it.each([
    ["/api/v1/chats/owned-chat/messages?limit=200&offset=0", true],
    ["/api/v1/chats/other-chat/messages", true],
    ["/api/v1/chats/owned-chat", true],
    ["/api/v1/chats/owned-chat/messages/other-message", false],
    ["/api/v1/chats/a%2fb/messages", false],
    ["/api/v1/chats/%2e%2e/messages", false],
    ["/api/v1/chats//messages", false]
  ])("bounds the scoped message-list route %s", (path, allowed) => {
    expect(isServicePromptRequestPath(path, "GET")).toBe(allowed)
  })
  it.each([
    ["/api/v1/notes/", "POST", true],
    ["/api/v1/notes/search/?tokens=workspace%3Aowned", "GET", true],
    ["/api/v1/notes/search/", "POST", false],
    ["/api/v1/notes/search/extra", "GET", false],
    ["/api/v1/notes/research-workspace/w?q=rocks", "GET", true],
    ["/api/v1/notes/research-workspace/w", "POST", false],
    ["/api/v1/notes/research-workspace/a%2fb", "GET", false],
    ["/api/v1/workspaces/w/notes/12/versions/3", "DELETE", true],
    ["/api/v1/workspaces/w/notes/12/versions/0", "DELETE", false],
    ["/api/v1/workspaces/w/notes/12/versions/3", "PUT", false],
    ["/api/v1/workspaces/w/notes/12", "DELETE", false],
    ["/api/v1/notes/private-note", "GET", true],
    ["/api/v1/notes/private-note", "PUT", true],
    ["/api/v1/notes/", "GET", true],
    ["/api/v1/notes/private-note", "DELETE", true],
    ["/api/v1/notes/private-note", "PATCH", false],
    ["/api/v1/notes/private-note/attachments", "POST", true],
    ["/api/v1/notes/private-note/attachments", "GET", true],
    ["/api/v1/notes/private-note/attachments", "DELETE", false],
    ["/api/v1/notes/private-note/attachments/canonical?cursor=next", "GET", true],
    ["/api/v1/notes/private-note/attachments/canonical", "POST", false],
    ["/api/v1/notes/private-note/attachments/diagram.png", "GET", false],
    ["/api/v1/notes/a%2fb/attachments", "POST", false],
    ["/api/v1/notes/%2e%2e", "PUT", false],
    ["/api/v1/notes/a%2fb", "PUT", false],
  ])("bounds Notes request %s %s", (path, method, allowed) => {
    expect(isServicePromptRequestPath(path, method)).toBe(allowed)
  })
  it.each([
    "/openapi.json",
    "/api/v1/writing/manuscripts/scenes/scene-a",
    "/api/v1/writing/manuscripts/projects/project-a/characters?role=protagonist",
    "/api/v1/writing/manuscripts/projects/project-a/characters/relationships",
    "/api/v1/writing/manuscripts/projects/project-a/world-info?kind=location",
  ])("allows only GET for the bounded context read %s", (path) => {
    expect(isServicePromptRequestPath(path, "GET")).toBe(true)
    for (const method of ["POST", "PATCH", "DELETE", "PUT"]) {
      expect(isServicePromptRequestPath(path, method)).toBe(false)
    }
  })

  it.each([
    "/api/v1/chats",
    "/api/v1/chats/%2e%2e",
    "/api/v1/chats/a%2fb",
    "/api/v1/chats/a%5cb",
    "/api/v1/chats/..",
    "/api/v1/chats//chat-1",
    "/api/v1/writing/manuscripts/projects/project-a",
    "/api/v1/writing/manuscripts/scenes/scene-a/annotations",
    "/api/v1/writing/manuscripts/projects/project-a/characters/relationships/relationship-a",
    "/api/v1/writing/manuscripts/projects/%2e%2e/characters",
    "/api/v1/writing/manuscripts/scenes/a%2fb",
    "/api/v1/writing/manuscripts/scenes/a%5cb",
    "/api/v1/writing/manuscripts/scenes/",
  ])("does not widen scoped access to %s", (path) => {
    expect(isServicePromptRequestPath(path, "GET")).toBe(false)
  })

  it("compares only the frozen target keys", () => {
    const current = {
      serverUrl: "https://api.example.test",
      authMode: "multi-user",
      authSource: "manual",
      orgId: "org-1",
      accessToken: "current-token"
    }
    const captured = {
      serverUrl: "https://api.example.test",
      authMode: "multi-user",
      authSource: "manual",
      orgId: "org-1",
      accessToken: "captured-token"
    }

    expect(servicePromptTargetsMatch(current, captured)).toBe(true)
  })

  it.each([undefined, null, ""])("keeps implicit manual authentication stable for %s", (authSource) => {
    const implicit = { serverUrl: "https://api.example.test", authMode: "single-user", authSource }
    const explicit = { ...implicit, authSource: "manual" }
    expect(servicePromptTargetsMatch(implicit, explicit)).toBe(true)
    expect(servicePromptTargetsMatch(explicit, implicit)).toBe(true)
  })

  it.each([
    { authSource: "cookie-session" },
    { serverUrl: "https://other.example.test" },
    { authMode: "multi-user" },
    { orgId: "other-org" }
  ])("keeps changed target authority rejected for %j", (change) => {
    const original = { serverUrl: "https://api.example.test", authMode: "single-user", orgId: "owned-org" }
    expect(servicePromptTargetsMatch(original, { ...original, ...change })).toBe(false)
  })

  it("requires the captured single-user API-key scope to match", () => {
    const expected = deriveSingleUserApiKeyCredentialScope(
      "single-user",
      "captured-account-key"
    )

    expect(servicePromptSingleUserApiKeyScopeMatches({
      authMode: "single-user",
      apiKey: "captured-account-key"
    }, expected)).toBe(true)
    expect(servicePromptSingleUserApiKeyScopeMatches({
      authMode: "single-user",
      apiKey: "different-account-key"
    }, expected)).toBe(false)
    expect(servicePromptSingleUserApiKeyScopeMatches({
      authMode: "single-user",
      apiKey: "captured-account-key"
    }, undefined)).toBe(false)
    expect(servicePromptSingleUserApiKeyScopeMatches({
      authMode: "multi-user"
    }, undefined)).toBe(true)
  })

  it("rejects a changed API key that collides in the UI scope hash", () => {
    const capturedKey = "key-s54895-4z7"
    const changedKey = "key-jiqole-3dcy"
    const expectedScope = deriveSingleUserApiKeyCredentialScope(
      "single-user",
      capturedKey
    )

    expect(buildChatSurfaceScopeKeyFromConfig({
      serverUrl: "https://api.example.test",
      authMode: "single-user",
      apiKey: changedKey
    }, { userId: null })).toBe(
      buildChatSurfaceScopeKeyFromConfig({
        serverUrl: "https://api.example.test",
        authMode: "single-user",
        apiKey: capturedKey
      }, { userId: null })
    )
    expect(
      servicePromptSingleUserApiKeyScopeMatches(
        { authMode: "single-user", apiKey: changedKey },
        expectedScope
      )
    ).toBe(false)
  })

  it("allows only Service Prompt and exact scoped execution routes", () => {
    expect(isServicePromptRequestPath("/api/v1/service-prompts/chat.rag.answer", "GET")).toBe(true)
    expect(isServicePromptRequestPath("/api/v1/service-prompts/chat.rag.answer", "PUT")).toBe(true)
    expect(isServicePromptRequestPath("/api/v1/service-prompts/chat.rag.answer", "DELETE")).toBe(true)
    expect(isServicePromptRequestPath("/api/v1/chat/completions", "POST")).toBe(true)
    expect(isServicePromptRequestPath("/api/v1/rag/search", "POST")).toBe(true)
    expect(isServicePromptRequestPath("/api/v1/research/websearch", "POST")).toBe(true)
    expect(isServicePromptRequestPath("/api/v1/chats/chat-1/messages", "POST")).toBe(true)
    expect(isServicePromptRequestPath("/api/v1/chats/", "POST")).toBe(true)
    expect(isServicePromptRequestPath("/api/v1/media/add", "POST")).toBe(true)
    expect(isServicePromptRequestPath("/api/v1/auth/refresh", "POST")).toBe(true)
    expect(isServicePromptRequestPath("/api/v1/chat/completions", "GET")).toBe(false)
    expect(isServicePromptRequestPath("/api/v1/rag/search", "DELETE")).toBe(false)
    expect(isServicePromptRequestPath("/api/v1/research/websearch", "PATCH")).toBe(false)
    expect(isServicePromptRequestPath("/api/v1/chats/chat-1/messages", "GET")).toBe(true)
    expect(isServicePromptRequestPath("/api/v1/chats/", "GET")).toBe(true)
    expect(isServicePromptRequestPath("/api/v1/chats/conversations", "GET")).toBe(true)
    expect(isServicePromptRequestPath("/api/v1/chats", "GET")).toBe(false)
    expect(isServicePromptRequestPath("/api/v1/chats/conversations/", "GET")).toBe(false)
    expect(isServicePromptRequestPath("/api/v1/chats/conversations", "POST")).toBe(false)
    expect(isServicePromptRequestPath("/api/v1/chats/conversations/nested", "GET")).toBe(false)
    expect(isServicePromptRequestPath("/api/v1/chats", "POST")).toBe(false)
    expect(isServicePromptRequestPath("/api/v1/media/add", "GET")).toBe(false)
    expect(isServicePromptRequestPath("/api/v1/auth/refresh", "GET")).toBe(false)
    expect(isServicePromptRequestPath("/api/v1/auth/refresh/extra", "POST")).toBe(false)
    expect(isServicePromptRequestPath("/api/v1/media/add/extra", "POST")).toBe(false)
    expect(isServicePromptRequestPath("/api/v1/chat/completions/extra", "POST")).toBe(false)
  })

  it.each([
    ["/api/v1/media/collections", "GET", true],
    ["/api/v1/media/collections", "POST", true],
    ["/api/v1/media/collections", "DELETE", false],
    ["/api/v1/media/collections/42", "GET", true],
    ["/api/v1/media/collections/42", "PATCH", true],
    ["/api/v1/media/collections/42", "DELETE", true],
    ["/api/v1/media/collections/42", "POST", false],
    ["/api/v1/media/collections/42/items", "POST", true],
    ["/api/v1/media/collections/42/items/7", "PATCH", true],
    ["/api/v1/media/collections/42/items/7", "DELETE", true],
    ["/api/v1/media/collections/42/items/7", "POST", false]
  ])("allows scoped media collections CRUD requests (%s %s)", (path, method, allowed) => {
    expect(isServicePromptRequestPath(path, method)).toBe(allowed)
  })

  it.each([
    ["", "PUT", true],
    ["", "POST", false],
    ["/sources/url%3A1", "GET", true],
    ["/sources/url%3A1", "POST", false],
    ["/sources/url%3A1/claim", "POST", true],
    ["/sources/url%3A1/dispatch/jobs?retry_count=1", "POST", true],
    ["/sources/url%3A1/dispatch/web", "POST", true],
    ["/sources/file-7/dispatch/add", "POST", true],
    ["/sources/file-7/dispatch/add", "DELETE", false],
    ["/sources/file-7/dispatch/jobs/extra", "POST", false],
    ["/sources/file-7/dispatch/unknown", "POST", false],
    ["/sources/a%252fb/claim", "POST", false],
    ["/sources//claim", "POST", false],
  ])("limits collection plan requests to the declared paths and methods (%s %s)", (suffix, method, allowed) => {
    expect(isServicePromptRequestPath(`/api/v1/media/collections/quick-ingest-plans/draft-42${suffix}`, method)).toBe(allowed)
  })

  it.each([
    "/api/v1/chats/%2e%2e/messages",
    "/api/v1/chats/./messages",
    "/api/v1/chats/../messages",
    "/api/v1/chats/chat%2fid/messages",
    "/api/v1/chats/chat%5cid/messages",
    "/api/v1/chats/chat\\id/messages",
    "/api/v1/chats//messages"
  ])("rejects ambiguous scoped pathname %s", (path) => {
    expect(isServicePromptRequestPath(path, "POST")).toBe(false)
  })

  it("matches only the pathname while leaving query data inert", () => {
    expect(isServicePromptRequestPath(
      "/api/v1/service-prompts?include=defaults",
      "GET"
    )).toBe(true)
    expect(isServicePromptRequestPath(
      "/api/v1/service-prompts/chat.rag.answer?include=defaults",
      "GET"
    )).toBe(true)
    expect(isServicePromptRequestPath(
      "/api/v1/chat/completions?next=%2fapi%2fv1%2fchats%2f..%2fmessages",
      "POST"
    )).toBe(true)
    expect(isServicePromptRequestPath(
      "/api/v1/chats/chat-1/messages?marker=%5c%2e%2e",
      "POST"
    )).toBe(true)
  })

  it("creates the structured scope-change error", () => {
    expect(createServicePromptScopeChangedError()).toMatchObject({
      status: 412,
      details: {
        detail: {
          code: "request_config_scope_changed"
        }
      }
    })
  })
})

describe('H1 scoped routes', () => {
  it.each(['/api/v1/chat/conversations/chat/history/selection', '/api/v1/chat/conversations/chat/history/legacy-projection', '/api/v1/chats/chat/completions/persist'])('allows only POST %s', path => {
    expect(isServicePromptRequestPath(path, 'POST')).toBe(true)
    for (const method of ['GET', 'PUT', 'PATCH', 'DELETE']) expect(isServicePromptRequestPath(path, method)).toBe(false)
  })
  it.each(['/api/v1/chat/conversations//history/selection', '/api/v1/chat/conversations/a%2fb/history/selection', '/api/v1/chat/conversations/a/history/selection/extra', '/api/v1/chat/conversations/a/history/legacy-projection/', '/api/v1/chats/a/completions/persist/extra'])('rejects malformed %s', path => {
    expect(isServicePromptRequestPath(path, 'POST')).toBe(false)
  })
})

it.each([
  ["/api/v1/chats/child", "GET", true],
  ["/api/v1/chats/child/settings?scope_type=workspace", "GET", true],
  ["/api/v1/chats/child/settings", "PUT", true],
  ["/api/v1/chats/child", "PUT", true],
  ["/api/v1/chats/child/settings", "POST", false],
  ["/api/v1/chats/child/settings/extra", "PUT", false],
  ["/api/v1/chats/%2e%2e/settings", "PUT", false],
  ["/api/v1/chats/child%2fother/settings", "GET", false]
])("scoped chat path %s %s has exact access %s", (path, method, expected) => {
  expect(isServicePromptRequestPath(path, method)).toBe(expected)
})


it.each([
  ["/api/v1/chats/owned/restore","POST",true],
  ["/api/v1/chats/owned/restore?scope_type=global&expected_version=4","POST",true],
  ["/api/v1/chats/owned/restore","GET",false],
  ["/api/v1/chats/owned/restore","PUT",false],
  ["/api/v1/chats/owned/restore/extra","POST",false],
  ["/api/v1/chats/a%2fb/restore","POST",false],
  ["/api/v1/chats/%2e%2e/restore","POST",false],
])("bounds captured Restore transport %s %s",(path,method,expected)=>{
  expect(isServicePromptRequestPath(path,method)).toBe(expected)
})

it.each([
  ['/api/v1/media/7', 'DELETE', true],
  ['/api/v1/media/7/keywords', 'PATCH', true],
  ['/api/v1/media/bulk/keyword-update', 'POST', true],
  ['/api/v1/media/7/keywords', 'DELETE', false],
  ['/api/v1/media/7/keywords/extra', 'PATCH', false],
  ['/api/v1/media/7/keywords/', 'PATCH', false],
  ['/api/v1/media/7%2fother', 'DELETE', false],
  ['/api/v1/media/%2e%2e', 'DELETE', false],
  ['/api/v1/media/7/permanent', 'DELETE', false],
  ['/api/v1/media/7/extra', 'DELETE', false],
  ['/api/v1/media/bulk/keyword-update/extra', 'POST', false],
  ['/api/v1/media/bulk/keyword-update', 'DELETE', false],
] as const)('bounds owned Review action %s %s', (path, method, allowed) => {
  expect(isServicePromptRequestPath(path, method)).toBe(allowed)
})

it.each([
  ['/api/v1/users/storage', 'GET', true],
  ['/api/v1/users/storage', 'POST', false],
  ['/api/v1/users/storage/other', 'GET', false],
  ['/api/v1/notes/7', 'DELETE', true],
  ['/api/v1/notes/a9b7-uuid', 'DELETE', true],
  ['/api/v1/notes/a9b7-uuid/restore?expected_version=8', 'POST', true],
  ['/api/v1/notes/a9b7-uuid/purge', 'DELETE', true],
  ['/api/v1/notes/trash/empty', 'POST', true],
  ['/api/v1/notes/trash/purge', 'DELETE', false],
  ['/api/v1/notes/trash/empty', 'GET', false],
  ['/api/v1/media/7/restore', 'POST', true],
  ['/api/v1/notes/tasks', 'DELETE', false],
  ['/api/v1/notes/collections', 'DELETE', false],
  ['/api/v1/notes/trash', 'DELETE', false],
  ['/api/v1/notes/tasks/restore', 'POST', false],
  ['/api/v1/notes/collections/restore', 'POST', false],
  ['/api/v1/notes/7/permanent', 'DELETE', false],
  ['/api/v1/notes/7/restore', 'DELETE', false],
  ['/api/v1/media/word/restore', 'POST', false],
  ['/api/v1/media/7/permanent', 'DELETE', false],
] as const)('bounds Inspector recovery %s %s', (path, method, allowed) => {
  expect(isServicePromptRequestPath(path, method)).toBe(allowed)
})
it.each([
  ["/api/v1/media/ingest/jobs?batch_id=known", "GET", true],
  ["/api/v1/media/ingest/jobs/77?reason=user_cancelled", "DELETE", true],
  ["/api/v1/media/ingest/jobs/77/extra", "DELETE", false],
  ["/api/v1/media/ingest/jobs/77%2fextra", "DELETE", false],
  ["/api/v1/media/ingest/jobs/77", "PATCH", false],
  ["/api/v1/media/ingest/jobs", "DELETE", false],
  ["/api/v1/media/ingest/jobs/", "GET", false],
  ["/api/v1/media/ingest/jobs/extra", "GET", false],
  ["/api/v1/media/ingest/jobs%2fextra", "GET", false]
] as const)("bounds ingest job status and cancellation %s %s", (path, method, allowed) => {
    expect(isServicePromptRequestPath(path, method)).toBe(allowed)
  })

describe("exact registered Media listing route variants", () => {
  it.each(["/api/v1/media?page=2", "/api/v1/media/?page=2"])(
    "accepts GET %s",
    (path) => {
      expect(isServicePromptRequestPath(path, "GET")).toBe(true)
    }
  )
  it.each([
    "/api/v1/media//",
    "/api/v1/media/%2e%2e",
    "/api/v1/media/unrelated",
    "/api/v1/media/%2F"
  ])("rejects GET %s", (path) => {
    expect(isServicePromptRequestPath(path, "GET")).toBe(false)
  })
  it.each(["POST", "DELETE", "PATCH", "PUT"])(
    "rejects %s listing",
    (method) => {
      expect(isServicePromptRequestPath("/api/v1/media/", method)).toBe(false)
    }
  )
})

describe("canonical raw URL controls", () => {
  it.each(["\t", "\r", "\n"])(
    "rejects raw %j before matching scoped identity routes",
    (control) => {
      for (const path of [
        `/api/v1/workspaces/${control}../sources`,
        `/api/v1/web-clipper/${control}..`,
        `/api/v1/workspaces/ws/sources/${control}../preview`,
        `/api/v1/notes/${control}..`
      ])
        expect(isServicePromptRequestPath(path, "GET")).toBe(false)
    }
  )
})


it.each([
  ["/api/v1/messages/owned?scope_type=global", "GET", true],
  ["/api/v1/messages/owned?scope_type=workspace&workspace_id=original", "GET", true],
  ["/api/v1/messages/owned?expected_version=1&scope_type=workspace&workspace_id=original", "PUT", true],
  ["/api/v1/messages/owned?scope_type=workspace&workspace_id=original", "PUT", false],
  ["/api/v1/messages/owned?expected_version=1&scope_type=workspace", "PUT", false],
  ["/api/v1/messages/owned?expected_version=1&scope_type=global&scope_type=workspace&workspace_id=original", "PUT", false],
  ["/api/v1/messages/owned?expected_version=1&expected_version=2&scope_type=global", "PUT", false],
  ["/api/v1/messages/owned?expected_version=9007199254740991&scope_type=global", "PUT", false],
  ["/api/v1/messages/owned", "DELETE", false],
  ["/api/v1/messages/owned", "POST", false],
  ["/api/v1/messages/owned/extra", "PUT", false],
  ["/api/v1/messages/owned%2Fforeign", "GET", false],
  ["/api/v1/messages/../foreign", "PUT", false]
])("native Save admits only the exact scoped message read/write: %s %s", (path, method, allowed) => {
  expect(isServicePromptRequestPath(path, method)).toBe(allowed)
})

// Deployed request contracts are read-only authority for the original native owner.
it.each([
  ["/openapi.json", "GET", true],
  ["/openapi.json", "POST", false],
  ["/openapi.json", "PUT", false],
  ["/openapi.json/", "GET", false],
  ["/openapi.json/other", "GET", false],
  ["https://foreign.test/openapi.json", "GET", false],
  ["//foreign.test/openapi.json", "GET", false],
  ["/api/../openapi.json", "GET", false],
  ["/openapi%2ejson", "GET", false]
])("bounds captured schema discovery %s %s", (path, method, allowed) => {
  expect(isServicePromptRequestPath(path, method)).toBe(allowed)
})

describe("Notes checkbox original ownership", () => {
  it.each([
    ["/api/v1/notes/", "GET", true],
    ["/api/v1/notes/?page=1&limit=20", "GET", true],
    ["/api/v1/notes/tasks/status", "POST", true],
    ["/api/v1/notes/tasks/status?source=checkbox", "POST", true],
    ["/api/v1/notes/tasks/status", "GET", false],
    ["/api/v1/notes/tasks/status", "PATCH", false],
    ["/api/v1/notes/tasks/status/", "POST", false],
    ["/api/v1/notes/tasks/status/other", "POST", false],
    ["/api/v1/notes/tasks/status%2fother", "POST", false],
    ["/api/v1/notes/tasks", "POST", false]
  ])("bounds scoped checkbox %s %s to %s", (path, method, allowed) => {
    expect(isServicePromptRequestPath(path, method)).toBe(allowed)
  })
})

describe("Notes activity original ownership", () => {
  it.each([
    ["/api/v1/notes/tasks/activity/event-1", "PATCH", true],
    ["/api/v1/notes/tasks/activity/event-1?source=notice", "PATCH", true],
    ["/api/v1/notes/tasks/activity/event-1", "GET", false],
    ["/api/v1/notes/tasks/activity/event-1", "POST", false],
    ["/api/v1/notes/tasks/activity/event-1", "PUT", false],
    ["/api/v1/notes/tasks/activity/event-1", "DELETE", false],
    ["/api/v1/notes/tasks/activity", "PATCH", false],
    ["/api/v1/notes/tasks/activity/", "PATCH", false],
    ["/api/v1/notes/tasks/activity/event-1/", "PATCH", false],
    ["/api/v1/notes/tasks/activity/event-1/other", "PATCH", false],
    ["/api/v1/notes/tasks/activity/event%2fother", "PATCH", false],
    ["/api/v1/notes/tasks/activity/event%5cother", "PATCH", false],
    ["/api/v1/notes/tasks/activity/%2e%2e", "PATCH", false],
    ["/api/v1/notes/tasks/activity-events/event-1", "PATCH", false],
    ["/api/v1/notes/tasks/event-1", "PATCH", false]
  ] as const)("bounds owned activity %s %s to %s", (path, method, allowed) => {
    expect(isServicePromptRequestPath(path, method)).toBe(allowed)
  })
})


describe("owned Persona transport: bounded setup scope", () => {
  it.each([
    ["/api/v1/persona/profiles/owned", "PATCH", true],
    ["/api/v1/persona/profiles/owned?expected_version=2", "PATCH", true],
    ["/api/v1/persona/profiles/owned/voice-commands", "GET", true],
    ["/api/v1/persona/profiles/owned/voice-commands?include_disabled=true", "GET", true],
    ["/api/v1/persona/profiles/owned/connections", "GET", true],
    ["/api/v1/persona/profiles/owned", "GET", true],
    ["/api/v1/persona/profiles/owned", "PUT", false],
    ["/api/v1/persona/profiles/owned/voice-commands", "POST", false],
    ["/api/v1/persona/profiles/owned/connections", "PATCH", false],
    ["/api/v1/persona/profiles/owned/connections/extra", "GET", false],
    ["/api/v1/persona/profiles/owned/voice-commands/extra", "GET", false],
    ["/api/v1/persona/profiles/owned/policy-rules", "GET", false],
    ["/api/v1/persona/profiles/a%2fb/connections", "GET", false],
    ["/api/v1/persona/profiles/%2e%2e", "PATCH", false],
    ["/api/v1/persona/profiles//connections", "GET", false]
  ])("owned Persona transport: %s %s", (path, method, allowed) => {
    expect(isServicePromptRequestPath(path, method)).toBe(allowed)
  })
})

// Transcript uploads and Studio speech use scoped writes; other audio operations stay excluded.
it.each([
  ["/api/v1/audio/transcriptions", "POST", true],
  ["/api/v1/audio/transcriptions", "GET", false],
  ["/api/v1/audio/transcriptions/extra", "POST", false],
  ["/api/v1/audio/translations", "POST", false],
  ["/api/v1/audio/speech", "POST", true], // Studio TTS uses the captured scope.
  ["/api/v1/audio/../transcriptions", "POST", false],
])("B05 scoped transcription path %s %s", (path, method, allowed) => {
  expect(isServicePromptRequestPath(path, method)).toBe(allowed);
});


it("accepts captured document translation only on the translation POST", () => {
  expect(isServicePromptRequestPath("/api/v1/translate", "POST")).toBe(true)
  expect(isServicePromptRequestPath("/api/v1/translate", "GET")).toBe(false)
  expect(isServicePromptRequestPath("/api/v1/translate/extra", "POST")).toBe(false)
})

describe('S03 captured Data Tables generation routes', () => {
  const id = '83569797-3613-42e0-b2a2-498794fc1cd0';
  it.each([
    ['/api/v1/data-tables/generate', 'POST', true],
    [`/api/v1/data-tables/${id}/regenerate`, 'POST', true],
    [`/api/v1/data-tables/${id}`, 'GET', true],
    ['/api/v1/data-tables/jobs/71', 'GET', true],
    ['/api/v1/data-tables/jobs/71', 'DELETE', true],
    ['/api/v1/data-tables/generate', 'DELETE', false],
    [`/api/v1/data-tables/${id}`, 'DELETE', false],
    ['/api/v1/data-tables/jobs/71/extra', 'DELETE', false],
    ['/api/v1/data-tables/jobs/0', 'DELETE', false],
    ['/api/v1/data-tables/jobs/a%2fb', 'DELETE', false],
    ['/api/v1/data-tables/../regenerate', 'POST', false],
  ])('bounds %s %s', (path, method, allowed) => expect(isServicePromptRequestPath(path, method)).toBe(allowed));
});

describe("ACP history scoped reads", () => {
  it.each([
    ["/api/v1/agent-orchestration/projects?canonical_workspace_id=owned", "GET", true],
    ["/api/v1/agent-orchestration/projects/12/tasks", "GET", true],
    ["/api/v1/agent-orchestration/tasks/12", "GET", true],
    ["/api/v1/acp/sessions?workspace_id=owned", "GET", true],
    ["/api/v1/acp/sessions", "POST", false],
    ["/api/v1/agent-orchestration/tasks/12", "POST", false],
    ["/api/v1/agent-orchestration/tasks/12/run", "GET", false],
    ["/api/v1/agent-orchestration/projects/a/tasks", "GET", false],
    ["/api/v1/agent-orchestration/projects/0/tasks", "GET", false],
    ["/api/v1/agent-orchestration/tasks/12%2fother", "GET", false]
  ])("bounds %s %s", (path, method, allowed) =>
    expect(isServicePromptRequestPath(path, method)).toBe(allowed))
})

describe("ADR-146 document annotations and stream-token scoped routes", () => {
  it.each([
    ["/api/v1/media/annotations?limit=50&offset=0", "GET", true],
    ["/api/v1/media/annotations", "POST", false],
    ["/api/v1/media/annotations/extra", "GET", false],
    ["/api/v1/media/12/file-token?file_type=original", "POST", true],
    ["/api/v1/media/12/file-token", "GET", false],
    ["/api/v1/media/0/file-token", "POST", false],
    ["/api/v1/media/12%2fother/file-token", "POST", false]
  ])("bounds %s %s", (path, method, allowed) =>
    expect(isServicePromptRequestPath(path, method)).toBe(allowed))
})

describe("ADR-143 scoped Media Library endpoints", () => {
  it.each([
    ["/api/v1/media/progress/batch", "POST", true],
    ["/api/v1/media/progress/batch", "GET", false],
    ["/api/v1/media/42/file-token", "POST", true],
    ["/api/v1/media/0/file-token", "POST", false],
    ["/api/v1/media/42/file-token", "GET", false],
    ["/api/v1/media/42/embeddings/status", "GET", true],
    ["/api/v1/media/42/embeddings/status", "POST", false],
    ["/api/v1/media/42/embeddings", "POST", true],
    ["/api/v1/media/42/embeddings", "DELETE", false],
    ["/api/v1/media/embeddings/batch", "POST", true],
    ["/api/v1/media/embeddings/search", "POST", true],
    ["/api/v1/media/embeddings/search", "GET", false],
    ["/api/v1/claims/42?limit=100&offset=0", "GET", true],
    ["/api/v1/claims/0", "GET", false],
    ["/api/v1/claims/42/rebuild", "POST", true],
    ["/api/v1/claims/42/rebuild", "GET", false],
    ["/api/v1/claims/verify/fva", "POST", true],
    ["/api/v1/claims/verify/fva", "GET", false],
    ["/api/v1/media/ingest/jobs/events/stream", "GET", true],
    ["/api/v1/media/ingest/jobs/events/stream", "POST", false],
    ["/api/v1/media/collections/7", "GET", true],
    ["/api/v1/media/collections/7", "PATCH", true],
    ["/api/v1/media/collections/7", "DELETE", true],
    ["/api/v1/media/collections/0", "DELETE", false],
    ["/api/v1/media/collections/7/items/9", "DELETE", true],
    ["/api/v1/media/collections/7/items/0", "DELETE", false],
    ["/api/v1/claims/../media/42", "GET", false]
  ])("bounds %s %s", (path, method, allowed) =>
    expect(isServicePromptRequestPath(path, method)).toBe(allowed))
})

it.each([
  ["/api/v1/chats/c/messages/m/attachments/0?scope_type=global", "GET", true],
  ["/api/v1/chats/c/messages/m/attachments/15", "GET", true],
  ["/api/v1/chats/c/messages/m/attachments/16", "GET", false],
  ["/api/v1/chats/c/messages/m/attachments/0", "POST", false],
  ["/api/v1/chats/c/messages/a%2fb/attachments/0", "GET", false]
])("bounds saved Chat original download %s %s", (path, method, allowed) => {
  expect(isServicePromptRequestPath(path, method)).toBe(allowed)
})

it.each([
  ["/api/v1/workspaces/fieldwork", "GET", true],
  ["/api/v1/workspaces/fieldwork", "DELETE", false],
  ["/api/v1/workspaces/fieldwork/sources", "POST", true],
  ["/api/v1/workspaces/fieldwork/sources", "DELETE", false],
  ["/api/v1/workspaces/fieldwork/sources/layout", "PATCH", true],
  ["/api/v1/workspaces/fieldwork/sources/layout", "PUT", false],
  ["/api/v1/workspaces/fieldwork/sources/selection", "PUT", true],
  ["/api/v1/workspaces/fieldwork/sources/selection", "PATCH", false],
  ["/api/v1/workspaces/fieldwork/sources/unknown", "PATCH", false]
])("bounds Research workspace source requests %s %s", (path, method, allowed) => {
  expect(isServicePromptRequestPath(path, method)).toBe(allowed)
})
