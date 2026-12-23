import { beforeEach, describe, expect, it, vi } from "vitest"

const mocks = vi.hoisted(() => ({
  apiSend: vi.fn()
}))

vi.mock("@/services/api-send", () => ({
  apiSend: (...args: unknown[]) => mocks.apiSend(...args)
}))

import {
  cancelChatMacroRun,
  cloneChatMacro,
  createChatMacro,
  deleteChatMacro,
  extractChatMacroErrorCode,
  getChatMacro,
  getChatMacroRun,
  listChatMacros,
  openChatMacroACPBranch,
  setChatMacroEnabled,
  updateChatMacro,
  updateChatMacroOutputProfiles,
  updateChatMacroSettings,
  validateChatMacro
} from "@/services/chat-macros"

describe("chat macros service", () => {
  beforeEach(() => {
    mocks.apiSend.mockReset()
    mocks.apiSend.mockResolvedValue({ ok: true, status: 200, data: {} })
  })

  it("lists chat macros through the REST API", async () => {
    mocks.apiSend.mockResolvedValueOnce({
      ok: true,
      status: 200,
      data: {
        macros: [{
          name: "wrapup",
          command: "wrapup",
          description: "Summarize the active chat",
          enabled: true,
          source: "builtin",
          immutable: true,
          digest: "digest-wrapup",
          builtin_version: 1,
          schema_version: 1,
          validation_status: "valid",
          validation_error: null
        }],
        count: 1
      }
    })

    const response = await listChatMacros()

    expect(mocks.apiSend).toHaveBeenCalledWith({
      path: "/api/v1/chat/macros",
      method: "GET"
    })
    expect(response.data?.macros[0]).toMatchObject({
      validation_status: "valid",
      validation_error: null
    })
  })

  it("creates, loads, updates, and deletes user macros", async () => {
    await createChatMacro({ name: "handoff", raw: "schema_version: 1" })
    await getChatMacro("handoff")
    await updateChatMacro("handoff", { raw: "schema_version: 1" })
    await deleteChatMacro("handoff")

    expect(mocks.apiSend).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({
        path: "/api/v1/chat/macros",
        method: "POST"
      })
    )
    expect(mocks.apiSend).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({
        path: "/api/v1/chat/macros/handoff",
        method: "GET"
      })
    )
    expect(mocks.apiSend).toHaveBeenNthCalledWith(
      3,
      expect.objectContaining({
        path: "/api/v1/chat/macros/handoff",
        method: "PUT"
      })
    )
    expect(mocks.apiSend).toHaveBeenNthCalledWith(4, {
      path: "/api/v1/chat/macros/handoff",
      method: "DELETE"
    })
  })

  it("cancels macro runs through the run cancel endpoint", async () => {
    await cancelChatMacroRun("run-1")

    expect(mocks.apiSend).toHaveBeenCalledWith({
      path: "/api/v1/chat/macros/runs/run-1/cancel",
      method: "POST"
    })
  })

  it("updates macro enabled state through the macro update endpoint", async () => {
    await setChatMacroEnabled("wrapup", false)

    expect(mocks.apiSend).toHaveBeenCalledWith({
      path: "/api/v1/chat/macros/wrapup",
      method: "PUT",
      body: expect.objectContaining({ enabled: false })
    })
  })

  it("encodes macro and run identifiers in endpoint paths", async () => {
    await cloneChatMacro("wrapup", { name: "team wrapup", command: "team wrapup" })
    await getChatMacroRun("run/with slash")

    expect(mocks.apiSend).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({
        path: "/api/v1/chat/macros/wrapup/clone",
        method: "POST",
        body: { name: "team wrapup", command: "team wrapup" }
      })
    )
    expect(mocks.apiSend).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({
        path: "/api/v1/chat/macros/runs/run%2Fwith%20slash",
        method: "GET"
      })
    )
  })

  it("saves settings and validates macro YAML", async () => {
    await updateChatMacroSettings({ output_profiles: { default: { format: "markdown" } } })
    await validateChatMacro("name: wrapup")

    expect(mocks.apiSend).toHaveBeenNthCalledWith(
      1,
      expect.objectContaining({
        path: "/api/v1/chat/macros/settings",
        method: "PUT",
        body: { settings: { output_profiles: { default: { format: "markdown" } } } }
      })
    )
    expect(mocks.apiSend).toHaveBeenNthCalledWith(
      2,
      expect.objectContaining({
        path: "/api/v1/chat/macros/validate",
        method: "POST",
        body: { raw: "name: wrapup" }
      })
    )
  })

  it("replaces only output profiles through the dedicated settings endpoint", async () => {
    const profiles = {
      "Review-Notes": {
        format: "single_response" as const,
        sections: ["summary"],
        section_titles: { summary: "Review notes" },
        include_branch_outputs: false
      }
    }
    const response = {
      ok: true,
      status: 200,
      data: { settings: { output_profiles: profiles, disabled_builtins: ["wrapup"] } }
    }
    mocks.apiSend.mockResolvedValueOnce(response)

    await expect(updateChatMacroOutputProfiles(profiles)).resolves.toEqual(response)

    expect(mocks.apiSend).toHaveBeenCalledExactlyOnceWith({
      path: "/api/v1/chat/macros/settings/output-profiles",
      method: "PUT",
      body: { output_profiles: profiles }
    })
  })

  it("opens a retained macro branch in ACP with encoded path and idempotency payload", async () => {
    const response = {
      ok: true,
      status: 200,
      data: {
        status: "ready" as const,
        operation_id: "op-1",
        run_id: "run/1",
        branch_id: "branch 1",
        session_id: "acp-sess-1",
        generation: 2,
        history_revision: 3,
        poll_url: "/api/v1/chat/macros/runs/run%2F1",
        restore_boundary: "history_only" as const
      }
    }
    mocks.apiSend.mockResolvedValueOnce(response)

    await expect(
      openChatMacroACPBranch("run/1", "branch 1", {
        idempotency_key: "key-1",
        expected_generation: 1,
        expected_history_revision: 3
      })
    ).resolves.toEqual(response)

    expect(mocks.apiSend).toHaveBeenCalledExactlyOnceWith({
      path: "/api/v1/chat/macros/runs/run%2F1/branches/branch%201/open-acp",
      method: "POST",
      body: {
        idempotency_key: "key-1",
        expected_generation: 1,
        expected_history_revision: 3
      }
    })
  })

  it("extracts typed error codes from FastAPI detail, top-level code, or error_code", () => {
    expect(
      extractChatMacroErrorCode({
        data: { detail: { code: "stale_branch_generation", message: "stale" } }
      })
    ).toBe("stale_branch_generation")
    expect(extractChatMacroErrorCode({ code: "history_expired" })).toBe("history_expired")
    expect(
      extractChatMacroErrorCode({ data: { error_code: "recovery_required" } })
    ).toBe("recovery_required")
    expect(extractChatMacroErrorCode({ data: { code: "cleanup_pending" } })).toBe("cleanup_pending")
    expect(extractChatMacroErrorCode({ data: { detail: "plain error message" } })).toBeNull()
    expect(extractChatMacroErrorCode(null)).toBeNull()
  })
})
