// @vitest-environment jsdom

import React from "react"
import { QueryClient, QueryClientProvider } from "@tanstack/react-query"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import userEvent from "@testing-library/user-event"
import { MemoryRouter } from "react-router-dom"
import { beforeEach, describe, expect, it, vi } from "vitest"
import { clearCapabilityProbeCacheForTests, serverSupportsPath } from "@/services/tldw/capability-probe"

const mocks = vi.hoisted(() => ({
  useCanonicalConnectionConfig: vi.fn(),
  getTldwConfig: vi.fn(),
  listPersonalIntegrations: vi.fn(),
  listWorkspaceIntegrations: vi.fn(),
  connectPersonalIntegration: vi.fn(),
  updatePersonalIntegration: vi.fn(),
  deletePersonalIntegration: vi.fn(),
  getWorkspaceSlackPolicy: vi.fn(),
  getWorkspaceDiscordPolicy: vi.fn(),
  getWorkspaceTelegramBot: vi.fn(),
  listWorkspaceTelegramLinkedActors: vi.fn(),
  updateWorkspaceSlackPolicy: vi.fn(),
  updateWorkspaceDiscordPolicy: vi.fn(),
  updateWorkspaceTelegramBot: vi.fn(),
  createWorkspaceTelegramPairingCode: vi.fn(),
  revokeWorkspaceTelegramLinkedActor: vi.fn()
}))

vi.mock("@/hooks/useCanonicalConnectionConfig", () => ({
  useCanonicalConnectionConfig: (...args: unknown[]) => mocks.useCanonicalConnectionConfig(...args)
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    getConfig: (...args: unknown[]) => mocks.getTldwConfig(...args)
  }
}))

vi.mock("@/services/integrations-control-plane", () => ({
  listPersonalIntegrations: (...args: unknown[]) => mocks.listPersonalIntegrations(...args),
  listWorkspaceIntegrations: (...args: unknown[]) => mocks.listWorkspaceIntegrations(...args),
  connectPersonalIntegration: (...args: unknown[]) => mocks.connectPersonalIntegration(...args),
  updatePersonalIntegration: (...args: unknown[]) => mocks.updatePersonalIntegration(...args),
  deletePersonalIntegration: (...args: unknown[]) => mocks.deletePersonalIntegration(...args),
  getWorkspaceSlackPolicy: (...args: unknown[]) => mocks.getWorkspaceSlackPolicy(...args),
  getWorkspaceDiscordPolicy: (...args: unknown[]) => mocks.getWorkspaceDiscordPolicy(...args),
  getWorkspaceTelegramBot: (...args: unknown[]) => mocks.getWorkspaceTelegramBot(...args),
  listWorkspaceTelegramLinkedActors: (...args: unknown[]) => mocks.listWorkspaceTelegramLinkedActors(...args),
  updateWorkspaceSlackPolicy: (...args: unknown[]) => mocks.updateWorkspaceSlackPolicy(...args),
  updateWorkspaceDiscordPolicy: (...args: unknown[]) => mocks.updateWorkspaceDiscordPolicy(...args),
  updateWorkspaceTelegramBot: (...args: unknown[]) => mocks.updateWorkspaceTelegramBot(...args),
  createWorkspaceTelegramPairingCode: (...args: unknown[]) => mocks.createWorkspaceTelegramPairingCode(...args),
  revokeWorkspaceTelegramLinkedActor: (...args: unknown[]) => mocks.revokeWorkspaceTelegramLinkedActor(...args)
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback?: string | { defaultValue?: string }) => {
      if (typeof fallback === "string") {
        return fallback
      }
      return fallback?.defaultValue ?? _key
    }
  })
}))

import {
  IntegrationManagementPage,
  buildIntegrationQueryKey
} from "../IntegrationManagementPage"

const fetchMock = vi.fn()
vi.stubGlobal("fetch", fetchMock)

const renderWithQueryClient = (ui: React.ReactElement) => {
  const queryClient = new QueryClient({
    defaultOptions: { queries: { retry: false } }
  })

  return render(
    <QueryClientProvider client={queryClient}>
      <MemoryRouter initialEntries={["/integrations"]}>{ui}</MemoryRouter>
    </QueryClientProvider>
  )
}

const mockWorkspaceQueries = (overrides?: {
  overviewItems?: Array<Record<string, unknown>>
  slackPolicy?: Record<string, unknown>
  discordPolicy?: Record<string, unknown>
}) => {
  mocks.listWorkspaceIntegrations.mockResolvedValue({
    scope: "workspace",
    items: overrides?.overviewItems ?? [
      {
        id: "workspace:slack",
        provider: "slack",
        scope: "workspace",
        display_name: "Slack workspace",
        status: "connected",
        enabled: true,
        metadata: {},
        actions: ["disable", "remove"]
      },
      {
        id: "workspace:discord",
        provider: "discord",
        scope: "workspace",
        display_name: "Discord workspace",
        status: "connected",
        enabled: true,
        metadata: {},
        actions: ["disable", "remove"]
      },
      {
        id: "workspace:telegram",
        provider: "telegram",
        scope: "workspace",
        display_name: "Telegram bot",
        status: "needs_config",
        enabled: false,
        metadata: {},
        actions: ["enable"]
      }
    ]
  })
  mocks.getWorkspaceSlackPolicy.mockResolvedValue({
    provider: "slack",
    scope: "workspace",
    installation_ids: ["T-1"],
    uniform: true,
    policy: {
      allowed_commands: ["help"],
      channel_allowlist: [],
      channel_denylist: [],
      default_response_mode: "thread",
      strict_user_mapping: false,
      service_user_id: null,
      user_mappings: {},
      workspace_quota_per_minute: 10,
      user_quota_per_minute: 5,
      status_scope: "workspace",
      ...overrides?.slackPolicy
    }
  })
  mocks.getWorkspaceDiscordPolicy.mockResolvedValue({
    provider: "discord",
    scope: "workspace",
    installation_ids: ["G-1"],
    uniform: true,
    policy: {
      allowed_commands: ["help"],
      channel_allowlist: [],
      channel_denylist: [],
      default_response_mode: "channel",
      strict_user_mapping: false,
      service_user_id: null,
      user_mappings: {},
      guild_quota_per_minute: 10,
      user_quota_per_minute: 5,
      status_scope: "guild",
      ...overrides?.discordPolicy
    }
  })
  mocks.getWorkspaceTelegramBot.mockResolvedValue({
    ok: true,
    provider: "telegram",
    scope_type: "org",
    scope_id: 1,
    bot_username: "examplebot",
    enabled: true
  })
  mocks.listWorkspaceTelegramLinkedActors.mockResolvedValue({
    ok: true,
    scope_type: "org",
    scope_id: 1,
    items: []
  })
  mocks.updateWorkspaceSlackPolicy.mockResolvedValue({
    provider: "slack",
    scope: "workspace",
    installation_ids: ["T-1"],
    uniform: true,
    policy: {}
  })
  mocks.updateWorkspaceDiscordPolicy.mockResolvedValue({
    provider: "discord",
    scope: "workspace",
    installation_ids: ["G-1"],
    uniform: true,
    policy: {}
  })
}

// Locates the Slack policy card so role queries can be scoped with within().
// Document-wide *ByRole scans compute accessible names across the full antd
// tree and take seconds in jsdom; scoping keeps the same role+name assertions
// while querying a ~50 node subtree.
const findSlackPolicyCard = async (): Promise<HTMLElement> => {
  const title = await screen.findByText("Slack policy")
  const card = title.closest(".ant-card")
  if (!(card instanceof HTMLElement)) {
    throw new Error("Slack policy card not found")
  }
  return card
}

describe("IntegrationManagementPage", () => {
  beforeEach(() => {
    for (const mock of Object.values(mocks)) {
      mock.mockReset()
    }
    fetchMock.mockReset()
    clearCapabilityProbeCacheForTests()
    mocks.useCanonicalConnectionConfig.mockReturnValue({
      config: {
        serverUrl: "http://127.0.0.1:8000",
        authMode: "single-user",
        apiKey: "test-key",
        orgId: 101
      },
      loading: false
    })
    fetchMock.mockResolvedValue({
      ok: true,
      json: async () => ({
        paths: {
          "/api/v1/integrations/personal": {}
        }
      })
    })
  })

  it("uses the schema already fetched by an admin page for personal integrations", async () => {
    await serverSupportsPath("http://127.0.0.1:8000", "/api/v1/admin/billing/overview")
    mocks.listPersonalIntegrations.mockResolvedValue({ scope: "personal", items: [] })

    renderWithQueryClient(<IntegrationManagementPage scope="personal" />)
    await waitFor(() => expect(mocks.listPersonalIntegrations).toHaveBeenCalledOnce())
    expect(fetchMock).toHaveBeenCalledTimes(1)
  })

  it("renders personal slack and discord cards and hides telegram", async () => {
    mocks.listPersonalIntegrations.mockResolvedValue({
      scope: "personal",
      items: [
        {
          id: "personal:slack",
          provider: "slack",
          scope: "personal",
          display_name: "Slack",
          status: "connected",
          enabled: true,
          metadata: {},
          actions: ["disable", "remove"]
        },
        {
          id: "personal:discord",
          provider: "discord",
          scope: "personal",
          display_name: "Discord",
          status: "disconnected",
          enabled: false,
          metadata: {},
          actions: ["connect"]
        },
        {
          id: "workspace:telegram",
          provider: "telegram",
          scope: "workspace",
          display_name: "Telegram",
          status: "connected",
          enabled: true,
          metadata: {},
          actions: ["disable"]
        }
      ]
    })

    renderWithQueryClient(<IntegrationManagementPage scope="personal" />)

    expect(await screen.findByText("Slack")).toBeInTheDocument()
    expect(screen.getByText("Discord")).toBeInTheDocument()
    expect(screen.queryByText("Telegram")).not.toBeInTheDocument()
  })

  it("starts the personal connect flow from the management drawer", async () => {
    const user = userEvent.setup()
    const openSpy = vi.spyOn(window, "open").mockImplementation(() => null)

    mocks.listPersonalIntegrations.mockResolvedValue({
      scope: "personal",
      items: [
        {
          id: "personal:slack",
          provider: "slack",
          scope: "personal",
          display_name: "Slack",
          status: "disconnected",
          enabled: false,
          metadata: {},
          actions: ["connect"]
        }
      ]
    })
    mocks.connectPersonalIntegration.mockResolvedValue({
      provider: "slack",
      connection_id: "personal:slack",
      status: "ready",
      auth_url: "https://slack.example.test/oauth",
      auth_session_id: "session-123",
      expires_at: "2026-03-20T22:00:00+00:00"
    })

    renderWithQueryClient(<IntegrationManagementPage scope="personal" />)

    await user.click(await screen.findByRole("button", { name: "Manage" }))
    await user.click(await screen.findByRole("button", { name: "Connect" }))

    await waitFor(() => {
      expect(mocks.connectPersonalIntegration).toHaveBeenCalledWith("slack")
    })
    expect(openSpy).toHaveBeenCalledWith("https://slack.example.test/oauth", "_blank", "noopener,noreferrer")

    openSpy.mockRestore()
  }, 20000)

  it("updates and removes a personal integration from the management drawer", async () => {
    const user = userEvent.setup()

    mocks.listPersonalIntegrations.mockResolvedValue({
      scope: "personal",
      items: [
        {
          id: "personal:slack",
          provider: "slack",
          scope: "personal",
          display_name: "Slack",
          status: "connected",
          enabled: true,
          metadata: {},
          actions: ["disable", "remove"]
        }
      ]
    })
    mocks.updatePersonalIntegration.mockResolvedValue({
      id: "personal:slack",
      provider: "slack",
      scope: "personal",
      display_name: "Slack",
      status: "disabled",
      enabled: false,
      metadata: {},
      actions: ["enable", "remove"]
    })
    mocks.deletePersonalIntegration.mockResolvedValue({
      deleted: true,
      provider: "slack",
      connection_id: "personal:slack"
    })

    renderWithQueryClient(<IntegrationManagementPage scope="personal" />)

    await user.click(await screen.findByRole("button", { name: "Manage" }))
    await user.click(await screen.findByRole("button", { name: "Disable" }))

    await waitFor(() => {
      expect(mocks.updatePersonalIntegration).toHaveBeenCalledWith("slack", "personal:slack", { enabled: false })
    })

    await user.click(await screen.findByRole("button", { name: "Remove" }))

    await waitFor(() => {
      expect(mocks.deletePersonalIntegration).toHaveBeenCalledWith("slack", "personal:slack")
    })
  }, 20000)

  it("shows an unsupported-state message when personal integrations are unavailable on the server", async () => {
    fetchMock.mockResolvedValue({
      ok: true,
      json: async () => ({
        paths: {}
      })
    })

    renderWithQueryClient(<IntegrationManagementPage scope="personal" />)

    expect(
      await screen.findByRole("heading", {
        name: "Personal integrations are unavailable on this server"
      })
    ).toBeInTheDocument()
    expect(
      screen.getByText("The connected server does not advertise personal integration management.")
    ).toBeInTheDocument()
    // Diagnostics deliberately redact endpoint paths for display.
    expect(screen.getByLabelText("Diagnostics")).toHaveTextContent(
      "[server-endpoint]"
    )
    expect(mocks.listPersonalIntegrations).not.toHaveBeenCalled()
  })

  it("shows permission recovery copy for personal integration load failures", async () => {
    mocks.listPersonalIntegrations.mockRejectedValue(
      Object.assign(new Error("Request failed: 403 (GET /api/v1/integrations/personal)"), {
        status: 403
      })
    )

    renderWithQueryClient(<IntegrationManagementPage scope="personal" />)

    expect(
      await screen.findByRole("heading", {
        name: "You do not have access to personal integrations"
      })
    ).toBeInTheDocument()
    expect(
      screen.getByText("Use an account with access to personal integration management.")
    ).toBeInTheDocument()

    const diagnostics = screen.getByLabelText("Diagnostics")
    expect(within(diagnostics).getByText("[server-endpoint]")).toBeInTheDocument()
    expect(within(diagnostics).getByText("403")).toBeInTheDocument()
    expect(
      within(diagnostics).getByText("Request failed: 403 (GET [server-endpoint])")
    ).toBeInTheDocument()
  })

  it("keys workspace-scoped queries by the active org id", () => {
    expect(buildIntegrationQueryKey("workspace", 101, "overview")).toEqual([
      "integrations",
      "workspace",
      101,
      "overview"
    ])
    expect(buildIntegrationQueryKey("workspace", 202, "slack-policy")).toEqual([
      "integrations",
      "workspace",
      202,
      "slack-policy"
    ])
    expect(buildIntegrationQueryKey("personal", 101, "overview")).toEqual([
      "integrations",
      "personal",
      "overview"
    ])
  })

  it("refreshes workspace-scoped queries when the active org config updates", async () => {
    mockWorkspaceQueries()
    mocks.useCanonicalConnectionConfig.mockReturnValue({
      config: {
        serverUrl: "http://127.0.0.1:8000",
        authMode: "single-user",
        apiKey: "test-key",
        orgId: 101
      },
      loading: false
    })
    mocks.getTldwConfig.mockResolvedValue({
      serverUrl: "http://127.0.0.1:8000",
      authMode: "single-user",
      apiKey: "test-key",
      orgId: 202
    })

    renderWithQueryClient(<IntegrationManagementPage scope="workspace" />)

    expect(await screen.findByText("Slack")).toBeInTheDocument()
    expect(mocks.listWorkspaceIntegrations).toHaveBeenCalledTimes(1)

    window.dispatchEvent(new Event("tldw:config-updated"))

    await waitFor(() => {
      expect(mocks.getTldwConfig).toHaveBeenCalled()
      expect(mocks.listWorkspaceIntegrations).toHaveBeenCalledTimes(2)
    })
  })

  it("renders workspace slack, discord, and telegram controls", async () => {
    mockWorkspaceQueries()

    renderWithQueryClient(<IntegrationManagementPage scope="workspace" />)

    expect(await screen.findByText("Slack")).toBeInTheDocument()
    expect(screen.getByText("Discord")).toBeInTheDocument()
    expect(screen.getByText("Telegram")).toBeInTheDocument()
    expect(screen.getByText("Slack policy")).toBeInTheDocument()
    expect(screen.getByText("Telegram bot")).toBeInTheDocument()
  })

  it("shows Telegram linked-actor load failures as a degraded shared state", async () => {
    mockWorkspaceQueries()
    mocks.listWorkspaceTelegramLinkedActors.mockRejectedValue(
      Object.assign(
        new Error(
          "Telegram actors unavailable (GET /api/v1/integrations/workspace/telegram/linked-actors)"
        ),
        { status: 503 }
      )
    )

    renderWithQueryClient(<IntegrationManagementPage scope="workspace" />)

    expect(await screen.findByText("Degraded")).toBeInTheDocument()
    expect(screen.getByText("Workspace integrations are partially available")).toBeInTheDocument()
    expect(screen.getByLabelText("Diagnostics")).toHaveTextContent(
      "[server-endpoint]"
    )
    expect(screen.getByLabelText("Diagnostics")).toHaveTextContent("503")
  })

  it("preserves hidden Slack policy fields when saving visible settings", async () => {
    const user = userEvent.setup()

    mockWorkspaceQueries({
      slackPolicy: {
        allowed_commands: ["help", "status"],
        channel_allowlist: ["C-1"],
        channel_denylist: ["C-2"],
        strict_user_mapping: true,
        service_user_id: "U-service",
        user_mappings: { U123: "alice" },
        workspace_quota_per_minute: 12,
        user_quota_per_minute: 6,
        status_scope: "workspace_and_user"
      }
    })

    renderWithQueryClient(<IntegrationManagementPage scope="workspace" />)

    const slackCard = await findSlackPolicyCard()
    await user.click(
      await within(slackCard).findByRole("button", { name: "Save Slack policy" })
    )

    await waitFor(() => {
      expect(mocks.updateWorkspaceSlackPolicy).toHaveBeenCalledWith({
        allowed_commands: ["help", "status"],
        channel_allowlist: ["C-1"],
        channel_denylist: ["C-2"],
        default_response_mode: "thread",
        strict_user_mapping: true,
        service_user_id: "U-service",
        user_mappings: { U123: "alice" },
        workspace_quota_per_minute: 12,
        user_quota_per_minute: 6,
        status_scope: "workspace_and_user"
      })
    })
  }, 20000)

  it("surfaces Slack policy load failures with diagnostics and blocks saving defaults", async () => {
    mockWorkspaceQueries()
    mocks.getWorkspaceSlackPolicy.mockRejectedValue(
      Object.assign(
        new Error("Request failed: 404 (GET /api/v1/integrations/workspace/slack/policy)"),
        { status: 404 }
      )
    )

    renderWithQueryClient(<IntegrationManagementPage scope="workspace" />)

    const slackCard = await findSlackPolicyCard()
    expect(
      await within(slackCard).findByText("Unable to load Slack policy")
    ).toBeInTheDocument()
    const diagnostics = within(slackCard).getByLabelText("Diagnostics")
    expect(within(diagnostics).getByText("[server-endpoint]")).toBeInTheDocument()
    expect(within(diagnostics).getByText("404")).toBeInTheDocument()
    expect(
      within(slackCard).getByRole("button", { name: "Save Slack policy" })
    ).toBeDisabled()
  }, 20000)

  it("rejects zero-value Slack quotas instead of sending a no-op payload", async () => {
    mockWorkspaceQueries()

    renderWithQueryClient(<IntegrationManagementPage scope="workspace" />)

    // Scope role queries to the Slack policy card: whole-document role+name
    // scans over the antd tree take seconds and made this test time out
    // under parallel load.
    const slackCard = await findSlackPolicyCard()
    const quotaInput = await within(slackCard).findByRole("spinbutton", {
      name: "Workspace quota / min"
    })
    fireEvent.change(quotaInput, { target: { value: "0" } })
    fireEvent.blur(quotaInput)
    await userEvent
      .setup()
      .click(within(slackCard).getByRole("button", { name: "Save Slack policy" }))

    await waitFor(() => {
      expect(mocks.updateWorkspaceSlackPolicy).not.toHaveBeenCalled()
    })
  }, 20000)
})
