import React from "react"
import { act, fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { MemoryRouter, useLocation } from "react-router-dom"
import { beforeEach, describe, expect, it, vi } from "vitest"

import AgentTasksPage, { buildTaskDetailRequestUrl } from "../index"

const storageMocks = vi.hoisted(() => ({
  useStorage: vi.fn()
}))

const configMocks = vi.hoisted(() => ({
  getConfig: vi.fn()
}))

const deploymentMocks = vi.hoisted(() => ({
  isHostedTldwDeployment: vi.fn(() => false)
}))

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: (_key: string, fallback?: string) => fallback ?? _key
  })
}))

vi.mock("@plasmohq/storage/hook", () => ({
  useStorage: (...args: unknown[]) => storageMocks.useStorage(...args)
}))

vi.mock("@/services/tldw/TldwApiClient", () => ({
  tldwClient: {
    getConfig: (...args: unknown[]) => configMocks.getConfig(...args)
  }
}))

vi.mock("@/services/tldw/deployment-mode", () => ({
  isHostedTldwDeployment: () => deploymentMocks.isHostedTldwDeployment()
}))

const API_BASE = "http://127.0.0.1:8000/api/v1/agent-orchestration"
const PROJECTS_URL = `${API_BASE}/projects`
const PROJECTS_FOR_ALPHA_URL =
  `${PROJECTS_URL}?canonical_workspace_id=workspace-alpha&canonical_workspace_source=research_workspace`
const PROJECTS_FOR_BETA_URL =
  `${PROJECTS_URL}?canonical_workspace_id=workspace-beta&canonical_workspace_source=research_workspace`
const PROJECTS_FOR_MISSING_URL =
  `${PROJECTS_URL}?canonical_workspace_id=workspace-missing&canonical_workspace_source=research_workspace`

vi.mock("antd", () => {
  const formApi = {
    resetFields: vi.fn(),
    getFieldValue: vi.fn()
  }
  const Form = Object.assign(
    ({ children }: { children?: React.ReactNode }) => <form>{children}</form>,
    {
      useForm: () => [formApi],
      Item: ({ children }: { children?: React.ReactNode }) => <div>{children}</div>
    }
  )

  return {
    Alert: ({
      title,
      message,
      description
    }: {
      title?: React.ReactNode
      message?: React.ReactNode
      description?: React.ReactNode
    }) => (
      <div>
        <div>{message ?? title}</div>
        {description ? <div>{description}</div> : null}
      </div>
    ),
    Badge: ({ count }: { count?: React.ReactNode }) => <span>{count}</span>,
    Button: ({
      children,
      onClick,
      disabled
    }: {
      children?: React.ReactNode
      onClick?: (event?: React.MouseEvent<HTMLButtonElement>) => void
      disabled?: boolean
    }) => (
      <button type="button" disabled={disabled} onClick={onClick}>
        {children}
      </button>
    ),
    Card: ({
      title,
      extra,
      children
    }: {
      title?: React.ReactNode
      extra?: React.ReactNode
      children?: React.ReactNode
    }) => (
      <section>
        {title}
        {extra}
        {children}
      </section>
    ),
    Collapse: ({ children }: { children?: React.ReactNode }) => <div>{children}</div>,
    Empty: ({
      description,
      children
    }: {
      description?: React.ReactNode
      children?: React.ReactNode
    }) => (
      <div>
        <div>{description}</div>
        {children}
      </div>
    ),
    Form,
    Input: Object.assign(() => <input />, {
      TextArea: () => <textarea />
    }),
    Modal: ({ children }: { children?: React.ReactNode }) => <div>{children}</div>,
    Select: ({
      options = [],
      value,
      onChange,
      placeholder,
      "aria-label": ariaLabel
    }: {
      options?: Array<{ value: string | number; label: React.ReactNode }>
      value?: string | number
      onChange?: (value: string | number | undefined) => void
      placeholder?: React.ReactNode
      "aria-label"?: string
    }) => (
      <select
        aria-label={
          ariaLabel || (typeof placeholder === "string" ? placeholder : "select")
        }
        value={value ?? ""}
        onChange={(event) => onChange?.(event.target.value || undefined)}
      >
        {placeholder ? <option value="">{placeholder}</option> : null}
        {options.map((option) => (
          <option key={String(option.value)} value={option.value}>
            {option.label}
          </option>
        ))}
      </select>
    ),
    Spin: () => <div>Loading...</div>,
    Tag: ({ children }: { children?: React.ReactNode }) => <span>{children}</span>,
    Tooltip: ({ children }: { children?: React.ReactNode }) => <>{children}</>
  }
})

const LocationProbe = () => {
  const location = useLocation()
  return (
    <div data-testid="agent-tasks-route">
      {location.pathname}
      {location.search}
    </div>
  )
}

const renderAgentTasksPage = (route = "/agent-tasks") =>
  render(
    <MemoryRouter initialEntries={[route]}>
      <AgentTasksPage />
    </MemoryRouter>
  )

const renderAgentTasksPageWithRouteProbe = (route = "/agent-tasks") =>
  render(
    <MemoryRouter initialEntries={[route]}>
      <AgentTasksPage />
      <LocationProbe />
    </MemoryRouter>
  )

const deferred = <T,>() => {
  let resolve!: (value: T) => void
  let reject!: (reason?: unknown) => void
  const promise = new Promise<T>((promiseResolve, promiseReject) => {
    resolve = promiseResolve
    reject = promiseReject
  })
  return { promise, resolve, reject }
}

describe("AgentTasksPage connection and payload normalization", () => {
  beforeEach(() => {
    vi.clearAllMocks()
    deploymentMocks.isHostedTldwDeployment.mockReturnValue(false)
    window.location.hash = ""

    storageMocks.useStorage.mockImplementation((key: string, fallback: string) => {
      if (key === "serverUrl") return ["http://localhost:8000", vi.fn()]
      if (key === "authMode") return ["single-user", vi.fn()]
      if (key === "apiKey") return ["", vi.fn()]
      if (key === "accessToken") return ["", vi.fn()]
      return [fallback, vi.fn()]
    })

    configMocks.getConfig.mockResolvedValue({
      serverUrl: "http://127.0.0.1:8000",
      authMode: "single-user",
      apiKey: "real-key",
      accessToken: ""
    })

    vi.stubGlobal(
      "fetch",
      vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input)

        if (url === "http://127.0.0.1:8000/openapi.json") {
          return {
            ok: true,
            json: async () => ({
              paths: {
                "/api/v1/agent-orchestration/projects": {},
              }
            })
          }
        }

        if (url === "http://127.0.0.1:8000/api/v1/acp/health") {
          expect((init?.headers as Record<string, string>)?.["X-API-KEY"]).toBe("real-key")
          return {
            ok: true,
            json: async () => ({
              runner: "ok",
              agent: "ok",
              api_keys: "ok"
            })
          }
        }

        if (url === "http://127.0.0.1:8000/api/v1/agent-orchestration/projects") {
          expect((init?.headers as Record<string, string>)?.["X-API-KEY"]).toBe("real-key")
          return {
            ok: true,
            json: async () => [
              {
                id: 7,
                name: "Research Project",
                user_id: 1,
                created_at: "2026-03-20T19:00:00Z",
                task_summary: {
                  total_tasks: 1,
                  status_counts: {
                    todo: 1
                  }
                }
              }
            ]
          }
        }

        if (url === "http://127.0.0.1:8000/api/v1/agent-orchestration/projects/7/tasks") {
          expect((init?.headers as Record<string, string>)?.["X-API-KEY"]).toBe("real-key")
          return {
            ok: true,
            json: async () => [
              {
                id: 11,
                project_id: 7,
                title: "Draft spec",
                status: "todo",
                review_count: 0,
                max_review_attempts: 3,
                created_at: "2026-03-20T19:00:00Z",
                updated_at: "2026-03-20T19:00:00Z"
              }
            ]
          }
        }

        throw new Error(`unexpected fetch: ${url}`)
      })
    )
  })

  it("builds task detail URLs with optional redacted run summaries", () => {
    expect(buildTaskDetailRequestUrl(API_BASE, 11)).toBe(`${API_BASE}/tasks/11`)
    expect(
      buildTaskDetailRequestUrl(API_BASE, 11, { runSummaryMode: "full" })
    ).toBe(`${API_BASE}/tasks/11`)
    expect(
      buildTaskDetailRequestUrl(API_BASE, 11, { runSummaryMode: "redacted" })
    ).toBe(`${API_BASE}/tasks/11?run_summary_mode=redacted`)
  })

  describe("selected project's tasks", () => {
    const projectTasks = (project: number, title: string) => Response.json([{
      id: project * 10, project_id: project, title, status: "review",
      review_count: 0, max_review_attempts: 3
    }])

    const mountProjects = () => {
      const fallback = global.fetch
      const lists = new Map<number, ReturnType<typeof deferred<Response>>[]>()
      const reviews = new Map<string, ReturnType<typeof deferred<Response>>>()
      const details = new Map<string, ReturnType<typeof deferred<Response>>>()
      vi.stubGlobal("fetch", vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
        const url = String(input)
        if (url === PROJECTS_URL) {
          return Response.json([{ id: 7, name: "Alpha" }, { id: 8, name: "Beta" }])
        }
        for (const id of [7, 8]) {
          if (url === `${PROJECTS_URL}/${id}/tasks`) {
            const request = deferred<Response>()
            const requests = lists.get(id) ?? []
            requests.push(request)
            lists.set(id, requests)
            return request.promise
          }
          if (url === `${API_BASE}/tasks/${id * 10}/review` && init?.method === "POST") {
            const request = deferred<Response>()
            reviews.set(url, request)
            return request.promise
          }
          if (url === buildTaskDetailRequestUrl(API_BASE, id * 10)) {
            const request = deferred<Response>()
            details.set(url, request)
            return request.promise
          }
        }
        return fallback(input, init)
      }))
      const page = renderAgentTasksPage()
      const select = async (name: string) => fireEvent.click(await screen.findByText(name, { exact: true }))
      return { select, lists, reviews, details, page }
    }

    it.each(["success", "failure", "unsupported"] as const)(
      "keeps Beta's rows and review target after Alpha's late %s", async (outcome) => {
        const { select, lists, reviews } = mountProjects()
        await select("Alpha")
        await select("Beta")
        await act(async () => lists.get(8)![0].resolve(projectTasks(8, "Beta review")))
        await screen.findByText("Beta review")
        await act(async () => {
          const alpha = lists.get(7)![0]
          if (outcome === "success") alpha.resolve(projectTasks(7, "Obsolete Alpha review"))
          else if (outcome === "failure") alpha.reject(new Error("Old Alpha failure"))
          else alpha.resolve(new Response(null, { status: 404 }))
        })
        expect(screen.queryByText("Old Alpha failure")).not.toBeInTheDocument()
        expect(screen.queryByText("Obsolete Alpha review")).not.toBeInTheDocument()
        expect(screen.getByText("Beta review")).toBeVisible()
        fireEvent.click(screen.getByRole("button", { name: "Approve" }))
        const url = `${API_BASE}/tasks/80/review`
        expect([...reviews.keys()]).toEqual([url])
        await act(async () => reviews.get(url)!.resolve(Response.json({})))
        expect(lists.get(7)).toHaveLength(1)
        expect(lists.get(8)).toHaveLength(2)
        await act(async () => lists.get(8)![1].resolve(Response.json([])))
        expect(screen.getByText("No tasks yet")).toBeVisible()
      }
    )

    it("keeps a returned project's loading state and its newest list", async () => {
      const { select, lists } = mountProjects()
      await select("Alpha")
      await select("Beta")
      await select("Alpha")
      await act(async () => lists.get(7)![0].resolve(projectTasks(7, "First visit to Alpha")))
      expect(screen.queryByText("First visit to Alpha")).not.toBeInTheDocument()
      expect(screen.getByText("Loading...")).toBeVisible()
      await act(async () => lists.get(7)![1].resolve(projectTasks(7, "Current Alpha review")))
      await act(async () => lists.get(8)![0].resolve(projectTasks(8, "Old Beta review")))
      expect(screen.getByText("Current Alpha review")).toBeVisible()
    })

    it.each([200, 404])("ignores a previous project's review completion (%s)", async (status) => {
      const { select, lists, reviews } = mountProjects()
      await select("Alpha")
      await act(async () => lists.get(7)![0].resolve(projectTasks(7, "Alpha review")))
      fireEvent.click(screen.getByRole("button", { name: "Approve" }))
      await select("Beta")
      expect(screen.queryByRole("button", { name: "Approve" })).not.toBeInTheDocument()
      await act(async () => lists.get(8)![0].resolve(projectTasks(8, "Beta review")))
      await act(async () => reviews.get(`${API_BASE}/tasks/70/review`)!.resolve(new Response(null, { status })))
      expect(lists.get(7)).toHaveLength(1)
      expect(screen.getByText("Beta review")).toBeVisible()
    })

    it("drops a pending diagnostic when its project is left", async () => {
      const { select, lists, details } = mountProjects()
      await select("Alpha")
      await act(async () => lists.get(7)![0].resolve(projectTasks(7, "Alpha review")))
      fireEvent.click(screen.getByRole("button", { name: "Inspect" }))
      await select("Beta")
      await act(async () => lists.get(8)![0].resolve(projectTasks(8, "Beta review")))
      await act(async () => details.get(buildTaskDetailRequestUrl(API_BASE, 70))!
        .resolve(new Response(null, { status: 404 })))
      expect(screen.getByText("Beta review")).toBeVisible()
    })

    it("retires the previous task list while a different server connection resolves", async () => {
      const { select, lists, page } = mountProjects()
      await select("Alpha")
      const nextConfig = deferred<{ serverUrl: string; authMode: string; apiKey: string }>()
      configMocks.getConfig.mockReturnValue(nextConfig.promise)
      storageMocks.useStorage.mockImplementation((key: string, fallback: unknown) =>
        [key === "serverUrl" ? "http://localhost:9000" : fallback, vi.fn()]
      )
      page.rerender(<MemoryRouter><AgentTasksPage /></MemoryRouter>)
      await act(async () => lists.get(7)![0].resolve(projectTasks(7, "Previous server review")))
      expect(screen.queryByText("Previous server review")).not.toBeInTheDocument()
      expect(screen.queryByRole("button", { name: "Approve" })).not.toBeInTheDocument()
      await act(async () => nextConfig.resolve({
        serverUrl: "http://localhost:9000", authMode: "single-user", apiKey: "new-fixture"
      }))
      expect(screen.queryByText("Previous server review")).not.toBeInTheDocument()
    })
  })

  it("loads projects and tasks from canonical config-backed requests even when legacy storage is stale", async () => {
    renderAgentTasksPage()

    const projectButton = await screen.findByText("Research Project")
    expect(projectButton).toBeInTheDocument()

    fireEvent.click(projectButton)

    expect(await screen.findByText("Draft spec")).toBeInTheDocument()

    await waitFor(() => {
      expect(global.fetch).toHaveBeenCalledTimes(4)
    })
  })

  it("shows an unsupported-state message instead of surfacing raw HTTP 404 when orchestration routes are absent", async () => {
    vi.stubGlobal(
      "fetch",
      vi.fn(async () => ({
        ok: false,
        status: 404,
        json: async () => ({
          detail: "Not Found"
        })
      }))
    )

    renderAgentTasksPage()

    expect(await screen.findByText("Agent orchestration unavailable")).toBeInTheDocument()
    const recovery = screen.getByTestId("agent-tasks-unsupported-recovery")
    expect(recovery).toHaveAttribute("data-ds-component", "RecoveryCallout")
    expect(
      screen.getByText("This server does not expose agent orchestration endpoints.")
    ).toBeInTheDocument()
    const diagnostics = within(recovery).getByLabelText("Diagnostics")
    expect(diagnostics).toHaveTextContent("GET")
    expect(diagnostics).toHaveTextContent("[server-endpoint]")
    expect(diagnostics).toHaveTextContent("[server-url]")
    expect(diagnostics).not.toHaveTextContent("/api/v1/agent-orchestration/projects")
    expect(diagnostics).not.toHaveTextContent("http://127.0.0.1:8000")
    expect(screen.queryByText("HTTP 404")).toBeNull()
  })

  it("uses the OpenAPI spec to suppress project probes when orchestration routes are absent", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url === "http://127.0.0.1:8000/openapi.json") {
        return {
          ok: true,
          json: async () => ({
            paths: {
              "/api/v1/health": {}
            }
          })
        }
      }
      if (url === "http://127.0.0.1:8000/api/v1/acp/health") {
        return {
          ok: true,
          json: async () => ({
            runner: "ok",
            agent: "ok",
            api_keys: "ok"
          })
        }
      }
      throw new Error(`unexpected fetch: ${url}`)
    })
    vi.stubGlobal("fetch", fetchMock)

    renderAgentTasksPage()

    expect(await screen.findByText("Agent orchestration unavailable")).toBeInTheDocument()
    expect(fetchMock).toHaveBeenCalledTimes(2)
    expect(fetchMock).toHaveBeenCalledWith(
      "http://127.0.0.1:8000/openapi.json"
    )
  })

  it("shows actionable ACP setup gaps from the shared health state", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url === "http://127.0.0.1:8000/openapi.json") {
        return {
          ok: true,
          json: async () => ({
            paths: {
              "/api/v1/agent-orchestration/projects": {},
            }
          })
        }
      }
      if (url === "http://127.0.0.1:8000/api/v1/acp/health") {
        expect((init?.headers as Record<string, string>)?.["X-API-KEY"]).toBe("real-key")
        return {
          ok: true,
          json: async () => ({
            runner: {
              status: "missing",
              source: "PATH"
            },
            agents: [
              {
                agent_type: "codex",
                status: "unavailable",
                api_key_set: false
              }
            ],
            overall: "unavailable",
            message: "ACP runner not found"
          })
        }
      }
      if (url === "http://127.0.0.1:8000/api/v1/agent-orchestration/projects") {
        return {
          ok: true,
          json: async () => []
        }
      }
      throw new Error(`unexpected fetch: ${url}`)
    })
    vi.stubGlobal("fetch", fetchMock)

    const { container } = renderAgentTasksPage()

    expect(await screen.findByText("ACP setup needs attention")).toBeInTheDocument()
    const statePanel = screen.getByTestId("agent-tasks-acp-setup-state")
    expect(statePanel).toHaveAttribute("data-ds-component", "StatePanel")
    expect(
      screen
        .getByText("ACP setup needs attention")
        .closest('[data-ds-component="StatePanel"]')
    ).toBeInTheDocument()
    expect(container.querySelectorAll('[data-ds-component="Alert"]')).toHaveLength(0)
    expect(screen.getByText("Runner is missing")).toBeInTheDocument()
    expect(screen.getByText("API keys are missing")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: /open agent registry/i })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: /open acp playground/i })).toBeInTheDocument()
  })

  it("omits stored ACP credentials from hosted-mode proxy requests", async () => {
    deploymentMocks.isHostedTldwDeployment.mockReturnValue(true)
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      const headers = (init?.headers as Record<string, string> | undefined) ?? {}
      if (url === "/openapi.json") {
        return {
          ok: true,
          json: async () => ({
            paths: {
              "/api/v1/agent-orchestration/projects": {},
            }
          })
        }
      }
      if (url === "/api/proxy/acp/health") {
        expect(headers["X-API-KEY"]).toBeUndefined()
        expect(headers.Authorization).toBeUndefined()
        return {
          ok: true,
          json: async () => ({
            runner: "ok",
            agent: "ok",
            api_keys: "ok"
          })
        }
      }
      if (url === "/api/proxy/agent-orchestration/projects") {
        expect(headers["X-API-KEY"]).toBeUndefined()
        expect(headers.Authorization).toBeUndefined()
        return {
          ok: true,
          json: async () => []
        }
      }
      throw new Error(`unexpected fetch: ${url}`)
    })
    vi.stubGlobal("fetch", fetchMock)

    renderAgentTasksPage()

    expect(await screen.findByText("No projects yet")).toBeInTheDocument()
    expect(fetchMock).toHaveBeenCalledWith(
      "/api/proxy/agent-orchestration/projects",
      expect.objectContaining({
        headers: { "Content-Type": "application/json" }
      })
    )
  })

  it("opens task run diagnostics from enriched task detail without manual ID copying", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url === "http://127.0.0.1:8000/openapi.json") {
        return {
          ok: true,
          json: async () => ({
            paths: {
              "/api/v1/agent-orchestration/projects": {},
            }
          })
        }
      }
      if (url === "http://127.0.0.1:8000/api/v1/acp/health") {
        return {
          ok: true,
          json: async () => ({
            runner: "ok",
            agent: "ok",
            api_keys: "ok"
          })
        }
      }
      if (url === PROJECTS_URL) {
        return {
          ok: true,
          json: async () => [
            {
              id: 7,
              name: "Research Project",
              user_id: 1,
              created_at: "2026-03-20T19:00:00Z"
            }
          ]
        }
      }
      if (url === "http://127.0.0.1:8000/api/v1/agent-orchestration/projects/7/tasks") {
        return {
          ok: true,
          json: async () => [
            {
              id: 11,
              project_id: 7,
              title: "Draft spec",
              status: "triage",
              review_count: 1,
              max_review_attempts: 3,
              created_at: "2026-03-20T19:00:00Z",
              updated_at: "2026-03-20T19:00:00Z"
            }
          ]
        }
      }
      if (url === "http://127.0.0.1:8000/api/v1/agent-orchestration/tasks/11") {
        expect((init?.headers as Record<string, string>)?.["X-API-KEY"]).toBe("real-key")
        return {
          ok: true,
          json: async () => ({
            id: 11,
            project_id: 7,
            title: "Draft spec",
            status: "triage",
            review_count: 1,
            max_review_attempts: 3,
            created_at: "2026-03-20T19:00:00Z",
            updated_at: "2026-03-20T19:00:00Z",
            reviews: [
              {
                reviewer: "reviewer-agent",
                approved: false,
                feedback: "Needs citations",
                created_at: "2026-03-20T19:10:00Z"
              }
            ],
            runs: [
              {
                id: 51,
                task_id: 11,
                session_id: "sess-1",
                agent_type: "codex",
                status: "failed",
                error: "Workspace root not allowed",
                started_at: "2026-03-20T19:00:00Z",
                session: {
                  session_id: "sess-1",
                  available: true,
                  links: {
                    diagnostics: "/api/v1/acp/sessions/sess-1/diagnostics",
                    artifacts: "/api/v1/acp/sessions/sess-1/artifacts",
                    audit: "/api/v1/acp/sessions/sess-1/audit"
                  }
                },
                history: {
                  event_count: 3,
                  audit_event_count: 2,
                  artifact_count: 1,
                  diagnostic_count: 1,
                  tool_call_count: 4,
                  result: {
                    role: "assistant",
                    preview: "I could not access the workspace."
                  }
                },
                failure_context: {
                  reason_code: "workspace_root_not_allowed",
                  message: "Workspace root not allowed",
                  source: "session_diagnostic"
                },
                review_decision: {
                  available: true,
                  approved: false,
                  reviewer: "reviewer-agent",
                  feedback_preview: "Needs citations"
                }
              }
            ]
          })
        }
      }
      throw new Error(`unexpected fetch: ${url}`)
    })
    vi.stubGlobal("fetch", fetchMock)

    renderAgentTasksPageWithRouteProbe()

    const projectButton = await screen.findByText("Research Project")
    fireEvent.click(projectButton)
    expect(await screen.findByText("Draft spec")).toBeInTheDocument()
    expect(
      screen
        .getByText("Needs human attention")
        .closest('[data-ds-component="Badge"]')
    ).toBeInTheDocument()

    fireEvent.click(screen.getByRole("button", { name: /inspect/i }))

    expect(await screen.findByText("Run #51")).toBeInTheDocument()
    expect(screen.getByText("sess-1")).toBeInTheDocument()
    expect(screen.getByText("workspace_root_not_allowed")).toBeInTheDocument()
    expect(screen.getByText("Workspace root not allowed")).toBeInTheDocument()
    expect(screen.getByRole("button", { name: /open diagnostics/i })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: /open artifacts/i })).toBeInTheDocument()
    expect(screen.getByText("Needs citations")).toBeInTheDocument()
    for (const [label, suffix] of [
      ["Open session", ""],
      ["Open diagnostics", "&view=diagnostics"],
      ["Open artifacts", "&view=artifacts"],
      ["Open audit", "&view=audit"]
    ]) {
      fireEvent.click(screen.getByRole("button", { name: label }))
      await waitFor(() => expect(screen.getByTestId("agent-tasks-route")).toHaveTextContent(`/acp-playground?session=sess-1${suffix}`))
    }
  })

  it("uses the route workspace filter to show only linked canonical workspace projects and tasks", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url === "http://127.0.0.1:8000/openapi.json") {
        return {
          ok: true,
          json: async () => ({
            paths: {
              "/api/v1/agent-orchestration/projects": {},
            }
          })
        }
      }
      if (url === "http://127.0.0.1:8000/api/v1/acp/health") {
        return {
          ok: true,
          json: async () => ({
            runner: "ok",
            agent: "ok",
            api_keys: "ok"
          })
        }
      }
      if (url === PROJECTS_FOR_ALPHA_URL) {
        return {
          ok: true,
          json: async () => [
            {
              id: 7,
              name: "Alpha Project",
              user_id: 1,
              created_at: "2026-03-20T19:00:00Z",
              canonical_workspace: {
                acp_workspace_id: 33,
                canonical_workspace_id: "workspace-alpha",
                canonical_workspace_source: "research_workspace",
                link_status: "linked"
              },
              task_summary: {
                total_tasks: 1,
                status_counts: {
                  todo: 1
                }
              }
            },
          ]
        }
      }
      if (url === PROJECTS_FOR_BETA_URL) {
        return {
          ok: true,
          json: async () => [
            {
              id: 8,
              name: "Beta Project",
              user_id: 1,
              created_at: "2026-03-20T19:00:00Z",
              canonical_workspace: {
                acp_workspace_id: 34,
                canonical_workspace_id: "workspace-beta",
                canonical_workspace_source: "research_workspace",
                link_status: "linked"
              },
              task_summary: {
                total_tasks: 1,
                status_counts: {
                  todo: 1
                }
              }
            }
          ]
        }
      }
      if (url === PROJECTS_URL) {
        return {
          ok: true,
          json: async () => [
            {
              id: 7,
              name: "Alpha Project",
              user_id: 1,
              created_at: "2026-03-20T19:00:00Z",
              canonical_workspace: {
                acp_workspace_id: 33,
                canonical_workspace_id: "workspace-alpha",
                canonical_workspace_source: "research_workspace",
                link_status: "linked"
              }
            },
            {
              id: 8,
              name: "Beta Project",
              user_id: 1,
              created_at: "2026-03-20T19:00:00Z",
              canonical_workspace: {
                acp_workspace_id: 34,
                canonical_workspace_id: "workspace-beta",
                canonical_workspace_source: "research_workspace",
                link_status: "linked"
              }
            }
          ]
        }
      }
      if (url === "http://127.0.0.1:8000/api/v1/agent-orchestration/projects/7/tasks") {
        return {
          ok: true,
          json: async () => [
            {
              id: 11,
              project_id: 7,
              title: "Alpha task",
              status: "todo",
              review_count: 0,
              max_review_attempts: 3,
              created_at: "2026-03-20T19:00:00Z",
              updated_at: "2026-03-20T19:00:00Z"
            }
          ]
        }
      }
      if (url === "http://127.0.0.1:8000/api/v1/agent-orchestration/projects/8/tasks") {
        throw new Error("filtered workspace should not request beta tasks")
      }
      throw new Error(`unexpected fetch: ${url}`)
    })
    vi.stubGlobal("fetch", fetchMock)

    renderAgentTasksPageWithRouteProbe("/agent-tasks?workspace=workspace-alpha")

    expect(await screen.findByText("Alpha Project")).toBeInTheDocument()
    expect(screen.getByTestId("agent-tasks-route")).toHaveTextContent(
      "/agent-tasks?workspace=workspace-alpha"
    )
    expect(screen.queryByText("Beta Project")).toBeNull()
    expect(screen.getAllByText("Workspace: workspace-alpha").length).toBeGreaterThan(0)

    fireEvent.click(screen.getByText("Alpha Project"))

    expect(await screen.findByText("Alpha task")).toBeInTheDocument()
    expect(fetchMock).not.toHaveBeenCalledWith(
      "http://127.0.0.1:8000/api/v1/agent-orchestration/projects/8/tasks",
      expect.anything()
    )

    fireEvent.change(screen.getByLabelText("Workspace filter"), {
      target: { value: "__all_workspaces__" }
    })

    expect(screen.getByTestId("agent-tasks-route")).toHaveTextContent(
      "/agent-tasks"
    )
    expect(await screen.findByText("Beta Project")).toBeInTheDocument()

    fireEvent.change(screen.getByLabelText("Workspace filter"), {
      target: { value: "workspace-beta" }
    })

    expect(screen.getByTestId("agent-tasks-route")).toHaveTextContent(
      "/agent-tasks?workspace=workspace-beta"
    )
    expect(await screen.findByText("Beta Project")).toBeInTheDocument()
    expect(screen.queryByText("Alpha Project")).toBeNull()
  })

  it("ignores stale project responses after the workspace filter changes", async () => {
    const alphaProjects = deferred<{ ok: boolean; json: () => Promise<unknown[]> }>()
    const betaProjects = deferred<{ ok: boolean; json: () => Promise<unknown[]> }>()

    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url === "http://127.0.0.1:8000/openapi.json") {
        return {
          ok: true,
          json: async () => ({
            paths: {
              "/api/v1/agent-orchestration/projects": {},
            }
          })
        }
      }
      if (url === "http://127.0.0.1:8000/api/v1/acp/health") {
        return {
          ok: true,
          json: async () => ({
            runner: "ok",
            agent: "ok",
            api_keys: "ok"
          })
        }
      }
      if (url === PROJECTS_URL) {
        return {
          ok: true,
          json: async () => [
            {
              id: 7,
              name: "Race Alpha Project",
              user_id: 1,
              created_at: "2026-03-20T19:00:00Z",
              canonical_workspace: {
                acp_workspace_id: 37,
                canonical_workspace_id: "workspace-alpha",
                canonical_workspace_source: "research_workspace",
                link_status: "linked"
              }
            },
            {
              id: 8,
              name: "Race Beta Project",
              user_id: 1,
              created_at: "2026-03-20T19:00:00Z",
              canonical_workspace: {
                acp_workspace_id: 38,
                canonical_workspace_id: "workspace-beta",
                canonical_workspace_source: "research_workspace",
                link_status: "linked"
              }
            }
          ]
        }
      }
      if (url === PROJECTS_FOR_ALPHA_URL) {
        return alphaProjects.promise
      }
      if (url === PROJECTS_FOR_BETA_URL) {
        return betaProjects.promise
      }
      throw new Error(`unexpected fetch: ${url}`)
    })
    vi.stubGlobal("fetch", fetchMock)

    renderAgentTasksPageWithRouteProbe()

    expect(await screen.findByText("Race Alpha Project")).toBeInTheDocument()
    expect(screen.getByText("Race Beta Project")).toBeInTheDocument()

    fireEvent.change(screen.getByLabelText("Workspace filter"), {
      target: { value: "workspace-alpha" }
    })
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(PROJECTS_FOR_ALPHA_URL, expect.anything())
    })

    fireEvent.change(screen.getByLabelText("Workspace filter"), {
      target: { value: "workspace-beta" }
    })
    await waitFor(() => {
      expect(fetchMock).toHaveBeenCalledWith(PROJECTS_FOR_BETA_URL, expect.anything())
    })

    betaProjects.resolve({
      ok: true,
      json: async () => [
        {
          id: 8,
          name: "Race Beta Project",
          user_id: 1,
          created_at: "2026-03-20T19:00:00Z",
          canonical_workspace: {
            acp_workspace_id: 38,
            canonical_workspace_id: "workspace-beta",
            canonical_workspace_source: "research_workspace",
            link_status: "linked"
          }
        }
      ]
    })

    await waitFor(() => {
      expect(screen.queryByText("Race Alpha Project")).toBeNull()
    })
    expect(screen.getByTestId("agent-tasks-route")).toHaveTextContent(
      "/agent-tasks?workspace=workspace-beta"
    )

    alphaProjects.resolve({
      ok: true,
      json: async () => [
        {
          id: 7,
          name: "Race Alpha Project",
          user_id: 1,
          created_at: "2026-03-20T19:00:00Z",
          canonical_workspace: {
            acp_workspace_id: 37,
            canonical_workspace_id: "workspace-alpha",
            canonical_workspace_source: "research_workspace",
            link_status: "linked"
          }
        }
      ]
    })

    await waitFor(() => {
      expect(screen.queryByText("Race Alpha Project")).toBeNull()
    })
    expect(screen.getByTestId("agent-tasks-route")).toHaveTextContent(
      "/agent-tasks?workspace=workspace-beta"
    )
  })

  it.each([
    ["Open Research Workspace", "/research"],
    ["Open ACP Playground", "/acp-playground"]
  ])("surfaces workspace setup gaps and routes %s through the active router", async (label, target) => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url === "http://127.0.0.1:8000/openapi.json") {
        return {
          ok: true,
          json: async () => ({
            paths: {
              "/api/v1/agent-orchestration/projects": {},
            }
          })
        }
      }
      if (url === "http://127.0.0.1:8000/api/v1/acp/health") {
        return {
          ok: true,
          json: async () => ({
            runner: "ok",
            agent: "ok",
            api_keys: "ok"
          })
        }
      }
      if (url === PROJECTS_FOR_MISSING_URL) {
        return {
          ok: true,
          json: async () => []
        }
      }
      throw new Error(`unexpected fetch: ${url}`)
    })
    vi.stubGlobal("fetch", fetchMock)

    const { container } = renderAgentTasksPageWithRouteProbe(
      "/agent-tasks?workspace=workspace-missing"
    )

    expect(await screen.findByText("Workspace setup needs attention")).toBeInTheDocument()
    const statePanel = screen.getByTestId("agent-tasks-workspace-setup-state")
    expect(statePanel).toHaveAttribute("data-ds-component", "StatePanel")
    expect(
      screen
        .getByText("Workspace setup needs attention")
        .closest('[data-ds-component="StatePanel"]')
    ).toBeInTheDocument()
    expect(container.querySelectorAll('[data-ds-component="Alert"]')).toHaveLength(0)
    expect(
      screen.getByText("No ACP execution workspace is linked to workspace-missing")
    ).toBeInTheDocument()
    expect(
      screen.getByText(
        "Create an agent task from Research Workspace so the execution root, environment, and MCP readiness can be validated before dispatch."
      )
    ).toBeInTheDocument()
    expect(screen.getByRole("button", { name: /open research workspace/i })).toBeInTheDocument()
    expect(screen.getByRole("button", { name: /open acp playground/i })).toBeInTheDocument()
    fireEvent.click(screen.getByRole("button", { name: label }))
    await waitFor(() => expect(screen.getByTestId("agent-tasks-route")).toHaveTextContent(target))
  })

  it("does not report missing workspace setup when project loading failed", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url === "http://127.0.0.1:8000/openapi.json") {
        return {
          ok: true,
          json: async () => ({
            paths: {
              "/api/v1/agent-orchestration/projects": {},
            }
          })
        }
      }
      if (url === "http://127.0.0.1:8000/api/v1/acp/health") {
        return {
          ok: true,
          json: async () => ({
            runner: "ok",
            agent: "ok",
            api_keys: "ok"
          })
        }
      }
      if (url === PROJECTS_FOR_ALPHA_URL) {
        return {
          ok: false,
          status: 503,
          json: async () => ({
            detail: "Project API unavailable"
          })
        }
      }
      throw new Error(`unexpected fetch: ${url}`)
    })
    vi.stubGlobal("fetch", fetchMock)

    renderAgentTasksPage("/agent-tasks?workspace=workspace-alpha")

    const recovery = await screen.findByTestId("agent-tasks-projects-load-recovery")
    expect(recovery).toHaveAttribute("data-ds-component", "RecoveryCallout")
    expect(
      screen.getByRole("heading", { name: "Agent tasks could not load" })
    ).toBeInTheDocument()
    const diagnostics = within(recovery).getByLabelText("Diagnostics")
    expect(diagnostics).toHaveTextContent("GET")
    expect(diagnostics).toHaveTextContent("[server-endpoint]")
    expect(diagnostics).toHaveTextContent("[server-url]")
    expect(diagnostics).toHaveTextContent("503")
    expect(diagnostics).toHaveTextContent("Project API unavailable")
    expect(diagnostics).not.toHaveTextContent(
      "/api/v1/agent-orchestration/projects?canonical_workspace_id=workspace-alpha&canonical_workspace_source=research_workspace"
    )
    expect(diagnostics).not.toHaveTextContent("http://127.0.0.1:8000")
    expect(screen.getByRole("button", { name: "Try again" })).toBeInTheDocument()
    expect(screen.queryByText("Workspace setup needs attention")).toBeNull()
    expect(
      screen.queryByText("No ACP execution workspace is linked to workspace-alpha")
    ).toBeNull()
  })

  it("does not show an unlinked workspace warning when another matching project is linked", async () => {
    const fetchMock = vi.fn(async (input: RequestInfo | URL) => {
      const url = String(input)
      if (url === "http://127.0.0.1:8000/openapi.json") {
        return {
          ok: true,
          json: async () => ({
            paths: {
              "/api/v1/agent-orchestration/projects": {},
            }
          })
        }
      }
      if (url === "http://127.0.0.1:8000/api/v1/acp/health") {
        return {
          ok: true,
          json: async () => ({
            runner: "ok",
            agent: "ok",
            api_keys: "ok"
          })
        }
      }
      if (url === PROJECTS_FOR_ALPHA_URL) {
        return {
          ok: true,
          json: async () => [
            {
              id: 7,
              name: "Linked Alpha Project",
              user_id: 1,
              created_at: "2026-03-20T19:00:00Z",
              canonical_workspace: {
                acp_workspace_id: 33,
                canonical_workspace_id: "workspace-alpha",
                canonical_workspace_source: "research_workspace",
                link_status: "linked"
              }
            },
            {
              id: 8,
              name: "Stale Alpha Project",
              user_id: 1,
              created_at: "2026-03-20T19:00:00Z",
              canonical_workspace: {
                acp_workspace_id: 34,
                canonical_workspace_id: "workspace-alpha",
                canonical_workspace_source: "research_workspace",
                link_status: "conflict"
              }
            }
          ]
        }
      }
      throw new Error(`unexpected fetch: ${url}`)
    })
    vi.stubGlobal("fetch", fetchMock)

    renderAgentTasksPage("/agent-tasks?workspace=workspace-alpha")

    expect(await screen.findByText("Linked Alpha Project")).toBeInTheDocument()
    expect(screen.getByText("Stale Alpha Project")).toBeInTheDocument()
    expect(screen.queryByText("Workspace setup needs attention")).toBeNull()
    expect(screen.queryByText("ACP execution workspace link is conflict")).toBeNull()
  })

  it("lets a triaged task retry through the existing dispatch endpoint", async () => {
    const fallbackFetch = global.fetch
    const dispatch = deferred<Response>()
    let retried = false
    const fetchMock = vi.fn(async (input: RequestInfo | URL, init?: RequestInit) => {
      const url = String(input)
      if (url === `${API_BASE}/projects/7/tasks`) {
        return { ok: true, json: async () => [{ id: 11, project_id: 7, title: "Failed README task", status: retried ? "complete" : "triage", agent_type: "opencode", review_count: 0, max_review_attempts: 3 }] }
      }
      if (url === `${API_BASE}/tasks/11/run` && init?.method === "POST") {
        retried = true
        return dispatch.promise
      }
      return fallbackFetch(input, init)
    })
    vi.stubGlobal("fetch", fetchMock)
    renderAgentTasksPage()
    fireEvent.click(await screen.findByText("Research Project"))
    fireEvent.click(await screen.findByRole("button", { name: "Retry" }))
    await waitFor(() => expect(fetchMock).toHaveBeenCalledWith(`${API_BASE}/tasks/11/run`, expect.objectContaining({ method: "POST", body: "{}" })))
    expect(screen.getByRole("button", { name: "Running..." })).toBeDisabled()
    expect(fetchMock.mock.calls.filter(([url, init]) => String(url).endsWith("/tasks/11/run") && init?.method === "POST")).toHaveLength(1)
    dispatch.resolve({ ok: true, status: 200, json: async () => ({ status: "complete" }) } as Response)
    await screen.findByText("complete", { exact: true })
    expect(screen.queryByRole("button", { name: "Retry" })).not.toBeInTheDocument()
    expect(screen.queryByRole("button", { name: "Run" })).not.toBeInTheDocument()
  })

})
