import { act, cleanup, renderHook, waitFor } from "@testing-library/react"
import { afterEach, beforeEach, expect, it, vi } from "vitest"
import { useWorkflowEditorApi } from "../useWorkflowEditorApi"
import { useWorkflowEditorStore } from "@/store/workflow-editor"
import { compileWorkflowCanvas, workflowCanvasKey } from "@/services/workflow-editor-definition"

const io = vi.hoisted(() => ({ request: vi.fn(), loadOwner: vi.fn() }))
vi.mock("@/services/background-proxy", () => ({ bgRequest: (...args: unknown[]) => io.request(...args) }))
vi.mock("@/services/service-prompts", () => ({ loadServicePromptSnapshot: (...args: unknown[]) => io.loadOwner(...args) }))
const initial = useWorkflowEditorStore.getState()
beforeEach(() => {
  io.request.mockReset()
  io.loadOwner.mockReset()
  const controller = new AbortController()
  io.loadOwner.mockResolvedValue({ scopeKey: "owner-1", requestScope: { config: { serverUrl: "http://workflow.test", authMode: "single-user", authSource: "cookie-session" }, userId: "1" }, scopeSignal: controller.signal, scopeInvalidatedSignal: controller.signal, release: vi.fn() })
  useWorkflowEditorStore.setState(initial, true)
  useWorkflowEditorStore.getState().newWorkflow()
  const store = useWorkflowEditorStore.getState()
  const start = store.nodes[0].id
  const end = store.nodes[1].id
  const step = store.addNode({ type: "text_clean", position: { x: 300, y: 200 }, data: { config: { text: "original draft" } } })
  store.addEdge({ source: start, target: step, sourceHandle: "output", targetHandle: "input" })
  store.addEdge({ source: step, target: end, sourceHandle: "output", targetHandle: "input" })
})
afterEach(() => { cleanup(); useWorkflowEditorStore.setState(initial, true) })

it("preserves an edit made while a saved workflow Open request is held", async () => {
  const definition = compileWorkflowCanvas(useWorkflowEditorStore.getState().saveWorkflow())
  let release: (value: unknown) => void = () => {}
  io.request.mockImplementation(() => new Promise((resolve) => { release = resolve }))
  const { result } = renderHook(() => useWorkflowEditorApi())
  await waitFor(() => expect(result.current.ready).toBe(true))
  let opening: Promise<unknown> | undefined
  act(() => { opening = result.current.open(9) })
  await waitFor(() => expect(io.request).toHaveBeenCalled())
  const stepId = useWorkflowEditorStore.getState().nodes.find((node) => node.data.stepType === "text_clean")!.id
  act(() => useWorkflowEditorStore.getState().updateNode(stepId, { config: { text: "new edit while waiting" } }))
  await act(async () => { release({ id: 9, name: definition.name, version: 1, is_active: true, definition }); await opening })
  expect(useWorkflowEditorStore.getState().nodes.find((node) => node.id === stepId)!.data.config.text).toBe("new edit while waiting")
  expect(useWorkflowEditorStore.getState().workflowId).toBeNull()
  expect(result.current.error).toMatch(/changed while opening/)
})

it("keeps an active server run bound to its original immutable version after Save and remount", async () => {
  const run = { run_id: "original-run", workflow_id: 7, definition_version: 1, user_id: "1", status: "running", inputs: {} }
  io.request.mockImplementation(async ({ path, body }: { path: string; body?: { name: string; version: number } }) => {
    if (path === "/api/v1/workflows/preflight") return { valid: true, errors: [] }
    if (path === "/api/v1/workflows/7/versions") return { id: 8, name: body!.name, version: body!.version, is_active: true }
    if (path.endsWith("/steps")) return { run_id: run.run_id, steps: [] }
    return run
  })
  const current = useWorkflowEditorStore.getState()
  useWorkflowEditorStore.setState({ workflowId: "7", workflowVersion: 1, savedCanvasKey: workflowCanvasKey(current.saveWorkflow()), isDirty: false })
  const first = renderHook(() => useWorkflowEditorApi())
  await waitFor(() => expect(first.result.current.ready).toBe(true))
  await act(async () => { await first.result.current.run("{}") })
  await waitFor(() => expect(useWorkflowEditorStore.getState().status).toBe("running"))
  const stepId = useWorkflowEditorStore.getState().nodes.find((node) => node.data.stepType === "text_clean")!.id
  act(() => useWorkflowEditorStore.getState().updateNode(stepId, { config: { text: "next saved version" } }))
  await act(async () => { await first.result.current.save() })
  expect(useWorkflowEditorStore.getState().workflowVersion).toBe(2)
  first.unmount()
  io.request.mockClear()
  const reopened = renderHook(() => useWorkflowEditorApi())
  await waitFor(() => expect(reopened.result.current.ready).toBe(true))
  await waitFor(() => expect(io.request).toHaveBeenCalledWith(expect.objectContaining({ path: "/api/v1/workflows/runs/original-run" })))
  await act(async () => { await Promise.resolve() })
  expect(reopened.result.current.error).toBeNull()
  expect(useWorkflowEditorStore.getState().runId).toBe("original-run")
  expect(useWorkflowEditorStore.getState().status).toBe("running")
})

it.each(["obsolete waiting step", "foreign investigation"])("refuses %s when projecting a failed run", async (kind) => {
  const run = { run_id: "failed-run", workflow_id: 7, definition_version: 1, user_id: "1", status: "failed", inputs: {}, error: "Actual step failed" }
  io.request.mockImplementation(async ({ path }: { path: string }) => {
    if (path.endsWith("/steps")) return { run_id: run.run_id, steps: [{ step_id: "review", status: "waiting_human" }] }
    if (path.endsWith("/investigation")) return { run_id: kind === "foreign investigation" ? "different-run" : run.run_id, status: "failed", schema_version: 1, derived_from_event_seq: 1, attempts: [], evidence: {}, recommended_actions: [] }
    return run
  })
  const current = useWorkflowEditorStore.getState()
  useWorkflowEditorStore.setState({ workflowId: "7", workflowVersion: 1, savedCanvasKey: workflowCanvasKey(current.saveWorkflow()), isDirty: false })
  const { result } = renderHook(() => useWorkflowEditorApi())
  await waitFor(() => expect(result.current.ready).toBe(true))
  await act(async () => { await result.current.run("{}") })
  await waitFor(() => expect(io.request).toHaveBeenCalledWith(expect.objectContaining({ path: "/api/v1/workflows/runs/failed-run/investigation" })))
  await act(async () => { await Promise.resolve() })
  if (kind === "obsolete waiting step") expect(useWorkflowEditorStore.getState().pendingApproval).toBeNull()
  else {
    expect(useWorkflowEditorStore.getState().runInvestigation).toBeNull()
    expect(useWorkflowEditorStore.getState().runInvestigationError).toMatch(/different run/)
  }
})

it("reuses the original idempotency key after a lost acknowledgement and admits only one server run", async () => {
  let submissions = 0
  const run = { run_id: "recovered-run", workflow_id: 7, definition_version: 1, user_id: "1", status: "succeeded", inputs: {} }
  io.request.mockImplementation(async ({ path }: { path: string }) => {
    if (path.endsWith("/steps")) return { run_id: run.run_id, steps: [] }
    if (path.includes("/run?")) { if (++submissions === 1) throw new Error("Acknowledgement lost"); return run }
    return run
  })
  const current = useWorkflowEditorStore.getState()
  useWorkflowEditorStore.setState({ workflowId: "7", workflowVersion: 1, savedCanvasKey: workflowCanvasKey(current.saveWorkflow()), isDirty: false })
  const { result } = renderHook(() => useWorkflowEditorApi())
  await waitFor(() => expect(result.current.ready).toBe(true))
  await act(async () => { await result.current.run("{}") })
  expect(useWorkflowEditorStore.getState().runId).toBeNull()
  await act(async () => { await result.current.run("{}"); await result.current.run("{}") })
  const requests = io.request.mock.calls.map(([request]) => request).filter((request) => request.path.includes("/run?"))
  expect(requests).toHaveLength(2)
  expect(requests[1].body.idempotency_key).toBe(requests[0].body.idempotency_key)
  expect(useWorkflowEditorStore.getState().runId).toBe("recovered-run")
})

it("submits the current server review and refreshes its actual outcome", async () => {
  const run = { run_id: "review-run", workflow_id: 7, definition_version: 1, user_id: "1", status: "waiting_human", inputs: {}, outputs: { reason: "Review these extracted claims", claims: ["a claim"] } }
  io.request.mockImplementation(async ({ path }: { path: string }) => {
    if (path.endsWith("/approve")) { run.status = "running"; return { ok: true } }
    if (path.endsWith("/steps")) return { run_id: run.run_id, steps: [{ step_id: "review", status: run.status }] }
    return { ...run }
  })
  const current = useWorkflowEditorStore.getState()
  useWorkflowEditorStore.setState({ workflowId: "7", workflowVersion: 1, savedCanvasKey: workflowCanvasKey(current.saveWorkflow()), isDirty: false })
  const { result } = renderHook(() => useWorkflowEditorApi())
  await waitFor(() => expect(result.current.ready).toBe(true))
  await act(async () => { await result.current.run("{}") })
  await waitFor(() => expect(useWorkflowEditorStore.getState().pendingApproval?.reviewLabel).toBe("Run inputs"))
  expect(useWorkflowEditorStore.getState().pendingApproval?.dataToReview).toEqual(run.inputs)
  await act(async () => { await result.current.review("approve") })
  expect(io.request).toHaveBeenCalledWith(expect.objectContaining({ path: "/api/v1/workflows/runs/review-run/steps/review/approve", method: "POST", body: {}, headers: { "X-TLDW-Expected-User-ID": "1" } }))
  expect(useWorkflowEditorStore.getState().status).toBe("running")
  expect(useWorkflowEditorStore.getState().pendingApproval).toBeNull()
})

it("ignores a held run admission after the current canvas is replaced", async () => {
  let release: (value: unknown) => void = () => {}
  io.request.mockImplementation(() => new Promise((resolve) => { release = resolve }))
  const current = useWorkflowEditorStore.getState()
  useWorkflowEditorStore.setState({ workflowId: "7", workflowVersion: 1, savedCanvasKey: workflowCanvasKey(current.saveWorkflow()), isDirty: false })
  const { result } = renderHook(() => useWorkflowEditorApi())
  await waitFor(() => expect(result.current.ready).toBe(true))
  let admission: Promise<unknown> | undefined
  act(() => { admission = result.current.run("{}") })
  await waitFor(() => expect(io.request).toHaveBeenCalled())
  act(() => useWorkflowEditorStore.getState().newWorkflow())
  await act(async () => { release({ run_id: "late-run", workflow_id: 7, definition_version: 1, status: "queued", inputs: {} }); await admission })
  expect(useWorkflowEditorStore.getState().runId).toBeNull()
  expect(useWorkflowEditorStore.getState().status).toBe("idle")
  expect(io.request).toHaveBeenCalledTimes(1)
})

it("retains an unknown server submission across remount and refuses different inputs until explicit reset", async () => {
  let submissions = 0
  io.request.mockImplementation(async ({ path }: { path: string }) => {
    if (path.endsWith("/steps")) return { run_id: "recovered-after-remount", steps: [] }
    if (path.includes("/run?")) { if (++submissions === 1) throw new Error("Acknowledgement lost"); return { run_id: "recovered-after-remount", workflow_id: 7, definition_version: 1, status: "succeeded", inputs: { text: "original accepted input" } } }
    return { run_id: "recovered-after-remount", workflow_id: 7, definition_version: 1, status: "succeeded", inputs: {} }
  })
  const current = useWorkflowEditorStore.getState()
  useWorkflowEditorStore.setState({ workflowId: "7", workflowVersion: 1, savedCanvasKey: workflowCanvasKey(current.saveWorkflow()), isDirty: false })
  const first = renderHook(() => useWorkflowEditorApi())
  await waitFor(() => expect(first.result.current.ready).toBe(true))
  await act(async () => { await first.result.current.run('{"text":"original accepted input"}') })
  const original = io.request.mock.calls.find(([request]) => request.path.includes("/run?"))![0]
  first.unmount()
  const reopened = renderHook(() => useWorkflowEditorApi())
  await waitFor(() => expect(reopened.result.current.ready).toBe(true))
  await act(async () => { await reopened.result.current.run('{"text":"a different input"}') })
  expect(submissions).toBe(1)
  expect(reopened.result.current.error).toMatch(/unknown outcome/)
  await act(async () => { await reopened.result.current.run('{"text":"original accepted input"}') })
  const requests = io.request.mock.calls.map(([request]) => request).filter((request) => request.path.includes("/run?"))
  expect(requests).toHaveLength(2)
  expect(requests[1].body.idempotency_key).toBe(original.body.idempotency_key)
  expect(useWorkflowEditorStore.getState().runId).toBe("recovered-after-remount")
})

const logCanvas = (id = "n1", label = "Log") => useWorkflowEditorStore.setState({
  nodes: [
    { id: "s", type: "start", position: { x: 0, y: 0 }, data: { label: "Start", stepType: "start", config: {} } },
    { id, type: "log", position: { x: 200, y: 0 }, data: { label, stepType: "log", config: {} } },
    { id: "e", type: "end", position: { x: 400, y: 0 }, data: { label: "End", stepType: "end", config: {} } }
  ],
  edges: [{ id: "e1", source: "s", target: id }, { id: "e2", source: id, target: "e" }],
  isDirty: true
})
const refusal = (id: string) => ({ valid: false, errors: [{ code: "definition_invalid", message: `Invalid config for step '${id}': missing required field 'message'`, step_id: null }], warnings: [] })
const refuseStep = (id: string) => io.request.mockImplementation(async ({ path }: { path: string }) => {
  if (path === "/api/v1/workflows/preflight") return refusal(id)
  if (path === "/api/v1/workflows") return []
  throw new Error(`Unexpected request: ${path}`)
})
const saveErrorStepIds = () => useWorkflowEditorStore.getState().saveErrorStepIds

it("names the refused step in a failed save and clears it only when the content changes", async () => {
  logCanvas()
  refuseStep("n1")
  const { result } = renderHook(() => useWorkflowEditorApi())
  await waitFor(() => expect(result.current.ready).toBe(true))
  await act(async () => { await result.current.save() })
  expect(result.current.error).toContain('"Log"')
  expect(result.current.error).not.toContain("'n1'")
  expect(saveErrorStepIds()).toEqual(["n1"])
  act(() => useWorkflowEditorStore.setState({ nodes: useWorkflowEditorStore.getState().nodes.map((node) => node.id === "n1" ? { ...node, selected: true } : node) }))
  act(() => useWorkflowEditorStore.getState().updateNodePosition("n1", { x: 260, y: 40 }))
  expect(result.current.error).toContain('"Log"')
  expect(saveErrorStepIds()).toEqual(["n1"])
  act(() => useWorkflowEditorStore.getState().updateNode("n1", { config: { message: "x" } }))
  expect(result.current.error).toBeNull()
  expect(saveErrorStepIds()).toEqual([])
})

it("clears a failed save's error once the workflow name is fixed", async () => {
  logCanvas()
  useWorkflowEditorStore.setState({ workflowName: " " })
  const { result } = renderHook(() => useWorkflowEditorApi())
  await waitFor(() => expect(result.current.ready).toBe(true))
  await act(async () => { await result.current.save() })
  expect(result.current.error).toMatch(/workflow name/)
  act(() => useWorkflowEditorStore.getState().setWorkflowMeta("Named workflow", ""))
  expect(result.current.error).toBeNull()
})

it.each(["successful save", "list", "remount"])("clears a failed save's error and step rings after a %s", async (kind) => {
  logCanvas()
  refuseStep("n1")
  const first = renderHook(() => useWorkflowEditorApi())
  await waitFor(() => expect(first.result.current.ready).toBe(true))
  await act(async () => { await first.result.current.save() })
  expect(saveErrorStepIds()).toEqual(["n1"])
  let current = first.result
  if (kind === "successful save") {
    io.request.mockImplementation(async ({ path, body }: { path: string; body?: { name: string } }) => path.endsWith("/preflight") ? { valid: true, errors: [], warnings: [] } : { id: 17, name: body!.name, version: 1, is_active: true })
    await act(async () => { await first.result.current.save() })
  } else if (kind === "list") {
    await act(async () => { await first.result.current.list() })
  } else {
    first.unmount()
    current = renderHook(() => useWorkflowEditorApi()).result
    await waitFor(() => expect(current.current.ready).toBe(true))
  }
  expect(current.current.error).toBeNull()
  expect(saveErrorStepIds()).toEqual([])
})

it("matches step ids and inserts step names literally", async () => {
  const id = "n1.*+?(x)[0]"
  logCanvas(id, "Log $& $1 more")
  refuseStep(id)
  const { result } = renderHook(() => useWorkflowEditorApi())
  await waitFor(() => expect(result.current.ready).toBe(true))
  await act(async () => { await result.current.save() })
  expect(result.current.error).toBe(`Invalid config for step "Log $& $1 more": missing required field 'message'`)
  expect(saveErrorStepIds()).toEqual([id])
})

it("names a refused step with a blank label by its type, never its id", async () => {
  logCanvas("n1", "")
  refuseStep("n1")
  const { result } = renderHook(() => useWorkflowEditorApi())
  await waitFor(() => expect(result.current.ready).toBe(true))
  await act(async () => { await result.current.save() })
  expect(result.current.error).toBe(`Invalid config for step "Log": missing required field 'message'`)
  expect(saveErrorStepIds()).toEqual(["n1"])
})

it("keeps a failed save's error when a step moves after an edit made during the save", async () => {
  logCanvas()
  let refuse: () => void = () => {}
  io.request.mockImplementation(({ path }: { path: string }) => path === "/api/v1/workflows/preflight" ? new Promise((resolve) => { refuse = () => resolve(refusal("n1")) }) : Promise.reject(new Error(`Unexpected request: ${path}`)))
  const { result } = renderHook(() => useWorkflowEditorApi())
  await waitFor(() => expect(result.current.ready).toBe(true))
  let saving: Promise<unknown> | undefined
  act(() => { saving = result.current.save() })
  await waitFor(() => expect(io.request).toHaveBeenCalled())
  act(() => useWorkflowEditorStore.getState().updateNode("n1", { config: { level: "debug" } }))
  await act(async () => { refuse(); await saving })
  expect(result.current.error).toContain('"Log"')
  act(() => useWorkflowEditorStore.getState().updateNodePosition("n1", { x: 260, y: 40 }))
  expect(result.current.error).toContain('"Log"')
  expect(saveErrorStepIds()).toEqual(["n1"])
})

it("does not clear a later run status error when the canvas changes", async () => {
  logCanvas()
  let failPoll: (failure: Error) => void = () => {}
  const poll = new Promise((_resolve, reject) => { failPoll = reject })
  io.request.mockImplementation(async ({ path }: { path: string }) => {
    if (path === "/api/v1/workflows/preflight") return refusal("n1")
    if (path.startsWith("/api/v1/workflows/runs/held-run")) return poll
    throw new Error(`Unexpected request: ${path}`)
  })
  useWorkflowEditorStore.setState({ ownerScopeKey: "owner-1", workflowId: "7", workflowVersion: 1, runId: "held-run", runWorkflowId: 7, runWorkflowVersion: 1, status: "running" })
  const { result } = renderHook(() => useWorkflowEditorApi())
  await waitFor(() => expect(io.request).toHaveBeenCalledWith(expect.objectContaining({ path: "/api/v1/workflows/runs/held-run" })))
  await act(async () => { await result.current.save() })
  expect(result.current.error).toContain('"Log"')
  await act(async () => { failPoll(new Error("Workflow status is unavailable.")); await Promise.resolve() })
  await waitFor(() => expect(result.current.error).toBe("Workflow status is unavailable."))
  act(() => useWorkflowEditorStore.getState().updateNode("n1", { config: { message: "x" } }))
  expect(result.current.error).toBe("Workflow status is unavailable.")
})

// A saved "" is the user's value; a missing key shows the schema default (as saved Translate
// steps lack target_lang). Neither may be rewritten, or the reopened workflow stops being saved.
it.each([[{ message: "" }], [{}]])("keeps a reopened workflow with config %j saved when the step schemas load", async (config) => {
  const saved = { name: "Saved log", description: "", nodes: [
    { id: "s", type: "start", position: { x: 0, y: 0 }, data: { label: "Start", stepType: "start", config: {} } },
    { id: "n1", type: "log", position: { x: 200, y: 0 }, data: { label: "Log", stepType: "log", config } },
    { id: "e", type: "end", position: { x: 400, y: 0 }, data: { label: "End", stepType: "end", config: {} } }
  ], edges: [{ id: "e1", source: "s", target: "n1" }, { id: "e2", source: "n1", target: "e" }] }
  const definition = compileWorkflowCanvas(saved)
  const run = { run_id: "reopened-run", workflow_id: 9, definition_version: 1, user_id: "1", status: "succeeded", inputs: {} }
  io.request.mockImplementation(async ({ path }: { path: string }) => {
    if (path === "/api/v1/workflows/9") return { id: 9, name: saved.name, version: 1, is_active: true, definition }
    // A required key whose schema has a default.
    if (path === "/api/v1/workflows/step-types") return [{ name: "log", schema: { type: "object", properties: { message: { type: "string", default: "step reached" } }, required: ["message"] } }]
    if (path.endsWith("/steps")) return { run_id: run.run_id, steps: [] }
    if (path.includes("/run?") || path === `/api/v1/workflows/runs/${run.run_id}`) return run
    throw new Error(`Unexpected request: ${path}`)
  })
  const { result } = renderHook(() => useWorkflowEditorApi())
  await waitFor(() => expect(result.current.ready).toBe(true))
  await act(async () => { await result.current.open(9) })
  await act(async () => { await useWorkflowEditorStore.getState().loadStepTypes(true) })
  const state = useWorkflowEditorStore.getState()
  expect(state.stepTypesStatus).toBe("ready")
  expect(state.nodes.find((node) => node.id === "n1")!.data.config).toEqual(config)
  expect(workflowCanvasKey(state.saveWorkflow())).toBe(state.savedCanvasKey)
  await act(async () => { await result.current.run("{}") })
  expect(result.current.error).toBeNull()
  expect(useWorkflowEditorStore.getState().runId).toBe("reopened-run")
})

it("remounting keeps an unsaved draft", async () => {
  const ids = () => useWorkflowEditorStore.getState().nodes.map((node) => node.id)
  const before = ids()
  act(() => useWorkflowEditorStore.setState({ isDirty: true }))
  renderHook(() => useWorkflowEditorApi()).unmount()
  const second = renderHook(() => useWorkflowEditorApi())
  await waitFor(() => expect(second.result.current.ready).toBe(true))
  expect(ids()).toEqual(before)
  expect(useWorkflowEditorStore.getState().isDirty).toBe(true)
})
