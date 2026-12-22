import { useEffect, useRef, useState } from "react"
import { loadServicePromptSnapshot, type ServicePromptSnapshot } from "@/services/service-prompts"
import { compileWorkflowCanvas, nameStepsInMessage, reopenWorkflowDefinition, workflowCanvasKey, workflowInputSchema } from "@/services/workflow-editor-definition"
import { controlWorkflowRun, getWorkflowDefinition, getWorkflowInvestigation, getWorkflowRun, getWorkflowRunSteps, listWorkflowDefinitions, preflightWorkflowDefinition, retryWorkflowRun, reviewWorkflowStep, runSavedWorkflow, saveWorkflowDefinition, type WorkflowRequestOptions } from "@/services/tldw/workflows"
import { useWorkflowEditorStore, type WorkflowEditorState } from "@/store/workflow-editor"
import { stepLabel } from "@/services/workflow-editor/step-registry"
import type { SavedWorkflowDefinition, SavedWorkflowSummary, ServerWorkflowRun, WorkflowInputValidator, WorkflowRunStepSummary, StepExecutionState } from "@/types/workflow-editor"

const terminal = (status: ServerWorkflowRun["status"]) => ["succeeded", "failed", "cancelled"].includes(status)
const timestamp = (value: unknown): number | undefined => typeof value === "string" && Number.isFinite(Date.parse(value)) ? Date.parse(value) : undefined
export const UNREADABLE_APPROVAL_INSTRUCTIONS = "This step's saved instructions could not be loaded. Check the output below. Approve to let the run continue, or reject it."
export const DEFAULT_APPROVAL_INSTRUCTIONS = "Check the output below. Approve to let the run continue, or reject it."
const message = (error: unknown) => error instanceof Error ? error.message : "Workflow request failed."

/** A failed save, with the canvas steps its message names and the content it failed on. */
class SaveError extends Error {
  stepIds: string[]
  contentKey: string
  constructor(text: string, stepIds: string[], failedContentKey: string) {
    super(text)
    this.stepIds = stepIds
    this.contentKey = failedContentKey
  }
}

/** What a save is about: positions are left out, so moving a step keeps its error. */
const contentKey = (state: Pick<WorkflowEditorState, "workflowName" | "workflowDescription" | "nodes" | "edges">) => JSON.stringify([
  state.workflowName,
  state.workflowDescription,
  state.nodes.map(({ id, data }) => [id, data]),
  state.edges.map(({ source, sourceHandle, target, targetHandle }) => [source, sourceHandle, target, targetHandle])
])

const lastWorkflowKey = (scopeKey: string) => `tldw:workflow-editor:last-definition:${scopeKey}`

const readLastWorkflow = (scopeKey: string): number | null => {
  try {
    const id = Number(window.sessionStorage.getItem(lastWorkflowKey(scopeKey)))
    return Number.isSafeInteger(id) && id > 0 ? id : null
  } catch {
    return null
  }
}

const rememberWorkflow = (scopeKey: string, id: number | null) => {
  try {
    if (id === null) window.sessionStorage.removeItem(lastWorkflowKey(scopeKey))
    else window.sessionStorage.setItem(lastWorkflowKey(scopeKey), String(id))
  } catch {
    // The private server definition is still available through Open if tab storage is unavailable.
  }
}

/** Bind editor requests and async projections to the verified owner and view. */
export const useWorkflowEditorApi = (validateInputs?: WorkflowInputValidator) => {
  const owner = useRef<ServicePromptSnapshot | null>(null)
  const mounted = useRef(false)
  const busy = useRef(false)
  const pollTimer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined)
  const polling = useRef<Promise<void> | null>(null)
  const operationController = useRef<AbortController | null>(null)
  const runBinding = useRef<{ id: string; view: number; workflowId: number; version: number; owner: ServicePromptSnapshot } | null>(null)
  const refreshRef = useRef<(binding: NonNullable<typeof runBinding.current>) => Promise<void>>(async () => {})
  const savedVersion = useRef<{ runId: string; definition: SavedWorkflowDefinition | null; failed?: boolean } | null>(null)
  const lastEndedAt = useRef<string | null>(null)
  /** After a retry POST the server can still answer with the old failure; skip it until `until`. */
  const retryWatch = useRef<{ runId: string; endedAt: string | null; until: number } | null>(null)
  const failedSaveKey = useRef<string | null>(null)
  const [ready, setReady] = useState(false)
  const [pending, setPending] = useState(false)
  const [error, setError] = useState<string | null>(null)
  const [connectionError, setConnectionError] = useState<string | null>(null)
  const [output, setOutput] = useState<Record<string, unknown> | null>(null)
  const [definitions, setDefinitions] = useState<SavedWorkflowSummary[]>([])

  const currentOwner = (snapshot: ServicePromptSnapshot) => mounted.current && owner.current === snapshot && !snapshot.scopeSignal.aborted && !snapshot.scopeInvalidatedSignal.aborted && useWorkflowEditorStore.getState().ownerScopeKey === snapshot.scopeKey
  const currentRun = (binding: NonNullable<typeof runBinding.current>) => currentOwner(binding.owner) && runBinding.current === binding && useWorkflowEditorStore.getState().viewRevision === binding.view && useWorkflowEditorStore.getState().runId === binding.id
  const requestOptions = (snapshot: ServicePromptSnapshot, signal = snapshot.scopeSignal): WorkflowRequestOptions => ({ requestScope: snapshot.requestScope, signal })
  const stopPolling = () => { clearTimeout(pollTimer.current); pollTimer.current = undefined }
  /** The banner and the rings on the steps it names live and die together. */
  const showError = (text: string | null, stepIds: string[] = []) => {
    // Any new message ends the last save error's clear-on-edit; a save failure re-arms it.
    failedSaveKey.current = null
    setError(text)
    useWorkflowEditorStore.getState().setSaveErrorStepIds(stepIds)
  }

  useEffect(() => {
    mounted.current = true
    showError(null)
    const initial = useWorkflowEditorStore.getState()
    if (!initial.nodes.length && !initial.workflowId && !initial.isDirty) initial.newWorkflow()
    const initialView = useWorkflowEditorStore.getState().viewRevision
    const controller = new AbortController()
    let snapshot: ServicePromptSnapshot | null = null
    const revoke = () => {
      if (!mounted.current || owner.current !== snapshot) return
      owner.current = null
      operationController.current?.abort()
      runBinding.current = null
      stopPolling()
      useWorkflowEditorStore.getState().newWorkflow()
      useWorkflowEditorStore.setState({ ownerScopeKey: null })
      setReady(false)
      setOutput(null)
      setDefinitions([])
      setConnectionError("The authenticated workflow owner changed. Reopen the editor to reconnect.")
    }
    void loadServicePromptSnapshot([], { signal: controller.signal }).then((resolved) => {
      if (!mounted.current || controller.signal.aborted || resolved.scopeSignal.aborted || resolved.scopeInvalidatedSignal.aborted) { resolved.release(); return }
      snapshot = resolved
      setConnectionError(null)
      const state = useWorkflowEditorStore.getState()
      if (state.ownerScopeKey && state.ownerScopeKey !== resolved.scopeKey) state.newWorkflow()
      useWorkflowEditorStore.setState({ ownerScopeKey: resolved.scopeKey })
      owner.current = resolved
      resolved.scopeInvalidatedSignal.addEventListener("abort", revoke, { once: true })
      setReady(true)
      if (state.ownerScopeKey === resolved.scopeKey && state.runId && state.runWorkflowId && state.runWorkflowVersion) {
        const binding = { id: state.runId, workflowId: state.runWorkflowId, version: state.runWorkflowVersion, view: state.viewRevision, owner: resolved }
        runBinding.current = binding
        void refreshRef.current(binding)
      }
      const draft = useWorkflowEditorStore.getState()
      if (!draft.workflowId && state.viewRevision !== initialView) {
        // New or Import replaced the initial canvas before the owner resolved.
        rememberWorkflow(resolved.scopeKey, null)
      } else if (!draft.workflowId && !draft.isDirty) {
        const id = readLastWorkflow(resolved.scopeKey)
        if (id !== null) void open(id)
      }
    }).catch((failure) => { if (mounted.current && !controller.signal.aborted) setConnectionError(message(failure)) })
    const unsubscribe = useWorkflowEditorStore.subscribe((state, previous) => {
      if (state.viewRevision !== previous.viewRevision || (previous.runId && !state.runId)) {
        if (owner.current && !state.workflowId && state.viewRevision !== previous.viewRevision) {
          rememberWorkflow(owner.current.scopeKey, null)
        }
        operationController.current?.abort()
        runBinding.current = null
        stopPolling()
        setOutput(null)
        showError(null)
      }
      if (failedSaveKey.current && (state.nodes !== previous.nodes || state.edges !== previous.edges || state.workflowName !== previous.workflowName || state.workflowDescription !== previous.workflowDescription) && contentKey(state) !== failedSaveKey.current) {
        showError(null)
      }
    })
    return () => {
      mounted.current = false
      controller.abort()
      operationController.current?.abort()
      stopPolling()
      runBinding.current = null
      unsubscribe()
      snapshot?.scopeInvalidatedSignal.removeEventListener("abort", revoke)
      snapshot?.release()
      owner.current = null
    }
  }, [])

  const perform = async <T,>(action: (snapshot: ServicePromptSnapshot, view: number, options: WorkflowRequestOptions, isCurrent: () => boolean) => Promise<T>): Promise<T | undefined> => {
    if (busy.current) return undefined
    const snapshot = owner.current
    if (!snapshot || !currentOwner(snapshot)) { showError("Connect to the server before using workflows."); return undefined }
    const view = useWorkflowEditorStore.getState().viewRevision
    const controller = new AbortController()
    const abort = () => controller.abort()
    snapshot.scopeSignal.addEventListener("abort", abort, { once: true })
    operationController.current = controller
    const isCurrent = () => currentOwner(snapshot) && !controller.signal.aborted && useWorkflowEditorStore.getState().viewRevision === view
    busy.current = true
    setPending(true)
    showError(null)
    try { return await action(snapshot, view, requestOptions(snapshot, controller.signal), isCurrent) }
    catch (failure) {
      if (isCurrent()) {
        showError(message(failure), failure instanceof SaveError ? failure.stepIds : [])
        if (failure instanceof SaveError) failedSaveKey.current = failure.contentKey
      }
      return undefined
    }
    finally {
      snapshot.scopeSignal.removeEventListener("abort", abort)
      if (operationController.current === controller) operationController.current = null
      busy.current = false
      if (mounted.current) setPending(false)
    }
  }

  const refresh = async (binding = runBinding.current): Promise<void> => {
    if (!binding || !currentRun(binding)) return
    while (polling.current) { await polling.current; if (!currentRun(binding)) return }
    stopPolling()
    const task = (async () => {
      try {
        const options = requestOptions(binding.owner)
        const [run, steps] = await Promise.all([getWorkflowRun(binding.id, options), getWorkflowRunSteps(binding.id, options)])
        if (!currentRun(binding)) return
        if (run.workflow_id !== binding.workflowId || run.definition_version !== binding.version) throw new Error("Workflow status belongs to a different saved version.")
        const watch = retryWatch.current
        const sameFailure = watch?.runId === binding.id && run.status === "failed" && (run.ended_at ?? null) === watch.endedAt
        if (sameFailure && Date.now() < watch.until) {
          pollTimer.current = setTimeout(() => void refresh(binding), 1500)
          return
        }
        retryWatch.current = null
        if (sameFailure) showError("The retry didn't start, so the run is still failed. Check the failure before trying again.")
        let definition: SavedWorkflowDefinition | null = null
        let definitionFailed = false
        if (run.status === "waiting_human" || run.status === "waiting_approval") {
          ;({ definition, failed: definitionFailed } = await runDefinition(binding))
          if (!currentRun(binding)) return
        }
        project(run, steps, definition, definitionFailed)
        if (run.status === "failed") await inspect(binding)
        if (!terminal(run.status) && currentRun(binding)) pollTimer.current = setTimeout(() => void refresh(binding), 1500)
      } catch (failure) {
        if (!currentRun(binding)) return
        showError(message(failure))
        // A failed refresh cannot change the last verified run state.
        pollTimer.current = setTimeout(() => void refresh(binding), 5000)
      }
    })()
    polling.current = task
    try { await task } finally { if (polling.current === task) polling.current = null }
  }
  refreshRef.current = refresh

  /** The saved version this run executes, read once per run; a failed read is cached with `failed` so polling never retries it. */
  const runDefinition = async (binding: NonNullable<typeof runBinding.current>): Promise<{ definition: SavedWorkflowDefinition | null; failed: boolean }> => {
    if (savedVersion.current?.runId === binding.id) return { definition: savedVersion.current.definition, failed: savedVersion.current.failed === true }
    let definition: SavedWorkflowDefinition | null = null
    let failed = false
    try { definition = await getWorkflowDefinition(binding.workflowId, requestOptions(binding.owner)) } catch (failure) {
      failed = true
      console.debug("Workflow editor: could not read the run's saved version", failure)
    }
    if (currentRun(binding)) savedVersion.current = { runId: binding.id, definition, failed }
    return { definition, failed }
  }

  const project = (run: ServerWorkflowRun, steps: WorkflowRunStepSummary[] = [], definition: SavedWorkflowDefinition | null = null, definitionFailed = false) => {
    const previous = useWorkflowEditorStore.getState()
    const nodeStates: Record<string, StepExecutionState> = {}
    for (const step of steps) {
      const startedAt = timestamp(step.started_at)
      const completedAt = timestamp(step.ended_at)
      nodeStates[step.step_id] = { nodeId: step.step_id, status: step.status === "succeeded" ? "success" : step.status as StepExecutionState["status"], startedAt, completedAt, durationMs: startedAt !== undefined && completedAt !== undefined ? completedAt - startedAt : undefined, error: typeof step.error === "string" ? step.error : undefined, output: step.outputs, outputTruncated: step.outputs_truncated === true }
    }
    const waitingIndex = (run.status === "waiting_human" || run.status === "waiting_approval") ? steps.map((step) => step.status).lastIndexOf(run.status) : -1
    const waiting = waitingIndex >= 0 ? steps[waitingIndex] : undefined
    // The editor opens only linear definitions, so the saved step before the waiting one feeds it; its latest attempt is reviewed.
    // Nothing feeds the saved first step, so the run inputs are reviewed. Without the saved version, the waiting step in it,
    // or a run entry for the feeding step, the entry before the waiting one is reviewed.
    const savedSteps = definition?.definition.steps ?? []
    const savedIndex = waiting ? savedSteps.findIndex((step) => step.id === waiting.step_id) : -1
    const feedingId = savedIndex > 0 ? savedSteps[savedIndex - 1].id : undefined
    const fed = steps.filter((step) => step.step_id === feedingId).reduce<WorkflowRunStepSummary | undefined>((latest, step) => latest && (timestamp(latest.started_at) ?? -Infinity) > (timestamp(step.started_at) ?? -Infinity) ? latest : step, undefined)
    const reviewed = savedIndex === 0 ? undefined : fed ?? (waitingIndex > 0 ? steps[waitingIndex - 1] : undefined)
    const approval = (() => {
      if (!waiting) return null
      const instructions = definition?.definition.steps.find((step) => step.id === waiting.step_id)?.config?.instructions
      const label = (id: string, name?: string | null) => previous.nodes.find((node) => node.id === id)?.data.label || name || id
      return {
        id: waiting.step_id, nodeId: waiting.step_id, nodeName: waiting.name || waiting.step_id,
        promptMessage: definitionFailed ? UNREADABLE_APPROVAL_INSTRUCTIONS : typeof instructions === "string" && instructions.trim() ? instructions.trim() : DEFAULT_APPROVAL_INSTRUCTIONS,
        dataToReview: reviewed ? reviewed.outputs : run.inputs,
        dataTruncated: reviewed ? reviewed.outputs_truncated === true : false,
        reviewLabel: reviewed ? `Output of "${label(reviewed.step_id, reviewed.name)}"` : "Run inputs",
        allowEdit: false, editableFields: [], createdAt: timestamp(waiting.started_at) || 0
      }
    })()
    const outputs = run.outputs || null
    lastEndedAt.current = run.ended_at ?? null
    useWorkflowEditorStore.setState({
      runId: run.run_id, status: run.status === "succeeded" ? "completed" : run.status,
      runWorkflowId: run.workflow_id ?? null, runWorkflowVersion: run.definition_version ?? null,
      nodeStates: steps.length ? nodeStates : previous.nodeStates,
      error: run.error || null,
      startedAt: timestamp(run.created_at) ?? timestamp(run.started_at) ?? steps.map((step) => timestamp(step.started_at)).filter((value): value is number => value !== undefined).sort((a, b) => a - b)[0] ?? previous.startedAt,
      completedAt: terminal(run.status) ? timestamp(run.ended_at) ?? steps.map((step) => timestamp(step.ended_at)).filter((value): value is number => value !== undefined).sort((a, b) => b - a)[0] : undefined,
      pendingApproval: approval
    })
    setOutput(outputs)
  }

  const inspect = async (binding = runBinding.current) => {
    if (!binding || !currentRun(binding)) return
    useWorkflowEditorStore.setState({ runInvestigationLoading: true, runInvestigationError: null })
    try {
      const result = await getWorkflowInvestigation(binding.id, requestOptions(binding.owner))
      if (result?.run_id !== binding.id) throw new Error("Workflow investigation belongs to a different run.")
      if (!Array.isArray(result.attempts) || !Array.isArray(result.recommended_actions) || !result.recommended_actions.every((action) => typeof action === "string") || !result.evidence || typeof result.evidence !== "object" || Array.isArray(result.evidence)) throw new Error("Workflow investigation is malformed.")
      if (currentRun(binding)) useWorkflowEditorStore.setState({ runInvestigation: result, runInvestigationLoading: false })
    } catch (failure) { if (currentRun(binding)) useWorkflowEditorStore.setState({ runInvestigationLoading: false, runInvestigationError: message(failure) }) }
  }

  const save = () => perform(async (snapshot, _view, options, isCurrent) => {
    const state = useWorkflowEditorStore.getState()
    let issueStepIds: string[] = []
    try {
      const canvas = state.saveWorkflow()
      const key = workflowCanvasKey(canvas)
      const definition = compileWorkflowCanvas(canvas, (state.workflowVersion || 0) + 1)
      const schema = workflowInputSchema(canvas)
      if (schema) {
        if (!validateInputs) throw new Error("Workflow schema validation is unavailable in this client.")
        // Compilation validates the schema even when required run inputs are absent.
        await validateInputs({}, schema)
      }
      if (!isCurrent()) return undefined
      const preflight = await preflightWorkflowDefinition({ definition, validation_mode: "block" }, options)
      if (!isCurrent()) return undefined
      if (preflight.valid !== true || !Array.isArray(preflight.errors) || preflight.errors.length) {
        issueStepIds = (preflight.errors ?? []).flatMap((issue) => issue.step_id ? [issue.step_id] : [])
        throw new Error(preflight.errors?.map((issue) => issue.message).join("; ") || "Workflow preflight failed.")
      }
      const saved = await saveWorkflowDefinition(definition, state.workflowId ? Number(state.workflowId) : null, options)
      if (!isCurrent()) return undefined
      const clean = workflowCanvasKey(useWorkflowEditorStore.getState().saveWorkflow()) === key
      useWorkflowEditorStore.setState({ workflowId: String(saved.id), workflowVersion: saved.version, savedCanvasKey: key, isDirty: !clean })
      rememberWorkflow(snapshot.scopeKey, saved.id)
      return { ...saved, clean }
    } catch (failure) {
      // Server messages quote step ids (preflight's step_id is often null): name the steps instead.
      // The content is read now, not at the start: edits made while the save ran are already seen.
      const current = useWorkflowEditorStore.getState()
      const named = nameStepsInMessage(message(failure), current.nodes, (node) => stepLabel(node, current.stepRegistry))
      const onCanvas = new Set(current.nodes.map((node) => node.id))
      throw new SaveError(named.message, [...new Set([...named.stepIds, ...issueStepIds])].filter((id) => onCanvas.has(id)), contentKey(current))
    }
  })

  const list = () => perform(async (_snapshot, _view, options, isCurrent) => {
    const results = await listWorkflowDefinitions(options)
    if (isCurrent()) setDefinitions(results)
    return results
  })

  const open = (id: number) => perform(async (snapshot, _view, options, isCurrent) => {
    const before = workflowCanvasKey(useWorkflowEditorStore.getState().saveWorkflow())
    const saved = await getWorkflowDefinition(id, options)
    const canvas = reopenWorkflowDefinition(saved)
    if (!isCurrent()) return
    if (workflowCanvasKey(useWorkflowEditorStore.getState().saveWorkflow()) !== before) throw new Error("Workflow changed while opening the saved workflow. Retry Open after reviewing your draft.")
    useWorkflowEditorStore.getState().loadWorkflow(canvas)
    useWorkflowEditorStore.setState({ savedCanvasKey: workflowCanvasKey(canvas) })
    rememberWorkflow(snapshot.scopeKey, saved.id)
    return saved
  })

  const run = (inputJson: string) => perform(async (snapshot, view, options, isCurrent) => {
    const inputs: unknown = JSON.parse(inputJson)
    if (!inputs || typeof inputs !== "object" || Array.isArray(inputs)) throw new Error("Workflow inputs must be a JSON object.")
    const state = useWorkflowEditorStore.getState()
    const canvas = state.saveWorkflow()
    const key = workflowCanvasKey(canvas)
    compileWorkflowCanvas(canvas, state.workflowVersion || 1)
    const schema = workflowInputSchema(canvas)
    if (schema) {
      if (!validateInputs) throw new Error("Workflow schema validation is unavailable in this client.")
      const errors = await validateInputs(inputs, schema)
      if (errors.length) throw new Error(`Workflow inputs: ${errors.join("; ")}`)
    }
    if (!isCurrent()) return
    if (!state.workflowId || !state.workflowVersion || state.isDirty || state.savedCanvasKey !== key) throw new Error("Save the current workflow before running it.")
    if (state.runId) throw new Error("Reset the previous run before starting another.")
    if (workflowCanvasKey(useWorkflowEditorStore.getState().saveWorkflow()) !== key) throw new Error("Workflow changed while inputs were being validated.")
    const dispatchKey = JSON.stringify([state.workflowId, state.workflowVersion, inputs])
    const existing = useWorkflowEditorStore.getState().pendingRunSubmission
    if (existing && existing.key !== dispatchKey) throw new Error("A previous run submission has an unknown outcome. Retry its original inputs or reset before starting a different run.")
    const submission = existing ?? { key: dispatchKey, idempotencyKey: crypto.randomUUID(), inputs: inputs as Record<string, unknown> }
    useWorkflowEditorStore.setState({ pendingRunSubmission: submission })
    const result = await runSavedWorkflow(Number(state.workflowId), submission.inputs, submission.idempotencyKey, options)
    if (!isCurrent()) return
    if (result.definition_version !== state.workflowVersion) throw new Error("The server ran a different workflow version.")
    const binding = { id: result.run_id, workflowId: Number(state.workflowId), version: state.workflowVersion, owner: snapshot, view }
    runBinding.current = binding
    useWorkflowEditorStore.setState({ pendingRunSubmission: null })
    project(result)
    void refresh(binding)
    return result
  })

  const control = (action: "pause" | "resume" | "cancel") => perform(async (_snapshot, _view, options, isCurrent) => {
    const binding = runBinding.current
    if (!binding || !currentRun(binding)) throw new Error("No current server run is connected.")
    stopPolling()
    try { await controlWorkflowRun(binding.id, action, options) }
    finally { if (isCurrent() && currentRun(binding)) await refresh(binding) }
  })

  const retry = () => perform(async (_snapshot, _view, options, isCurrent) => {
    const binding = runBinding.current
    if (!binding || !currentRun(binding)) throw new Error("No current server run is connected.")
    stopPolling()
    retryWatch.current = { runId: binding.id, endedAt: lastEndedAt.current, until: Date.now() + 15_000 }
    let result: Awaited<ReturnType<typeof retryWorkflowRun>>
    try { result = await retryWorkflowRun(binding.id, options) }
    catch (failure) { retryWatch.current = null; throw failure }
    if (!isCurrent() || !currentRun(binding)) return
    if (result === "applied" || result === "already_applied") {
      // The window starts when the server accepted the retry, not when the POST was sent.
      if (retryWatch.current) retryWatch.current.until = Date.now() + 15_000
      useWorkflowEditorStore.setState({ status: "queued", runInvestigation: null, runInvestigationError: null, error: null, completedAt: undefined })
      await refresh(binding)
      return
    }
    retryWatch.current = null
    // The run is not failed any more: show what it is now, then the normal poll takes over.
    if (result === "invalid_state") await refresh(binding)
    throw new Error(`Retry refused: ${result === "not_found" ? "the run no longer exists" : "the run is no longer in a failed state"}.`)
  })

  const review = (action: "approve" | "reject") => perform(async (_snapshot, _view, options, isCurrent) => {
    const binding = runBinding.current
    const step = useWorkflowEditorStore.getState().pendingApproval?.nodeId
    if (!binding || !step || !currentRun(binding)) throw new Error("No current server review is connected.")
    await reviewWorkflowStep(binding.id, step, action, options)
    if (isCurrent() && currentRun(binding)) await refresh(binding)
  })

  return { ready, pending, error, connectionError, output, definitions, save, list, open, run, control, retry, review, inspect }
}

export type WorkflowEditorApi = ReturnType<typeof useWorkflowEditorApi>
