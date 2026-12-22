import type { Connection } from "@xyflow/react"
import type { WorkflowNode, PortDataType } from "@/types/workflow-editor"
import type { StepRegistry, StepTypeMetadata } from "@/services/workflow-editor/step-registry"
import { getStepMetadata } from "@/services/workflow-editor/step-registry"

type ValidationResult = {
  valid: boolean
  reason?: string
}

const isPortTypeCompatible = (
  sourceType: PortDataType,
  targetType: PortDataType
): boolean => {
  // Control-flow links are intentionally strict.
  if (sourceType === "control" || targetType === "control") {
    return sourceType === "control" && targetType === "control"
  }
  if (sourceType === "any" || targetType === "any") return true
  return sourceType === targetType
}

const resolvePort = (
  metadata: StepTypeMetadata | undefined,
  portId: string | null | undefined,
  direction: "input" | "output"
) => {
  if (!metadata) return undefined
  const ports = direction === "input" ? metadata.inputs : metadata.outputs
  if (!Array.isArray(ports) || ports.length === 0) return undefined
  if (!portId) return ports[0]
  return ports.find((port) => port.id === portId) || ports[0]
}

export const REJECTED_REASON =
  "A rejection stops the run. Connect the next step from Approved."

export const validateWorkflowConnection = (
  connection: Connection,
  nodes: WorkflowNode[],
  stepRegistry: StepRegistry
): ValidationResult => {
  if (!connection.source || !connection.target) {
    return { valid: false, reason: "Connection is missing a source or target node." }
  }

  if (connection.source === connection.target) {
    return {
      valid: false,
      reason: "Cannot connect a node to itself. Connect to a different node."
    }
  }

  // The saved workflow is one linear chain: it cannot route a rejection anywhere.
  if (connection.sourceHandle === "rejected") {
    return { valid: false, reason: REJECTED_REASON }
  }

  const sourceNode = nodes.find((node) => node.id === connection.source)
  const targetNode = nodes.find((node) => node.id === connection.target)
  if (!sourceNode || !targetNode) {
    return {
      valid: false,
      reason: "Connection references a node that is no longer available."
    }
  }

  const sourceMeta = getStepMetadata(sourceNode.data.stepType, stepRegistry)
  const targetMeta = getStepMetadata(targetNode.data.stepType, stepRegistry)
  const sourcePort = resolvePort(sourceMeta, connection.sourceHandle, "output")
  const targetPort = resolvePort(targetMeta, connection.targetHandle, "input")

  if (!sourcePort) {
    return {
      valid: false,
      reason: `Node "${sourceNode.data.label}" has no output port to connect from.`
    }
  }

  if (!targetPort) {
    return {
      valid: false,
      reason: `Node "${targetNode.data.label}" has no input port to connect to.`
    }
  }

  const compatible = isPortTypeCompatible(sourcePort.dataType, targetPort.dataType)
  if (!compatible) {
    return {
      valid: false,
      reason: `Port type mismatch: "${sourcePort.label}" outputs ${sourcePort.dataType}, but "${targetPort.label}" expects ${targetPort.dataType}.`
    }
  }

  return { valid: true }
}

type DragEnd = {
  fromNode: { id: string } | null
  fromHandle: { id?: string | null; type: "source" | "target" } | null
  toNode: { id: string } | null
  toHandle: { id?: string | null; type: "source" | "target" } | null
}

/** Why a drag released on a handle was refused, or null when there is nothing to say. */
export const refusedDragReason = (
  state: DragEnd,
  nodes: WorkflowNode[],
  stepRegistry: StepRegistry
): string | null => {
  const { fromNode, fromHandle, toNode, toHandle } = state
  if (!fromNode || !fromHandle || !toNode || !toHandle) return null
  if (fromHandle.type === toHandle.type) return "Connect an output to an input."
  const fromIsSource = fromHandle.type === "source"
  const result = validateWorkflowConnection(
    {
      source: fromIsSource ? fromNode.id : toNode.id,
      sourceHandle: (fromIsSource ? fromHandle.id : toHandle.id) ?? null,
      target: fromIsSource ? toNode.id : fromNode.id,
      targetHandle: (fromIsSource ? toHandle.id : fromHandle.id) ?? null
    },
    nodes,
    stepRegistry
  )
  return result.valid ? null : (result.reason ?? null)
}
