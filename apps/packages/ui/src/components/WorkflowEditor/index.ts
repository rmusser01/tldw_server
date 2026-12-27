/**
 * Workflow Editor Module
 *
 * Node-based visual workflow editor using React Flow.
 */

// Main component
export { WorkflowEditor } from "./WorkflowEditor"

// Canvas and nodes
export { WorkflowCanvas } from "./WorkflowCanvas"
export { WorkflowNode, buildWorkflowNodeTypes } from "./nodes/WorkflowNode"

// Sidebar panels
export { NodePalette } from "./NodePalette"

// Step registry
export {
  BASE_STEP_REGISTRY,
  STEP_CATEGORIES,
  PORT_COLORS,
  getStepMetadata,
  getStepsByCategory,
  getAllSteps,
  getAddableSteps,
  getCategorizedSteps,
  buildStepRegistry,
  humanizeStepType
} from "@/services/workflow-editor/step-registry"
