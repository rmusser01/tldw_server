import type { TutorialStep } from "@/tutorials"
import type { Step } from "react-joyride"
import { isHiddenBySelfOrAncestor } from "@/utils/focus-return"

const isElementAvailable = (element: HTMLElement) =>
  element.isConnected &&
  !element.closest('[inert],[aria-disabled="true"],:disabled') &&
  isElementVisible(element)

export const resolveGuideTarget = (step: TutorialStep) =>
  resolveTargetElement(step.pointTarget ?? step.target, isElementAvailable)

export const resolveTargetElement = (
  target: Step["target"],
  accept: (element: HTMLElement) => boolean = isElementVisible
): HTMLElement | null => {
  if (!target || typeof document === "undefined") return null

  if (typeof target !== "string") {
    return target instanceof HTMLElement && accept(target) ? target : null
  }

  const selectors = target
    .split(",")
    .map((selector) => selector.trim())
    .filter((selector) => selector.length > 0)

  for (const selector of selectors) {
    for (const element of document.querySelectorAll(selector)) {
      if (element instanceof HTMLElement && accept(element)) {
        return element
      }
    }
  }

  return null
}

// Launchers and Joyride skip the same unavailable optional targets. Required
// targets stay in the run so the runner can retry while the page loads.
export const selectRunSteps = (steps: TutorialStep[]): TutorialStep[] =>
  steps.filter(
    (step) => !step.optional || resolveTargetElement(step.target) !== null
  )

const isElementVisible = (element: HTMLElement): boolean => {
  const style = window.getComputedStyle(element)
  if (isHiddenBySelfOrAncestor(element) || Number(style.opacity || "1") === 0) {
    return false
  }

  const rect = element.getBoundingClientRect()
  return rect.width > 0 && rect.height > 0
}
