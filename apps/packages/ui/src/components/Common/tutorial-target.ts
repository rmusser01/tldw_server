import type { Step } from "react-joyride"
import { isHiddenBySelfOrAncestor } from "@/utils/focus-return"

export const isElementAvailable = (element: HTMLElement) =>
  element.isConnected &&
  !element.closest('[inert],[aria-disabled="true"],:disabled') &&
  isElementVisible(element)

export const resolveTargetElement = (target: Step["target"]): HTMLElement | null => {
  if (!target || typeof document === "undefined") return null

  if (typeof target !== "string") {
    return target instanceof HTMLElement && isElementVisible(target) ? target : null
  }

  const selectors = target
    .split(",")
    .map((selector) => selector.trim())
    .filter((selector) => selector.length > 0)

  for (const selector of selectors) {
    for (const element of document.querySelectorAll(selector)) {
      if (element instanceof HTMLElement && isElementVisible(element)) {
        return element
      }
    }
  }

  return null
}

const isElementVisible = (element: HTMLElement): boolean => {
  const style = window.getComputedStyle(element)
  if (isHiddenBySelfOrAncestor(element) || Number(style.opacity || "1") === 0) {
    return false
  }

  const rect = element.getBoundingClientRect()
  return rect.width > 0 && rect.height > 0
}
