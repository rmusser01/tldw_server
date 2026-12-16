import type { KeyboardEvent } from "react"
import { isComposerComposing } from "@/hooks/useComposerCombobox"

/**
 * Items of a `role="menu"`, in DOM order. Items marked aria-disabled stay
 * in the order, so assistive technology reads them and why they are off.
 */
const MENU_ITEM_SELECTOR = [
  "[role='menuitem']",
  "[role='menuitemcheckbox']",
  "[role='menuitemradio']"
]
  .map((role) => `${role}:not(:disabled)`)
  .join(", ")

/**
 * Arrow Up/Down (wrapping), Home and End for a menu of focusable menu items,
 * as the WAI-ARIA menu button pattern asks. Moves focus and returns true when
 * `key` is one of those keys; returns false for any other key.
 */
export const moveMenuFocus = (menu: HTMLElement, key: string, selector = MENU_ITEM_SELECTOR): boolean => {
  const items = Array.from(
    menu.querySelectorAll<HTMLElement>(selector)
  )
  if (items.length === 0) return false
  const current = items.indexOf(document.activeElement as HTMLElement)
  const last = items.length - 1
  let next: number
  switch (key) {
    case "ArrowDown":
      next = current < 0 || current === last ? 0 : current + 1
      break
    case "ArrowUp":
      next = current <= 0 ? last : current - 1
      break
    case "Home":
      next = 0
      break
    case "End":
      next = last
      break
    default:
      return false
  }
  items[next].focus()
  return true
}

/** Dismiss on Escape or Tab. The callback returns focus to the trigger. */
export const dismissMenuOnKeyDown = (
  event: KeyboardEvent,
  dismiss: () => void
): void => {
  if (event.defaultPrevented || (event.key !== "Escape" && event.key !== "Tab")) return

  event.stopPropagation()
  // Tab continues from the trigger in document order after focus returns.
  if (event.key === "Escape") event.preventDefault()
  dismiss()
}

// Catalog scope radios can precede the search box.
export const PICKER_SEARCH_INPUT = 'input:not([type="radio"]):not([type="checkbox"])'

function pickerResult(
  popup: HTMLElement,
  selector = '[role="menuitem"]',
  edge: "first" | "last" = "first"
) {
  const results = popup.querySelectorAll<HTMLElement>(selector)
  for (let i = 0; i < results.length; i++) {
    const result = results[edge === "first" ? i : results.length - 1 - i]
    const item = result.closest<HTMLElement>('[role="menuitem"]') ?? result
    if (!item.matches(':disabled, [aria-disabled="true"]')) return item
  }
  return null
}

/** Capture before a closed Sort select handles ArrowDown by opening its own list. */
export function handlePickerKeyDownCapture(
  event: KeyboardEvent<HTMLElement>,
  trigger: HTMLButtonElement | null,
  close: () => void,
  resultSelector?: string
): void {
  // Keep IME candidate navigation and cancellation out of dropdown handlers.
  // The browser still needs the default action to edit the composition.
  if (isComposerComposing(event)) {
    event.stopPropagation()
    return
  }
  if (event.key === "Tab") {
    handlePickerTab(event, trigger, close)
    return
  }
  handlePickerNavigation(event, resultSelector)
}

function handlePickerNavigation(
  event: KeyboardEvent<HTMLElement>,
  resultSelector?: string
): void {
  if (
    (event.key !== "ArrowDown" && event.key !== "ArrowUp") ||
    event.defaultPrevented ||
    event.shiftKey || event.altKey || event.ctrlKey || event.metaKey
  ) return
  const popup = event.currentTarget
  const target = event.target
  if (!(target instanceof HTMLElement) || !popup.contains(target)) return
  // Some menus put setup actions before the first matching result.
  const first = pickerResult(popup, resultSelector)
  if (!first) return
  let destination: HTMLElement | null
  if (event.key === "ArrowDown") {
    if (!target.matches(PICKER_SEARCH_INPUT) || target.getAttribute("aria-expanded") === "true") return
    destination = first
  } else {
    if (target !== first) return
    destination = popup.querySelector<HTMLInputElement>(PICKER_SEARCH_INPUT)
  }
  if (!destination) return
  event.preventDefault()
  event.stopPropagation()
  destination.focus()
}

/** Wait for the dropdown portal without taking focus back from another control. */
export function focusPickerOnOpen(
  popupRef: { readonly current: HTMLElement | null },
  edge: "first" | "last" | null,
  resultSelector?: string
) {
  const openingFocus = document.activeElement
  let current = true
  let attempts = 0
  let frame: number
  const focusWhenReady = () => {
    if (!current) return
    const active = document.activeElement
    if (active !== openingFocus && active !== document.body) return
    const popup = popupRef.current
    if (!popup?.isConnected) {
      // Externally opened pickers can take several frames to mount their portal.
      if (++attempts <= 10) frame = window.requestAnimationFrame(focusWhenReady)
      return
    }
    const item = edge && pickerResult(popup, resultSelector, edge)
    const target = item ?? popup.querySelector<HTMLInputElement>(PICKER_SEARCH_INPUT)
    target?.focus()
  }
  frame = window.requestAnimationFrame(focusWhenReady)
  return () => {
    current = false
    window.cancelAnimationFrame(frame)
  }
}

/** Enter selects on keydown. Avoid a native click on the refocused trigger. */
export function preventPickerReopen(event: KeyboardEvent<HTMLElement>): void {
  if (event.key === "Enter" && event.target instanceof HTMLElement &&
      event.target.matches('[role="menuitem"]')) event.preventDefault()
}

/** Native result buttons use the same movement keys as menu rows, skipping secondary actions. */
export function handlePickerResultKeyDown(event: KeyboardEvent<HTMLElement>): void {
  if (
    event.defaultPrevented || event.nativeEvent.isComposing ||
    event.shiftKey || event.altKey || event.ctrlKey || event.metaKey ||
    !(event.target instanceof HTMLButtonElement) || !event.target.hasAttribute("data-picker-result")
  ) return
  if (moveMenuFocus(event.currentTarget, event.key, "button[data-picker-result]:enabled")) {
    event.preventDefault()
    event.stopPropagation()
  }
}

/** Continue native Tab from the trigger when leaving a picker portaled at the end of the page. */
function handlePickerTab(
  event: KeyboardEvent<HTMLElement>,
  trigger: HTMLButtonElement | null,
  close: () => void
): void {
  if (event.defaultPrevented || !trigger) return
  // A segmented scope contributes one Tab stop, the checked radio.
  const controls = event.currentTarget.querySelectorAll<HTMLElement>(
    ':is(input, button, a[href], [tabindex="0"]):not(:disabled):not([tabindex="-1"])' +
      ':not([role="radiogroup"]):not(input[type="radio"]:not(:checked))'
  )
  const boundary = event.shiftKey ? controls[0] : controls[controls.length - 1]
  if (event.target !== boundary) return
  event.stopPropagation()
  // Backward navigation lands on the trigger. Forward Tab continues past it.
  if (event.shiftKey) event.preventDefault()
  trigger.focus({ preventScroll: true })
  close()
}
