/**
 * TutorialRunner Component
 * Wraps React Joyride to run tutorials from the registry
 */

import React from "react"
import { smoothScrollBehavior } from "@/utils/reduced-motion"
import Joyride, {
  CallBackProps,
  STATUS,
  EVENTS,
  ACTIONS,
  type Step
} from "react-joyride"
import { useLocation } from "react-router-dom"
import { focusComposer } from "@/hooks/useComposerFocus"
import { watchChatAccountChanges } from "@/services/chat-account-boundary"
import { useTranslation } from "react-i18next"
import { useActiveTutorial, useTutorialStore } from "@/store/tutorials"
import {
  getTutorialById,
  type TutorialDefinition,
  type TutorialStep
} from "@/tutorials"
import { VIEWPORT_CONSTRAINED_PATHS } from "@/routes/route-paths"
import { isHiddenBySelfOrAncestor } from "@/utils/focus-return"
import { TutorialGuide, type GuideOrigin } from "./TutorialGuide"

const TARGET_RETRY_DELAY_MS = 350
const MAX_TARGET_RETRY_ATTEMPTS = 4

const resolveTargetElement = (target: Step["target"]): HTMLElement | null => {
  if (!target || typeof document === "undefined") return null

  if (typeof target !== "string") {
    return target instanceof HTMLElement && isElementVisible(target)
      ? target
      : null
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

/**
 * The steps a run will show: optional steps whose target is missing when the
 * run starts are dropped, so Joyride's "Step x of N" stays truthful (NO-02).
 */
const selectRunSteps = (steps: TutorialStep[]): TutorialStep[] =>
  steps.filter(
    (step) => !step.optional || resolveTargetElement(step.target) !== null
  )

// ─────────────────────────────────────────────────────────────────────────────
// Styles
// ─────────────────────────────────────────────────────────────────────────────

/**
 * Joyride styles matching the app's design system
 */
const tutorialStyles = {
  options: {
    primaryColor: "rgb(var(--color-primary, 99 102 241))",
    textColor: "rgb(var(--color-text, 31 41 55))",
    backgroundColor: "rgb(var(--color-surface, 255 255 255))",
    arrowColor: "rgb(var(--color-surface, 255 255 255))",
    overlayColor: "rgba(0, 0, 0, 0.5)",
    zIndex: 10000
  },
  tooltip: {
    borderRadius: 12,
    padding: 16
  },
  tooltipContainer: {
    textAlign: "left" as const
  },
  tooltipTitle: {
    fontSize: 16,
    fontWeight: 600,
    marginBottom: 8
  },
  tooltipContent: {
    fontSize: 14,
    lineHeight: 1.5
  },
  buttonNext: {
    borderRadius: 8,
    padding: "8px 16px",
    fontSize: 14,
    fontWeight: 500
  },
  buttonBack: {
    marginRight: 8,
    fontSize: 14
  },
  buttonSkip: {
    color: "rgb(var(--color-text-muted, 107 114 128))",
    fontSize: 14
  },
  buttonClose: {
    padding: 8
  },
  spotlight: {
    borderRadius: 8
  }
}

// ─────────────────────────────────────────────────────────────────────────────
// Component
// ─────────────────────────────────────────────────────────────────────────────

export const TutorialRunner: React.FC = () => {
  const { t } = useTranslation(["tutorials", "common"])
  const {
    activeTutorialId,
    activeRun,
    guideEnabled,
    activeStepIndex,
    endTutorial,
    setStepIndex,
    markComplete
  } = useActiveTutorial()
  const retryTimersRef = React.useRef<Map<string, number>>(new Map())
  const mounted = React.useRef(true)
  const location = useLocation()
  const route = JSON.stringify([
    location.key,
    location.pathname,
    location.search,
    location.hash
  ])
  const routeRef = React.useRef(route)
  const pendingFocus = React.useRef<{ cancel: () => void } | null>(null)
  const admittedRun = React.useMemo(
    () =>
      !activeRun?.focusReturn ||
      (activeRun.focusReturn.route === route &&
        activeRun.focusReturn.isCurrent()),
    [activeRun, route]
  )
  React.useLayoutEffect(() => {
    if (activeRun || route !== routeRef.current) pendingFocus.current?.cancel()
    routeRef.current = route
  }, [activeRun, route])
  React.useEffect(() => {
    if (activeRun && !admittedRun) endTutorial(activeRun)
  }, [activeRun, admittedRun, endTutorial])

  const returnTourFocus = React.useCallback(() => {
    const intent = activeRun?.focusReturn
    const active = document.activeElement
    const lastFocused = intent?.lastFocusedControl?.()
    // Joyride removes Skip/Finish controls before its TOUR_END callback.
    const initiator =
      active instanceof HTMLElement &&
      active.closest("#react-joyride-portal, .react-joyride__tooltip")
        ? active
        : active === document.body && lastFocused && !lastFocused.isConnected
          ? lastFocused
          : null
    if (!intent?.isCurrent() || intent.route !== routeRef.current || !initiator)
      return
    pendingFocus.current?.cancel()
    let frame: number | null = null
    const cancel = () => {
      if (frame !== null) cancelAnimationFrame(frame)
      document.removeEventListener("focusin", onIntent)
      document.removeEventListener("pointerdown", onIntent)
      document.removeEventListener("input", onIntent)
      unsubscribe()
      stopAccount()
      if (pendingFocus.current === attempt) pendingFocus.current = null
    }
    const onIntent = (event: Event) => {
      if (event.type === "input" || event.target !== initiator) cancel()
    }
    const unsubscribe = useTutorialStore.subscribe((state) => {
      if (state.activeRun && state.activeRun !== activeRun) cancel()
    })
    const stopAccount = watchChatAccountChanges((invalidated) => {
      if (invalidated) cancel()
    })
    const attempt = { cancel }
    pendingFocus.current = attempt
    document.addEventListener("focusin", onIntent)
    document.addEventListener("pointerdown", onIntent)
    document.addEventListener("input", onIntent)
    frame = requestAnimationFrame(() => {
      const current =
        pendingFocus.current === attempt &&
        mounted.current &&
        !useTutorialStore.getState().activeRun &&
        intent.isCurrent() &&
        intent.route === routeRef.current &&
        !initiator.isConnected &&
        document.activeElement === document.body &&
        document.visibilityState === "visible" &&
        !document.querySelector("form[data-chat-message-editor]") &&
        !Array.from(
          document.querySelectorAll<HTMLElement>(
            '[role="dialog"], [aria-modal="true"]'
          )
        ).some((dialog) => !isHiddenBySelfOrAncestor(dialog))
      cancel()
      if (!current) return
      const target = intent.target
      if (
        target?.isConnected &&
        !isHiddenBySelfOrAncestor(target) &&
        !target.closest("[inert]") &&
        !target.hasAttribute("disabled") &&
        target.getAttribute("aria-disabled") !== "true"
      )
        target.focus()
      else focusComposer()
    })
  }, [activeRun])

  // Bumped when a missing target mounts, so the controlled Joyride re-renders
  // the same step and finds it. Never part of the Joyride key: a remount
  // stops Joyride from reporting a missing target again (NO-N1).
  const [, setTargetRefresh] = React.useState(0)
  const shownRunIdRef = React.useRef<number | null>(null)
  const [shownStep, setShownStep] = React.useState<string | null>(null)
  const guideOrigin: GuideOrigin = React.useRef(null)
  React.useLayoutEffect(() => {
    guideOrigin.current = null
  }, [activeRun])
  const scrollOriginRef = React.useRef<{
    runId: number
    x: number
    y: number
  } | null>(null)
  if (
    activeRun &&
    scrollOriginRef.current?.runId !== activeRun.id &&
    typeof window !== "undefined"
  ) {
    scrollOriginRef.current = {
      runId: activeRun.id,
      x: window.scrollX,
      y: window.scrollY
    }
  }
  const restoreScrollOrigin = React.useCallback(() => {
    const origin = scrollOriginRef.current
    if (!origin || origin.runId !== activeRun?.id) return
    if (window.scrollX !== origin.x || window.scrollY !== origin.y) {
      window.scrollTo(origin.x, origin.y)
    }
  }, [activeRun])

  const clearRetryState = React.useCallback(() => {
    retryTimersRef.current.forEach((timerId) => {
      window.clearTimeout(timerId)
    })
    retryTimersRef.current.clear()
  }, [])

  React.useEffect(() => {
    clearRetryState()
  }, [activeRun, clearRetryState])

  // A retry belongs to one step; drop it once the tour is on another step.
  React.useEffect(() => {
    retryTimersRef.current.forEach((timerId, key) => {
      if (key.endsWith(`:${activeStepIndex}`)) return
      window.clearTimeout(timerId)
      retryTimersRef.current.delete(key)
    })
  }, [activeStepIndex])

  React.useEffect(() => {
    mounted.current = true
    return () => {
      mounted.current = false
      pendingFocus.current?.cancel()
      clearRetryState()
    }
  }, [clearRetryState])

  // Get the tutorial definition
  const tutorial: TutorialDefinition | undefined = activeTutorialId
    ? getTutorialById(activeTutorialId)
    : undefined

  // Chosen once per run so step indices stay stable while it is active.
  const runSteps = React.useMemo(
    () => (activeRun ? selectRunSteps(tutorial?.steps ?? []) : []),
    [tutorial, activeRun]
  )

  // On a viewport-framed route the window never scrolls, so Joyride's
  // "scroll parent fix" (overflow: initial on a pane that is not scrolling
  // yet) would only break that pane's own scrolling.
  const isViewportConstrainedRoute = (
    VIEWPORT_CONSTRAINED_PATHS as readonly string[]
  ).includes(location.pathname)

  /**
   * Convert tutorial steps to Joyride format with i18n
   */
  const joyrideSteps: Step[] = runSteps.map((step, index) => {
    const target = resolveTargetElement(step.target)
    const title = t(step.titleKey, step.titleFallback)
    const key = `${activeRun?.id}:${index}`
    const guide = guideEnabled && step.guide
    return {
      target: target ?? step.target,
      title:
        guideEnabled && target && index === activeStepIndex && shownStep === key ? (
          <span>
            <TutorialGuide key={key} target={target} origin={guideOrigin} />
            {title}
          </span>
        ) : title,
      content: guide
        ? t(guide.key, guide.fallback)
        : t(step.contentKey, step.contentFallback),
      placement: step.placement || "auto",
      disableBeacon: step.disableBeacon ?? false,
      spotlightClicks: step.spotlightClicks ?? false,
      isFixed: step.isFixed ?? false
    }
  })

  /**
   * Joyride locale strings
   */
  const joyrideLocale = React.useMemo(
    () => ({
      back: t("tutorials:controls.back", "Back"),
      close: t("tutorials:controls.close", "Close"),
      last: t("tutorials:controls.finish", "Finish"),
      next: t("tutorials:controls.next", "Next"),
      skip: t("tutorials:controls.skip", "Skip tour"),
      open: t("tutorials:controls.open", "Open the dialog")
    }),
    [t]
  )

  /**
   * Handle Joyride callbacks
   */
  const handleCallback = React.useCallback(
    (data: CallBackProps) => {
      const isRunCurrent = () =>
        mounted.current &&
        !!activeRun &&
        useTutorialStore.getState().activeRun === activeRun
      if (!isRunCurrent()) return
      const { status, index, type, action } = data

      if (action === ACTIONS.CLOSE) {
        clearRetryState()
        restoreScrollOrigin()
        returnTourFocus()
        endTutorial(activeRun!)
        return
      }

      if (type === EVENTS.TOOLTIP) {
        shownRunIdRef.current = activeRun!.id
        if (guideEnabled) setShownStep(`${activeRun!.id}:${index}`)
      }

      // Tutorial finished or skipped
      if (status === STATUS.FINISHED || status === STATUS.SKIPPED) {
        clearRetryState()
        restoreScrollOrigin()
        returnTourFocus()
        if (status === STATUS.FINISHED && activeTutorialId) {
          markComplete(activeTutorialId, activeRun!)
        }
        if (isRunCurrent()) endTutorial(activeRun!)
        return
      }

      // Step progression
      if (type === EVENTS.STEP_AFTER) {
        const retryKey = `${activeRun!.id}:${index}`
        const retryTimer = retryTimersRef.current.get(retryKey)
        if (typeof retryTimer === "number") {
          window.clearTimeout(retryTimer)
          retryTimersRef.current.delete(retryKey)
        }

        if (action === ACTIONS.NEXT) {
          setStepIndex(index + 1, activeRun!)
        } else if (action === ACTIONS.PREV) {
          setStepIndex(index - 1, activeRun!)
        }
      }

      // Target not found: poll briefly for a delayed mount or collapsed UI.
      // Joyride reports a missing target once per step, so the runner keeps
      // the step itself and never remounts Joyride to ask again (NO-N1).
      if (type === EVENTS.TARGET_NOT_FOUND) {
        const run = activeRun!
        const retryKey = `${run.id}:${index}`
        if (retryTimersRef.current.has(retryKey)) return
        const currentStep = runSteps[index]

        const advancePastMissingStep = () => {
          console.warn(
            `[TutorialRunner] Target not found for step ${index}:`,
            currentStep?.target
          )
          if (index < runSteps.length - 1) {
            setStepIndex(index + 1, run)
            return
          }
          // The last target never mounted. A user who has seen the tour has
          // finished it; a tour that never showed a step has not.
          if (shownRunIdRef.current === run.id && activeTutorialId) {
            markComplete(activeTutorialId, run)
          }
          restoreScrollOrigin()
          if (isRunCurrent()) endTutorial(run)
        }

        const poll = (attempt: number) => {
          const timerId = window.setTimeout(() => {
            retryTimersRef.current.delete(retryKey)
            if (!isRunCurrent()) return

            const refreshedTarget = currentStep
              ? resolveTargetElement(currentStep.target)
              : null
            if (refreshedTarget) {
              refreshedTarget.scrollIntoView({
                block: "center",
                inline: "nearest",
                behavior: smoothScrollBehavior()
              })
              setTargetRefresh((value) => value + 1)
              return
            }
            if (attempt + 1 < MAX_TARGET_RETRY_ATTEMPTS) {
              poll(attempt + 1)
              return
            }
            advancePastMissingStep()
          }, TARGET_RETRY_DELAY_MS)
          retryTimersRef.current.set(retryKey, timerId)
        }

        poll(0)
      }
    },
    [
      activeTutorialId,
      guideEnabled,
      activeRun,
      returnTourFocus,
      restoreScrollOrigin,
      clearRetryState,
      endTutorial,
      markComplete,
      setStepIndex,
      runSteps
    ]
  )

  // Don't render if no active tutorial
  if (!admittedRun || !tutorial || joyrideSteps.length === 0) {
    return null
  }

  return (
    <Joyride
      key={activeRun?.id}
      steps={joyrideSteps}
      run={true}
      stepIndex={activeStepIndex}
      continuous
      showProgress
      showSkipButton
      scrollToFirstStep
      disableScrolling={false}
      disableScrollParentFix={isViewportConstrainedRoute}
      callback={handleCallback}
      styles={tutorialStyles}
      locale={joyrideLocale}
      floaterProps={{
        disableAnimation: false,
        // Keep the tooltip on screen even when its target sits near an edge.
        options: { preventOverflow: { boundariesElement: "viewport" } }
      }}
    />
  )
}

export default TutorialRunner
