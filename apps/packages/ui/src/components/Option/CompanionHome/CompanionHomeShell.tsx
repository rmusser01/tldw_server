import { EMPTY_CHAT_MODELS, useChatModelCatalog } from "@/hooks/useChatModelCatalog"
import React from "react"
import { useTranslation } from "react-i18next"
import { Alert } from "@/components/ui/primitives/Alert"
import { Link } from "react-router-dom"
import { browser } from "wxt/browser"

import { useIsConnected } from "@/hooks/useConnectionState"
import { useSafeDemoMode } from "@/context/demo-mode"
import { StorageQuotaBanner } from "@/components/Common/StorageQuotaBanner"
import { CompanionHomePage } from "./CompanionHomePage"
import {
  PriorityAdvisorySlot,
  type PriorityAdvisoryItem
} from "./PriorityAdvisorySlot"

type QuickAction = {
  href: string
  label: string
  description: string
  /** When true, opens options.html at the given hash route in a new tab. */
  external?: boolean
}

type CompanionHomeShellProps = {
  surface: "options" | "sidepanel"
  onPersonalizationEnabled?: () => void
  /** Optional route-level advisory (e.g. FirstSourceMilestonePrompt) rendered below H1. */
  advisorySlot?: React.ReactNode
}

export function CompanionHomeShell({
  surface,
  onPersonalizationEnabled,
  advisorySlot
}: CompanionHomeShellProps) {
  const { t } = useTranslation(["common", "settings"])
  const { demoEnabled, setDemoEnabled } = useSafeDemoMode()
  const demoExitPath = surface === "sidepanel" ? "/settings" : "/setup"

  const isConnected = useIsConnected()
  const discoverModels = isConnected && !demoEnabled
  const { data: models = EMPTY_CHAT_MODELS, isSuccess, isError, refetch } = useChatModelCatalog(discoverModels)
  const needsProvider = discoverModels && isSuccess && models.length === 0

  const actions: QuickAction[] =
    surface === "sidepanel"
      ? [
          {
            href: "/?view=chat",
            label: "Open Chat",
            description: "Jump back into the sidepanel chat workspace."
          },
          {
            href: "/settings",
            label: "Open Settings",
            description: "Adjust connection and sidepanel behavior."
          },
          {
            href: "/media",
            label: "Open Media Library",
            description: "Browse and manage your ingested media collection.",
            external: true
          },
          {
            href: "/quiz",
            label: "Open Quizzes",
            description: "Review and take quizzes generated from your content.",
            external: true
          }
        ]
      : [
          {
            href: "/chat",
            label: "Open Chat",
            description: "Continue active work in the main chat workspace."
          },
          {
            href: "/notes",
            label: "Open Notes",
            description: "Capture, organize, link, and study your personal notes."
          },
          {
            href: "/knowledge",
            label: "Open Knowledge",
            description: "Review sources, notes, and captured knowledge from the main workspace."
          },
          {
            href: "/media-multi",
            label: "Open Analysis",
            description: "Review and compare media from the main workspace."
          },
          {
            href: "/watchlists",
            label: "Open Watchlists",
            description: "Review automated briefings, alerts, and monitored feeds."
          }
        ]

  const openOptionsRoute = React.useCallback((hash: string) => {
    const url = browser.runtime.getURL(`/options.html#${hash}`)
    if (browser.tabs?.create) {
      browser.tabs.create({ url }).catch(() => {
        window.open(url, "_blank", "noopener,noreferrer")
      })
      return
    }
    window.open(url, "_blank", "noopener,noreferrer")
  }, [])

  const shellAdvisories: PriorityAdvisoryItem[] = []
  if (demoEnabled) {
    shellAdvisories.push({
      id: "demo-mode",
      priority: 1,
      node: (
        <div className="rounded-xl border border-warn/35 bg-warn/10 px-4 py-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="min-w-0">
              <p className="m-0 text-sm font-medium text-text">
                You are in demo mode
              </p>
              <p className="mb-0 mt-0.5 text-xs text-text-muted">
                Chat and search use sample data only. Connect a server for full functionality.
              </p>
            </div>
            <Link
              to={demoExitPath}
              onClick={() => setDemoEnabled(false)}
              className="shrink-0 rounded-md border border-border bg-surface px-3 py-1.5 text-xs font-medium text-text no-underline transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              Connect a server
            </Link>
          </div>
        </div>
      )
    })
  }
  if (discoverModels && isError) {
    shellAdvisories.push({
      id: "models-load-error",
      priority: 2,
      node: (
        <Alert
          variant="error"
          title={t("settings:models.loadErrorTitle", "Unable to load models from server")}
          action={{ label: t("common:retry", "Retry"), onClick: () => void refetch() }}
        />
      )
    })
  }
  if (needsProvider) {
    shellAdvisories.push({
      id: "needs-provider",
      priority: 3,
      node: (
        <div className="rounded-xl border border-primary/30 bg-primary/5 px-4 py-3">
          <div className="flex flex-wrap items-center justify-between gap-3">
            <div className="min-w-0">
              <p className="m-0 text-sm font-medium text-text">
                Chat model setup
              </p>
              <p className="mb-0 mt-0.5 text-xs text-text-muted">
                Review chat model readiness and server setup guidance.
              </p>
            </div>
            <Link
              to="/settings/model"
              className="shrink-0 rounded-md !bg-primaryStrong px-3 py-1.5 text-xs font-medium !text-primary-strong-foreground no-underline transition-opacity hover:opacity-95 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
            >
              Review model setup
            </Link>
          </div>
        </div>
      )
    })
  }

  return (
    <section
      className={
        surface === "sidepanel"
          ? "mx-auto flex w-full max-w-4xl flex-col gap-4 px-4 py-5"
          : "mx-auto flex w-full max-w-7xl flex-col gap-5 px-4 py-5 sm:px-6"
      }
      data-testid="companion-home-shell"
    >
      <PriorityAdvisorySlot
        advisories={shellAdvisories}
        testId="companion-home-shell-advisories"
      />

      {!demoEnabled && <StorageQuotaBanner />}

      <CompanionHomePage
        onPersonalizationEnabled={onPersonalizationEnabled}
        advisorySlot={advisorySlot}
        modelCount={isSuccess ? models.length : null}
        surface={surface}
      />

      {surface === "sidepanel" ? (
        <div className="rounded-xl border border-border bg-surface p-4">
          <div>
            <h2 className="m-0 text-base font-semibold text-text">Quick actions</h2>
            <p className="mb-0 mt-0.5 text-xs text-text-muted">
              Jump to the main features.
            </p>
          </div>
          <div className="grid gap-3 pt-3 sm:grid-cols-2" data-testid="companion-home-quick-actions">
            {actions.map((action) => {
              const testId = `companion-home-action-${action.href.replace(/\//g, "-").replace(/^-/, "")}`
              const cardClass =
                "rounded-lg border border-border bg-bg px-3.5 py-3 text-left no-underline transition-colors hover:border-primary/40 hover:bg-surface2/70 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"

              if (action.external) {
                return (
                  <button
                    key={action.href}
                    type="button"
                    onClick={() => openOptionsRoute(action.href)}
                    data-testid={testId}
                    className={cardClass}
                  >
                    <div className="text-sm font-semibold text-text">{action.label}</div>
                    <p className="mb-0 mt-1 text-xs leading-5 text-text-muted">{action.description}</p>
                  </button>
                )
              }

              return (
                <Link
                  key={action.href}
                  to={action.href}
                  data-testid={testId}
                  className={cardClass}
                >
                  <div className="text-sm font-semibold text-text">{action.label}</div>
                  <p className="mb-0 mt-1 text-xs leading-5 text-text-muted">{action.description}</p>
                </Link>
              )
            })}
          </div>
        </div>
      ) : null}
    </section>
  )
}
