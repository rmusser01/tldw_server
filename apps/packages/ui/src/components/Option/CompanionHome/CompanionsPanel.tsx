import React from "react"
import { Link, useNavigate } from "react-router-dom"
import {
  AppWindow,
  ArrowRight,
  MessageSquare,
  Pin,
  PinOff,
  Send,
  Star,
  UserCog
} from "lucide-react"

import {
  buildMediaChatHandoffRoute,
  createMediaChatHandoff
} from "@/services/tldw/media-chat-handoff"
import type {
  HomeCompanionEntry,
  OrderedCompanionRoster
} from "@/store/companion-roster"

type CompanionsPanelProps = {
  roster: OrderedCompanionRoster
  loading?: boolean
  busyPersonaId?: string | null
  ownerScope?: string | null
  activeBuddyName?: string | null
  error?: string | null
  statusMessage?: string | null
  onSetGlobalDefault: (personaId: string) => void
  onTogglePinned: (personaId: string) => void
  onToggleFloatingBuddy: (entry: HomeCompanionEntry) => void
  onOpenBuddyManager: () => void
  onFilterByPersonaNudges?: (personaId: string) => void
}

export function CompanionsPanel({
  roster,
  loading = false,
  busyPersonaId = null,
  ownerScope,
  activeBuddyName,
  error,
  statusMessage,
  onSetGlobalDefault,
  onTogglePinned,
  onToggleFloatingBuddy,
  onOpenBuddyManager,
  onFilterByPersonaNudges
}: CompanionsPanelProps) {
  const navigate = useNavigate()
  const [selectedQuickAskId, setSelectedQuickAskId] = React.useState<string>(
    () => roster.globalDefault?.id ?? roster.allEntries[0]?.id ?? ""
  )
  const [quickAskText, setQuickAskText] = React.useState("")
  const [submitting, setSubmitting] = React.useState(false)
  const [quickAskError, setQuickAskError] = React.useState<string | null>(null)

  React.useEffect(() => {
    if (
      selectedQuickAskId &&
      roster.allEntries.some((entry) => entry.id === selectedQuickAskId)
    ) {
      return
    }
    setSelectedQuickAskId(
      roster.globalDefault?.id ?? roster.allEntries[0]?.id ?? ""
    )
  }, [roster.allEntries, roster.globalDefault?.id, selectedQuickAskId])

  const selectedPersona =
    roster.allEntries.find((entry) => entry.id === selectedQuickAskId) ??
    roster.globalDefault ??
    null

  const handleQuickAskSubmit = async (event: React.FormEvent) => {
    event.preventDefault()
    const trimmed = quickAskText.trim()
    if (!trimmed || submitting) return

    setSubmitting(true)
    setQuickAskError(null)
    try {
      const effectiveOwnerScope = ownerScope?.trim() || "home:default"
      const token = await createMediaChatHandoff({
        ownerScope: effectiveOwnerScope,
        content: trimmed,
        mode: "normal",
        ...(selectedPersona
          ? {
              personaId: selectedPersona.id,
              personaName: selectedPersona.name
            }
          : {})
      })
      setQuickAskText("")
      navigate(buildMediaChatHandoffRoute(token))
    } catch {
      // Fallback to direct chat route if sessionStorage is restricted
      const params = new URLSearchParams()
      params.set("prompt", trimmed)
      if (selectedPersona) params.set("persona", selectedPersona.id)
      setQuickAskText("")
      navigate(`/chat?${params.toString()}`)
    } finally {
      setSubmitting(false)
    }
  }

  return (
    <section
      className="flex min-w-0 flex-col gap-3 rounded-xl border border-border bg-surface p-4"
      data-testid="home-companions-panel"
      aria-labelledby="home-companions-heading"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <h2
            id="home-companions-heading"
            className="m-0 text-base font-semibold text-text"
          >
            Companions
          </h2>
          {roster.totalCount > 0 ? (
            <span className="rounded-full border border-border bg-bg px-2 py-0.5 text-xs font-medium tabular-nums text-text-muted">
              {roster.totalCount}
            </span>
          ) : null}
        </div>
        <div className="flex items-center gap-2 text-xs">
          <button
            type="button"
            onClick={onOpenBuddyManager}
            data-testid="companions-manage-buddy"
            className="rounded-md border border-border bg-bg px-2 py-1 font-medium text-text-muted transition-colors hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
          >
            {activeBuddyName ? `Buddy: ${activeBuddyName}` : "Buddy Manager"}
          </button>
        </div>
      </div>

      {statusMessage ? (
        <div
          role="status"
          aria-live="polite"
          data-testid="companions-status-message"
          className="rounded-lg border border-border bg-bg px-3 py-1.5 text-xs text-text-muted"
        >
          {statusMessage}
        </div>
      ) : null}

      {error || quickAskError ? (
        <div
          role="alert"
          data-testid="companions-error"
          className="rounded-lg border border-danger/45 bg-danger/10 px-3 py-1.5 text-xs text-text"
        >
          {error || quickAskError}
        </div>
      ) : null}

      {/* Persona roster (0, 1, or up to 4 visible Personas) */}
      {loading && roster.totalCount === 0 ? (
        <div className="space-y-2 motion-safe:animate-pulse" aria-hidden="true">
          <div className="h-14 rounded-lg bg-surface2/80" />
          <div className="h-14 rounded-lg bg-surface2/80" />
        </div>
      ) : roster.totalCount === 0 ? (
        <div
          className="rounded-lg border border-dashed border-border bg-bg p-3.5"
          data-testid="companions-empty-state"
        >
          <p className="m-0 text-sm font-medium text-text">
            No Personas configured yet
          </p>
          <p className="mb-0 mt-1 text-xs leading-5 text-text-muted">
            Create or configure a default Persona in Persona Garden, or use Quick Ask below to start a chat right away.
          </p>
          <Link
            to="/persona"
            className="mt-2.5 inline-flex items-center gap-1.5 rounded-md border border-border bg-surface px-2.5 py-1.5 text-xs font-medium text-text no-underline hover:bg-surface2"
          >
            <UserCog className="size-3.5" aria-hidden="true" />
            <span>Open Persona Garden</span>
          </Link>
        </div>
      ) : (
        <ul
          className="m-0 flex list-none flex-col gap-2 p-0"
          data-testid="companions-roster-list"
        >
          {roster.visibleEntries.map((entry) => {
            const busy = busyPersonaId === entry.id
            return (
              <li
                key={entry.id}
                data-testid={`companion-row-${entry.id}`}
                className="flex flex-col gap-2 rounded-lg border border-border bg-bg p-2.5"
              >
                <div className="flex min-w-0 items-start justify-between gap-2">
                  <div className="flex min-w-0 items-start gap-2">
                    <span
                      aria-hidden="true"
                      className={`mt-1.5 size-2 shrink-0 rounded-full ${
                        entry.isGlobalDefault || entry.isFloatingBuddy
                          ? "bg-primary"
                          : "bg-border"
                      }`}
                    />
                    <div className="min-w-0">
                      <div className="flex flex-wrap items-center gap-1.5">
                        <span className="truncate text-sm font-semibold text-text">
                          {entry.name}
                        </span>
                        {entry.isGlobalDefault ? (
                          <span
                            data-testid={`companion-default-badge-${entry.id}`}
                            className="rounded border border-primary/40 bg-primary/10 px-1.5 py-0.5 text-[11px] font-medium text-text"
                          >
                            Default
                          </span>
                        ) : null}
                        {entry.isFloatingBuddy ? (
                          <span
                            data-testid={`companion-buddy-badge-${entry.id}`}
                            className="rounded border border-success/40 bg-success/15 px-1.5 py-0.5 text-[11px] font-medium text-text"
                          >
                            Floating Buddy
                          </span>
                        ) : null}
                        {entry.roleLabel ? (
                          <span className="rounded border border-border bg-surface px-1.5 py-0.5 text-[11px] text-text-muted">
                            {entry.roleLabel}
                          </span>
                        ) : null}
                      </div>

                      {entry.boundWorkspaces.length > 0 ? (
                        <div className="mt-1 flex flex-wrap gap-1">
                          {entry.boundWorkspaces.slice(0, 2).map((ws) => (
                            <span
                              key={ws.id}
                              data-testid={`companion-workspace-badge-${entry.id}-${ws.id}`}
                              className="rounded border border-border bg-surface px-1.5 py-0.5 text-[11px] text-text-muted"
                            >
                              Workspace: {ws.name}
                            </span>
                          ))}
                        </div>
                      ) : entry.description ? (
                        <p className="mb-0 mt-0.5 line-clamp-1 text-xs text-text-muted">
                          {entry.description}
                        </p>
                      ) : null}
                    </div>
                  </div>

                  {entry.nudgeCount > 0 && onFilterByPersonaNudges ? (
                    <button
                      type="button"
                      onClick={() => onFilterByPersonaNudges(entry.id)}
                      data-testid={`companion-nudge-badge-${entry.id}`}
                      className="shrink-0 rounded-full border border-primary/40 bg-primary/10 px-2 py-0.5 text-[11px] font-medium text-text hover:bg-primary/15 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                    >
                      {entry.nudgeCount}{" "}
                      {entry.nudgeCount === 1 ? "nudge" : "nudges"}
                    </button>
                  ) : null}
                </div>

                {/* Single-click management & interaction row */}
                <div className="flex flex-wrap items-center gap-1.5 pl-4">
                  <Link
                    to={`/persona?persona=${encodeURIComponent(entry.id)}`}
                    className="inline-flex items-center gap-1 rounded-md border border-border bg-surface px-2 py-1 text-[11px] font-medium text-text no-underline transition-colors hover:bg-surface2 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                  >
                    <MessageSquare className="size-3" aria-hidden="true" />
                    <span>Open</span>
                  </Link>

                  {!entry.isGlobalDefault ? (
                    <button
                      type="button"
                      onClick={() => onSetGlobalDefault(entry.id)}
                      data-testid={`companion-set-default-${entry.id}`}
                      className="inline-flex items-center gap-1 rounded-md border border-border bg-surface px-2 py-1 text-[11px] font-medium text-text-muted transition-colors hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                    >
                      <Star className="size-3" aria-hidden="true" />
                      <span>Set as default</span>
                    </button>
                  ) : null}

                  {!entry.isGlobalDefault ? (
                    <button
                      type="button"
                      onClick={() => onTogglePinned(entry.id)}
                      aria-pressed={entry.isPinned}
                      data-testid={`companion-pin-roster-${entry.id}`}
                      className="inline-flex items-center gap-1 rounded-md border border-border bg-surface px-2 py-1 text-[11px] font-medium text-text-muted transition-colors hover:bg-surface2 hover:text-text focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
                    >
                      {entry.isPinned ? (
                        <>
                          <PinOff className="size-3" aria-hidden="true" />
                          <span>Unpin</span>
                        </>
                      ) : (
                        <>
                          <Pin className="size-3" aria-hidden="true" />
                          <span>Pin</span>
                        </>
                      )}
                    </button>
                  ) : null}

                  <button
                    type="button"
                    disabled={busy}
                    aria-pressed={entry.isFloatingBuddy}
                    onClick={() => onToggleFloatingBuddy(entry)}
                    data-testid={`companion-pin-buddy-${entry.id}`}
                    className={`inline-flex items-center gap-1 rounded-md px-2 py-1 text-[11px] font-medium transition-colors disabled:opacity-50 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus ${
                      entry.isFloatingBuddy
                        ? "border border-success/40 bg-success/15 text-text hover:bg-success/20"
                        : "border border-border bg-surface text-text-muted hover:bg-surface2 hover:text-text"
                    }`}
                  >
                    <AppWindow className="size-3" aria-hidden="true" />
                    <span>
                      {entry.isFloatingBuddy
                        ? "Unpin Buddy"
                        : "Pin as floating Buddy"}
                    </span>
                  </button>
                </div>
              </li>
            )
          })}
        </ul>
      )}

      {/* Decision #6: Lightweight 1-line Quick-Ask handoff composer */}
      <form
        onSubmit={(event) => void handleQuickAskSubmit(event)}
        data-testid="companions-quick-ask-form"
        className="flex items-center gap-1.5 rounded-lg border border-border bg-bg p-1.5 focus-within:border-primary/50 focus-within:ring-2 focus-within:ring-focus"
      >
        {roster.allEntries.length > 0 ? (
          <select
            aria-label="Choose Persona for Quick Ask"
            data-testid="companions-quick-ask-persona"
            value={selectedQuickAskId}
            onChange={(event) => setSelectedQuickAskId(event.target.value)}
            className="max-w-[110px] shrink-0 rounded-md border border-border bg-surface px-2 py-1.5 text-xs font-medium text-text focus:outline-none"
          >
            {roster.allEntries.map((entry) => (
              <option key={entry.id} value={entry.id}>
                {entry.name}
              </option>
            ))}
          </select>
        ) : null}
        <input
          type="text"
          value={quickAskText}
          onChange={(event) => setQuickAskText(event.target.value)}
          placeholder={
            selectedPersona
              ? `Ask ${selectedPersona.name} about your library or start a task...`
              : "Ask about your library or start a task..."
          }
          aria-label="Quick Ask prompt"
          data-testid="companions-quick-ask-input"
          className="min-w-0 flex-1 border-0 bg-transparent px-2 py-1 text-xs text-text placeholder:text-text-subtle focus:outline-none"
        />
        <button
          type="submit"
          disabled={!quickAskText.trim() || submitting}
          aria-label="Send Quick Ask"
          data-testid="companions-quick-ask-submit"
          className="inline-flex shrink-0 items-center justify-center rounded-md bg-primaryStrong px-2.5 py-1.5 text-xs font-medium text-primary-strong-foreground transition-opacity hover:opacity-95 disabled:cursor-not-allowed disabled:opacity-45 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus"
        >
          <Send className="size-3.5" aria-hidden="true" />
        </button>
      </form>

      {/* Footer link to Persona Garden */}
      <div className="flex items-center justify-between border-t border-border pt-2.5 text-xs">
        <Link
          to="/persona"
          data-testid="companions-view-all-link"
          className="inline-flex items-center gap-1 font-medium text-primary no-underline hover:underline"
        >
          <span>
            {roster.overflowCount > 0
              ? `View all ${roster.totalCount} in Persona Garden`
              : "Open Persona Garden"}
          </span>
          <ArrowRight className="size-3.5" aria-hidden="true" />
        </Link>
        <Link
          to="/companion"
          className="font-medium text-text-muted no-underline hover:text-text hover:underline"
        >
          Memory &amp; Goals →
        </Link>
      </div>
    </section>
  )
}
