import React from "react"
import { Compass, Crown, MapPin, UserRound, UsersRound } from "lucide-react"
import { PageShell } from "@/components/Common/PageShell"

const modes = [
  { id: "solo", label: "Play Solo", icon: UserRound },
  { id: "host", label: "Host a Game", icon: Crown },
  { id: "join", label: "Join a Game", icon: UsersRound }
] as const
export type PlayMode = (typeof modes)[number]["id"]
export type OwnerMode = Exclude<PlayMode, "join">

export function PlayLayout({
  mode,
  choose,
  children
}: {
  mode: PlayMode
  choose: (next: PlayMode) => void
  children: React.ReactNode
}) {
  return (
    <PageShell
      className="space-y-5 py-5 text-sm text-text [overflow-wrap:anywhere]"
      maxWidthClassName="max-w-screen-2xl"
    >
      <header className="flex flex-wrap items-center justify-between gap-3">
        <h1 className="flex items-center gap-2 text-xl font-semibold">
          <Compass aria-hidden className="text-primary" /> RPG
        </h1>
        <div
          role="group"
          aria-label="Play mode"
          className="grid w-full grid-cols-3 gap-1 rounded-xl border border-border bg-surface2 p-1 sm:w-auto"
        >
          {modes.map(({ id, label, icon: Icon }) => (
            <button
              key={id}
              type="button"
              aria-pressed={mode === id}
              onClick={() => choose(id)}
              className="flex min-h-11 flex-col items-center justify-center gap-1 rounded-lg px-1 py-2 text-xs font-medium text-text-muted hover:bg-surface focus-visible:outline-2 focus-visible:outline-focus aria-pressed:bg-surface aria-pressed:text-primary aria-pressed:shadow-sm sm:flex-row sm:gap-2 sm:px-4 sm:text-sm"
            >
              <Icon aria-hidden size={16} />
              {label}
            </button>
          ))}
        </div>
      </header>
      {children}
    </PageShell>
  )
}

export function PlayColumns({
  navigation,
  children,
  tools
}: {
  navigation: React.ReactNode
  children: React.ReactNode
  tools: React.ReactNode
}) {
  return (
    <div className="grid min-w-0 items-start gap-4 lg:grid-cols-[minmax(0,1fr)_20rem] xl:grid-cols-[15rem_minmax(0,1fr)_21rem]">
      <aside
        aria-label="Session navigation"
        className="min-w-0 space-y-4 lg:col-span-2 xl:col-span-1"
      >
        {navigation}
      </aside>
      <div className="min-w-0 space-y-4">{children}</div>
      {tools}
    </div>
  )
}

export function SceneHeader({
  title,
  caption
}: {
  title: string
  caption: string
}) {
  return (
    <header className="relative isolate flex min-h-36 min-w-0 items-end overflow-hidden rounded-xl bg-slate-900 p-5 text-white sm:min-h-44">
      <div
        aria-hidden
        className="absolute inset-0 bg-cover bg-center"
        style={{ backgroundImage: "url(/rpg-harbor.svg)" }}
      />
      <div
        aria-hidden
        className="absolute inset-0 bg-gradient-to-t from-slate-950 via-slate-950/40 to-transparent"
      />
      <div className="relative space-y-1">
        <p className="flex items-center gap-1.5 text-xs font-semibold uppercase tracking-widest text-amber-200">
          <MapPin aria-hidden size={14} />
          {caption}
        </p>
        <h2 className="font-serif text-2xl leading-tight sm:text-3xl">
          {title}
        </h2>
      </div>
    </header>
  )
}
