import React from "react"

type HomeSkeletonProps = {
  surface: "options" | "sidepanel"
}

export function HomeSkeleton({ surface }: HomeSkeletonProps) {
  const isSidepanel = surface === "sidepanel"

  return (
    <div
      className="flex flex-col gap-4"
      data-testid="companion-home-page"
      aria-busy="true"
    >
      <div className="flex flex-wrap items-center justify-between gap-3 rounded-xl border border-border bg-surface px-4 py-3">
        <div className="flex items-center gap-3">
          <h1 className="m-0 text-xl font-semibold text-text">
            {isSidepanel ? "Companion" : "Home"}
          </h1>
          <span className="text-xs text-text-muted">
            Loading your companion home dashboard.
          </span>
        </div>
        <div className="flex items-center gap-2 motion-safe:animate-pulse" aria-hidden="true">
          <div className="h-8 w-20 rounded-md bg-surface2" />
          <div className="h-8 w-24 rounded-md bg-surface2" />
        </div>
      </div>

      <div
        className={
          isSidepanel
            ? "flex flex-col gap-4 motion-safe:animate-pulse"
            : "grid gap-4 lg:grid-cols-[minmax(0,1fr)_360px] motion-safe:animate-pulse"
        }
        aria-hidden="true"
      >
        <div className="flex flex-col gap-4">
          <div className="rounded-xl border border-border bg-surface p-4">
            <div className="h-5 w-36 rounded bg-surface2" />
            <div className="mt-4 space-y-3">
              <div className="h-14 rounded-lg bg-surface2/80" />
              <div className="h-14 rounded-lg bg-surface2/80" />
              <div className="h-14 rounded-lg bg-surface2/80" />
            </div>
          </div>
          <div className="rounded-xl border border-border bg-surface p-4">
            <div className="h-5 w-40 rounded bg-surface2" />
            <div className="mt-4 space-y-2.5">
              <div className="h-12 rounded-lg bg-surface2/80" />
              <div className="h-12 rounded-lg bg-surface2/80" />
            </div>
          </div>
        </div>
        {!isSidepanel ? (
          <div className="flex flex-col gap-4">
            <div className="rounded-xl border border-border bg-surface p-4">
              <div className="h-5 w-28 rounded bg-surface2" />
              <div className="mt-4 space-y-2.5">
                <div className="h-12 rounded-lg bg-surface2/80" />
                <div className="h-12 rounded-lg bg-surface2/80" />
                <div className="h-10 rounded-md bg-surface2/80" />
              </div>
            </div>
            <div className="rounded-xl border border-border bg-surface p-4">
              <div className="h-5 w-32 rounded bg-surface2" />
              <div className="mt-4 grid grid-cols-2 gap-2">
                <div className="h-10 rounded-lg bg-surface2/80" />
                <div className="h-10 rounded-lg bg-surface2/80" />
                <div className="h-10 rounded-lg bg-surface2/80" />
                <div className="h-10 rounded-lg bg-surface2/80" />
              </div>
            </div>
          </div>
        ) : null}
      </div>
    </div>
  )
}
