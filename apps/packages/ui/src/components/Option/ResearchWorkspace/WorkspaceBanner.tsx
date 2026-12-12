import React from "react"
import { ChevronDown, ChevronUp } from "lucide-react"
import type { WorkspaceBanner as WorkspaceBannerModel } from "@/types/workspace"

type WorkspaceBannerProps = {
  banner: WorkspaceBannerModel
  workspaceName: string
  isMobile: boolean
}

const hasBannerContent = (banner: WorkspaceBannerModel): boolean =>
  banner.title.trim().length > 0 ||
  banner.subtitle.trim().length > 0 ||
  Boolean(banner.image?.dataUrl)

export const WorkspaceBanner: React.FC<WorkspaceBannerProps> = ({
  banner,
  workspaceName,
  isMobile
}) => {
  const hasImage = Boolean(banner.image?.dataUrl)
  const [collapsed, setCollapsed] = React.useState(!hasImage)

  React.useEffect(() => {
    setCollapsed(!hasImage)
  }, [hasImage, workspaceName, banner.title, banner.subtitle])

  if (!hasBannerContent(banner)) {
    return null
  }

  const title = banner.title.trim() || workspaceName || "Research Workspace"
  const subtitle = banner.subtitle.trim()
  const backgroundImage = hasImage
    ? `linear-gradient(120deg, rgba(8, 12, 18, 0.78) 0%, rgba(8, 12, 18, 0.34) 100%), url(${banner.image!.dataUrl})`
    : "linear-gradient(125deg, color-mix(in oklab, var(--primary) 12%, var(--surface-2)) 0%, var(--surface-2) 100%)"

  const titleToneClass = hasImage ? "text-white" : "text-text"
  const subtitleToneClass = hasImage ? "text-white/90" : "text-text-muted"
  const iconToneClass = hasImage ? "text-white/80" : "text-text-muted"
  const CollapseIcon = collapsed ? ChevronDown : ChevronUp

  if (collapsed) {
    return (
      <section
        data-testid="workspace-banner"
        aria-label={title}
        className="mx-2 mt-2 overflow-hidden rounded-xl border border-border/70 shadow-card"
        style={{
          backgroundImage,
          backgroundPosition: "center",
          backgroundSize: "cover"
        }}
      >
        <button
          type="button"
          aria-expanded={false}
          onClick={() => setCollapsed(false)}
          className="flex h-11 w-full items-center justify-between px-4 text-left outline-none focus-visible:ring-2 focus-visible:ring-inset focus-visible:ring-focus"
        >
          <div className="min-w-0 flex-1">
            <span
              data-testid="workspace-banner-title"
              className={`block truncate text-sm font-semibold ${titleToneClass}`}
            >
              {title}
            </span>
            {subtitle.length > 0 && (
              <span
                data-testid="workspace-banner-subtitle"
                className={`block truncate text-xs ${subtitleToneClass}`}
              >
                {subtitle}
              </span>
            )}
          </div>
          <CollapseIcon className={`h-4 w-4 shrink-0 ${iconToneClass}`} aria-hidden="true" />
        </button>
      </section>
    )
  }

  return (
    <section
      data-testid="workspace-banner"
      aria-label={title}
      className={`group relative mx-2 mt-2 overflow-hidden rounded-xl border border-border/70 shadow-card ${
        isMobile ? "min-h-[96px]" : "min-h-[120px]"
      }`}
      style={{
        backgroundImage,
        backgroundPosition: "center",
        backgroundSize: "cover"
      }}
    >
      <button
        type="button"
        data-testid="workspace-banner-collapse"
        aria-expanded={true}
        onClick={() => setCollapsed(true)}
        className={`absolute right-2 top-2 rounded-full p-1.5 opacity-80 transition hover:opacity-100 focus-visible:opacity-100 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-focus motion-reduce:transition-none sm:opacity-0 sm:group-hover:opacity-100 ${
          hasImage
            ? "bg-black/40 text-white hover:bg-black/60"
            : "bg-surface/80 text-text-muted hover:bg-surface hover:text-text"
        }`}
        aria-label="Collapse banner"
      >
        <CollapseIcon className="h-3.5 w-3.5" aria-hidden="true" />
      </button>
      <div
        className={`flex h-full flex-col justify-end px-4 py-3 ${
          isMobile ? "gap-1" : "gap-1.5"
        }`}
      >
        <h2
          data-testid="workspace-banner-title"
          className={`line-clamp-2 font-semibold ${titleToneClass} ${
            isMobile ? "text-base" : "text-lg"
          }`}
        >
          {title}
        </h2>
        {subtitle.length > 0 && (
          <p
            data-testid="workspace-banner-subtitle"
            className={`line-clamp-2 max-w-3xl text-sm ${subtitleToneClass}`}
          >
            {subtitle}
          </p>
        )}
      </div>
    </section>
  )
}
