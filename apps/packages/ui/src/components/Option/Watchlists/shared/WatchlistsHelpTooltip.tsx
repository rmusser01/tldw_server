import React from "react"
import { Button, Popover } from "antd"
import { CircleHelp, ExternalLink } from "lucide-react"
import { useTranslation } from "react-i18next"
import { WATCHLISTS_HELP_DOCS, type WatchlistsHelpTopic } from "./help-docs"

interface WatchlistsHelpTooltipProps {
  topic: WatchlistsHelpTopic
  className?: string
  testId?: string
}

const TOPIC_FALLBACKS: Record<
  WatchlistsHelpTopic,
  { label: string; title: string; description: string }
> = {
  opml: {
    label: "OPML feed import",
    title: "Import many feeds quickly",
    description:
      "Use OPML when moving feed lists from another reader so setup takes minutes instead of manual entry."
  },
  cron: {
    label: "cron scheduling",
    title: "Set a reliable monitor schedule",
    description:
      "Start with presets for daily or weekday runs. Use cron only when you need exact custom timing."
  },
  ttl: {
    label: "retention window",
    title: "Control how long reports stay available",
    description:
      "Set retention to keep briefings only as long as your review workflow needs before automatic cleanup."
  },
  jinja2: {
    label: "Jinja2 templates",
    title: "Customize briefing format",
    description:
      "Start from a preset report template, then edit sections to shape briefing tone, structure, and audio script text."
  },
  claimClusters: {
    label: "claim tracking",
    title: "Track repeating claims across feeds",
    description:
      "Subscribe to claim clusters to follow how the same claim evolves across feeds without manual tagging."
  }
}

export const WatchlistsHelpTooltip: React.FC<WatchlistsHelpTooltipProps> = ({
  topic,
  className,
  testId
}) => {
  const { t } = useTranslation(["watchlists"])
  const fallback = TOPIC_FALLBACKS[topic]
  const docsHref = WATCHLISTS_HELP_DOCS[topic]
  const topicLabel = t(
    `watchlists:help.topics.${topic}.label`,
    fallback.label
  )
  const title = t(
    `watchlists:help.topics.${topic}.title`,
    fallback.title
  )
  const description = t(
    `watchlists:help.topics.${topic}.description`,
    fallback.description
  )
  const ariaLabel = t("watchlists:help.openTopic", "Open help for {{topic}}", {
    topic: topicLabel
  })

  return (
    <Popover
      trigger="click"
      title={<span className="text-sm font-medium text-text">{title}</span>}
      content={
        <div className="max-w-[280px] space-y-2">
          <div className="text-xs text-text-muted">{description}</div>
          <a
            href={docsHref}
            target="_blank"
            rel="noreferrer"
            className="inline-flex min-h-8 items-center gap-1 text-xs font-medium text-primary hover:underline"
          >
            {t("watchlists:help.learnMore", "Learn more")}
            <ExternalLink className="h-3 w-3" aria-hidden />
          </a>
        </div>
      }
    >
      <Button
        type="text"
        size="small"
        icon={<CircleHelp className="h-4 w-4" aria-hidden />}
        aria-label={ariaLabel}
        data-testid={testId || `watchlists-help-${topic}`}
        className={`min-h-8 min-w-8 [@media(pointer:coarse)]:min-h-11 [@media(pointer:coarse)]:min-w-11 !p-0 text-text-muted ${className || ""}`}
      />
    </Popover>
  )
}
