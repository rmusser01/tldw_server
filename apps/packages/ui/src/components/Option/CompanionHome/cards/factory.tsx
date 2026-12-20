import type { CompanionHomeItem } from "@/services/companion-home"

import {
  CompanionHomeCardShell,
  type CompanionHomeCardState
} from "./CardShell"

type CompanionHomeCardProps = {
  items: CompanionHomeItem[]
  state?: CompanionHomeCardState
  onRetry?: () => void
}

type CompanionHomeCardConfig = {
  title: string
  emptyLabel: string
  emptyDescription: string
  viewAllHref: string
  viewAllLabel: string
}

export const COMPANION_HOME_CARD_CONFIG = {
  inbox: {
    title: "Inbox Preview",
    emptyLabel: "Inbox is clear",
    emptyDescription: "Authoritative notifications and reflections will show up here first.",
    viewAllHref: "/notifications",
    viewAllLabel: "Notifications"
  },
  needsAttention: {
    title: "Needs Attention",
    emptyLabel: "No follow-ups are overdue",
    emptyDescription: "Derived reminders from goals, reading, and unfinished work will surface here.",
    viewAllHref: "/companion?section=goals",
    viewAllLabel: "Companion Memory & Goals"
  },
  resumeWork: {
    title: "Resume Work",
    emptyLabel: "No resumable work yet",
    emptyDescription: "Goal follow-ups, reading queue items, and unfinished notes will appear here.",
    viewAllHref: "/notes",
    viewAllLabel: "Notes"
  },
  goalsFocus: {
    title: "Goals / Focus",
    emptyLabel: "No active goals are in focus",
    emptyDescription: "Active companion goals and their next progress checkpoints show up here.",
    viewAllHref: "/companion?section=goals",
    viewAllLabel: "Companion Goals"
  },
  recentActivity: {
    title: "Recent Activity",
    emptyLabel: "No recent activity yet",
    emptyDescription: "Fresh captures and companion-linked events will show up here once the workspace is active.",
    viewAllHref: "/companion?section=activity",
    viewAllLabel: "Companion Activity"
  },
  readingQueue: {
    title: "Reading Queue",
    emptyLabel: "Reading queue is clear",
    emptyDescription: "Saved and in-progress reading items stay visible here so they do not get buried.",
    viewAllHref: "/collections",
    viewAllLabel: "Reading Lists"
  }
} as const satisfies Record<string, CompanionHomeCardConfig>

export const createCompanionHomeCard = (
  displayName: string,
  config: CompanionHomeCardConfig
) => {
  const CompanionHomeCard = ({ items, state, onRetry }: CompanionHomeCardProps) => (
    <CompanionHomeCardShell
      title={config.title}
      items={items}
      state={state}
      emptyLabel={config.emptyLabel}
      emptyDescription={config.emptyDescription}
      viewAllHref={config.viewAllHref}
      viewAllLabel={config.viewAllLabel}
      onRetry={onRetry}
    />
  )

  CompanionHomeCard.displayName = displayName

  return CompanionHomeCard
}
