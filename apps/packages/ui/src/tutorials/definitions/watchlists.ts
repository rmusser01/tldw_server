/**
 * Watchlists Tutorial Definitions
 */

import { Rss } from "lucide-react"
import type { TutorialDefinition } from "../registry"

const watchlistsBasics: TutorialDefinition = {
  id: "watchlists-basics",
  routePattern: "/watchlists",
  labelKey: "tutorials:watchlists.basics.label",
  labelFallback: "Watchlists Basics",
  descriptionKey: "tutorials:watchlists.basics.description",
  descriptionFallback:
    "Learn how to add feeds, create monitors, and review collected updates",
  icon: Rss,
  priority: 1,
  steps: [
    {
      target: '[data-testid="watchlists-outcome-first-region"]',
      titleKey: "tutorials:watchlists.basics.setupTitle",
      titleFallback: "Your Watchlist",
      contentKey: "tutorials:watchlists.basics.setupContent",
      contentFallback:
        "Pick a Watchlist here. Create Watchlist walks you through sources, schedule, format and delivery.",
      placement: "bottom",
      disableBeacon: true
    },
    {
      target: '[data-tour="watchlists-add-feeds"]',
      titleKey: "tutorials:watchlists.basics.feedsTitle",
      titleFallback: "Add Feeds",
      contentKey: "tutorials:watchlists.basics.feedsContent",
      contentFallback:
        "Feeds are sources like RSS feeds or websites that your monitors check for new content.",
      placement: "bottom"
    },
    {
      target: '[data-tour="watchlists-create-monitors"]',
      titleKey: "tutorials:watchlists.basics.monitorsTitle",
      titleFallback: "Create Monitors",
      contentKey: "tutorials:watchlists.basics.monitorsContent",
      contentFallback:
        "Monitors run on a schedule to fetch and process content from your feeds. Find them beside your feeds, and choose a preset schedule like daily or hourly.",
      placement: "bottom"
    },
    {
      target: '[data-tour="watchlists-review-updates"]',
      titleKey: "tutorials:watchlists.basics.articlesTitle",
      titleFallback: "Review Updates",
      contentKey: "tutorials:watchlists.basics.articlesContent",
      contentFallback:
        "Updates are what your monitors collected. Open Updates to read and triage them.",
      placement: "top"
    }
  ]
}

export const watchlistsTutorials: TutorialDefinition[] = [watchlistsBasics]
