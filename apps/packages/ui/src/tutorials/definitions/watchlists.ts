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
        "Pick a Watchlist here. Create Watchlist walks you through feeds, schedule, format and delivery.",
      placement: "bottom",
      disableBeacon: true
    },
    {
      target: '[data-tour="watchlists-setup-health"]',
      titleKey: "tutorials:watchlists.basics.setupHealthTitle",
      titleFallback: "Setup & Health",
      contentKey: "tutorials:watchlists.basics.setupHealthContent",
      contentFallback:
        "Manage feeds, monitors, and run activity here to keep your Watchlist collecting smoothly.",
      placement: "bottom",
      optional: true
    },
    {
      // The flat tab bar has a Feeds tab instead of Setup & Health.
      target: '[data-tour="watchlists-add-feeds"]',
      titleKey: "tutorials:watchlists.basics.feedsTitle",
      titleFallback: "Add Feeds",
      contentKey: "tutorials:watchlists.basics.feedsContent",
      contentFallback:
        "Feeds are sources like RSS feeds or websites that your monitors check for new content.",
      placement: "bottom",
      optional: true
    },
    {
      target: '[data-tour="watchlists-review-updates"]',
      titleKey: "tutorials:watchlists.basics.articlesTitle",
      titleFallback: "Review Updates",
      contentKey: "tutorials:watchlists.basics.articlesContent",
      contentFallback:
        "Updates are what your monitors collected. Open Updates to read and triage them.",
      placement: "top"
    },
    {
      target: '[data-tour="watchlists-view-reports"]',
      titleKey: "tutorials:watchlists.basics.reportsTitle",
      titleFallback: "Read Reports",
      contentKey: "tutorials:watchlists.basics.reportsContent",
      contentFallback:
        "Open Reports to read generated briefings, listen to audio summaries, and customize templates.",
      placement: "bottom"
    }
  ]
}

export const watchlistsTutorials: TutorialDefinition[] = [watchlistsBasics]
