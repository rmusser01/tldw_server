// @vitest-environment jsdom

import React from "react"
import { fireEvent, render, screen, waitFor, within } from "@testing-library/react"
import { describe, expect, it, vi } from "vitest"
import { watchlistsT } from "../../shared/__tests__/watchlists-test-t"
import type { VerifiedFeedCandidate } from "../types"
import { VerifiedFeedCard, VerifiedFeedCardList } from "../VerifiedFeedCard"

vi.mock("react-i18next", () => ({
  useTranslation: () => ({
    t: watchlistsT
  })
}))

const createCandidate = (
  overrides: Partial<VerifiedFeedCandidate> = {}
): VerifiedFeedCandidate => ({
  resolvedUrl: "https://blog.example.com/rss.xml",
  sourceType: "rss",
  suggestedName: "Example Security Blog",
  feedTitle: "Example Security Blog",
  itemCount: 4,
  headlines: [
    {
      title: "Advisory 1",
      url: "https://blog.example.com/post-1",
      published: "2026-12-01"
    },
    {
      title: "Advisory 2",
      url: "https://blog.example.com/post-2",
      published: "2026-12-02"
    },
    {
      title: "Advisory 3",
      url: "https://blog.example.com/post-3"
    },
    {
      title: "Advisory 4 (should not render)"
    }
  ],
  alreadyTracked: false,
  ...overrides
})

describe("VerifiedFeedCard & VerifiedFeedCardList", () => {
  it("displays feed_title, type badge, item count, up to 3 headlines, and passes edited name to onAdd", () => {
    const onAdd = vi.fn()
    const candidate = createCandidate({
      feedTitle: "Krebs on Security",
      suggestedName: "Krebs on Security"
    })

    render(<VerifiedFeedCard candidate={candidate} onAdd={onAdd} />)

    expect(screen.getByText("Krebs on Security")).toBeInTheDocument()
    expect(screen.getByText("RSS")).toBeInTheDocument()
    expect(screen.getByText("4 recent updates")).toBeInTheDocument()

    expect(screen.getByText("Advisory 1")).toBeInTheDocument()
    expect(screen.getByText("2026-12-01")).toBeInTheDocument()
    expect(screen.getByText("Advisory 2")).toBeInTheDocument()
    expect(screen.getByText("Advisory 3")).toBeInTheDocument()
    expect(screen.queryByText("Advisory 4 (should not render)")).not.toBeInTheDocument()

    const feedLink = screen.getByRole("link", {
      name: /blog\.example\.com\/rss\.xml/i
    })
    expect(feedLink).toHaveAttribute("href", "https://blog.example.com/rss.xml")
    expect(feedLink).toHaveAttribute("target", "_blank")
    expect(feedLink).toHaveAttribute("rel", "noopener noreferrer")

    const nameInput = screen.getByDisplayValue("Krebs on Security")
    fireEvent.change(nameInput, { target: { value: "My Security Feed" } })

    const addButton = screen.getByRole("button", { name: /add to watchlist/i })
    fireEvent.click(addButton)

    expect(onAdd).toHaveBeenCalledTimes(1)
    expect(onAdd).toHaveBeenCalledWith(candidate, "My Security Feed")
  })

  it("disables Add button and shows Already in watchlist or Added badges appropriately", () => {
    const onAdd = vi.fn()
    const { rerender } = render(
      <VerifiedFeedCard
        candidate={createCandidate({ alreadyTracked: true, added: false })}
        onAdd={onAdd}
      />
    )

    expect(screen.getByText("Already in watchlist")).toHaveAttribute(
      "data-ds-variant",
      "secondary"
    )
    const disabledAddBtn = screen.getByRole("button", {
      name: /add to watchlist/i
    })
    expect(disabledAddBtn).toBeDisabled()
    fireEvent.click(disabledAddBtn)
    expect(onAdd).not.toHaveBeenCalled()

    rerender(
      <VerifiedFeedCard
        candidate={createCandidate({ alreadyTracked: true, added: true })}
        onAdd={onAdd}
      />
    )

    const addedBadge = screen.getByText("Added")
    expect(addedBadge).toHaveAttribute("data-ds-component", "Badge")
    expect(addedBadge).toHaveAttribute("data-ds-variant", "success")
    expect(
      screen.getByRole("button", { name: /added to watchlist/i })
    ).toBeDisabled()
  })

  it("shows Add all verified (N) only for 2+ un-added cards and forwards edited nameOverrides", async () => {
    const onAdd = vi.fn()
    const onAddAll = vi.fn().mockResolvedValue(undefined)
    const onTestDiscoveredFeed = vi.fn()

    const c1 = createCandidate({
      resolvedUrl: "https://one.example/rss.xml",
      feedTitle: "Feed One",
      suggestedName: "Feed One"
    })
    const c2 = createCandidate({
      resolvedUrl: "https://two.example/atom.xml",
      sourceType: "site",
      feedTitle: "Feed Two",
      suggestedName: "Feed Two"
    })
    const cTracked = createCandidate({
      resolvedUrl: "https://tracked.example/rss.xml",
      feedTitle: "Tracked Feed",
      suggestedName: "Tracked Feed",
      alreadyTracked: true
    })

    const { rerender } = render(
      <VerifiedFeedCardList
        verifiedFeeds={[c1, cTracked]}
        onAdd={onAdd}
        onAddAll={onAddAll}
        onTestDiscoveredFeed={onTestDiscoveredFeed}
      />
    )

    // Only 1 un-added candidate -> batch button must not render
    expect(
      screen.queryByTestId("discovery-add-all-verified")
    ).not.toBeInTheDocument()

    rerender(
      <VerifiedFeedCardList
        verifiedFeeds={[c1, c2, cTracked]}
        onAdd={onAdd}
        onAddAll={onAddAll}
        onTestDiscoveredFeed={onTestDiscoveredFeed}
      />
    )

    const addAllBtn = screen.getByTestId("discovery-add-all-verified")
    expect(addAllBtn).toHaveTextContent("Add all verified (2)")

    // Edit name on first card before clicking Add all
    const firstCardInput = screen.getByDisplayValue("Feed One")
    fireEvent.change(firstCardInput, { target: { value: "Custom One" } })

    fireEvent.click(addAllBtn)

    await waitFor(() => expect(onAddAll).toHaveBeenCalledTimes(1))
    expect(onAddAll).toHaveBeenCalledWith([c1, c2], {
      "https://one.example/rss.xml": "Custom One"
    })
  })

  it("renders Test & Add chips for unverified discoveredFeeds, skips duplicates/unsafe URLs, and invokes onTestDiscoveredFeed with per-URL loading", async () => {
    let resolveTest!: () => void
    const pendingPromise = new Promise<void>((resolve) => {
      resolveTest = resolve
    })
    const onTestDiscoveredFeed = vi.fn().mockReturnValueOnce(pendingPromise)

    const verified = createCandidate({
      resolvedUrl: "https://site.example/rss.xml"
    })

    render(
      <VerifiedFeedCardList
        verifiedFeeds={[verified]}
        discoveredFeeds={[
          "https://site.example/rss.xml/",
          "https://site.example/atom.xml",
          "https://site.example/json.xml",
          "javascript:alert(1)",
          "file:///etc/passwd"
        ]}
        onAdd={vi.fn()}
        onAddAll={vi.fn()}
        onTestDiscoveredFeed={onTestDiscoveredFeed}
      />
    )

    const chips = screen.getAllByTestId("discovery-test-discovered-feed")
    expect(chips).toHaveLength(2)
    expect(chips[0]).toHaveTextContent("https://site.example/atom.xml")
    expect(chips[1]).toHaveTextContent("https://site.example/json.xml")

    fireEvent.click(chips[0])
    expect(onTestDiscoveredFeed).toHaveBeenCalledTimes(1)
    expect(onTestDiscoveredFeed).toHaveBeenCalledWith(
      "https://site.example/atom.xml"
    )

    await waitFor(() => {
      expect(chips[0]).toBeDisabled()
    })
    expect(chips[1]).not.toBeDisabled()

    resolveTest()
    await waitFor(() => {
      expect(chips[0]).not.toBeDisabled()
    })
  })

  it("never renders non-http(s) URLs as clickable href links", () => {
    const unsafeCandidate = createCandidate({
      resolvedUrl: "javascript:alert(1)",
      feedTitle: "Unsafe Feed",
      suggestedName: "Unsafe Feed",
      headlines: [
        {
          title: "Evil Headline",
          url: "javascript:evil()",
          published: "2026-12-01"
        },
        {
          title: "File Headline",
          url: "file:///etc/passwd"
        },
        {
          title: "Safe Headline",
          url: "https://safe.example.com/post"
        }
      ]
    })

    const { container } = render(
      <VerifiedFeedCard candidate={unsafeCandidate} onAdd={vi.fn()} />
    )

    const links = Array.from(container.querySelectorAll("a"))
    expect(links).toHaveLength(1)
    expect(links[0]).toHaveAttribute("href", "https://safe.example.com/post")
    expect(within(container).getByText("Evil Headline")).toBeInTheDocument()
    expect(within(container).getByText("File Headline")).toBeInTheDocument()
  })
})
