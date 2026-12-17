import { describe, expect, it } from "vitest"

import {
  isAmazonURL,
  isTweet,
  isTwitterProfile,
  isTwitterTimeline,
  isWikipedia
} from "@/parser/url-predicates"

describe("parser URL predicates", () => {
  it.each([
    ["https://twitter.com/alice/status/123456", true],
    ["https://x.com/alice/status/123456", true],
    ["https://twitter.com/alice", false],
    ["https://x.com/home", false],
    ["https://example.com/post/1", false]
  ])("isTweet(%s) is %s", (url, expected) => {
    expect(isTweet(url)).toBe(expected)
  })

  it.each([
    ["https://twitter.com/home", true],
    ["https://x.com/home", true],
    ["http://x.com/home", false],
    ["https://x.com/home?src=hashtag_click", false],
    ["https://x.com/alice", false]
  ])("isTwitterTimeline(%s) is %s", (url, expected) => {
    expect(isTwitterTimeline(url)).toBe(expected)
  })

  it.each([
    ["https://x.com/alice", true],
    // The home timeline also matches the profile check.
    ["https://x.com/home", true],
    // Only x.com profiles match; recorded on TASK-13526 and unchanged here.
    ["https://twitter.com/alice", false],
    ["https://example.com/alice", false]
  ])("isTwitterProfile(%s) is %s", (url, expected) => {
    expect(isTwitterProfile(url)).toBe(expected)
  })

  it.each([
    ["https://www.amazon.com/dp/B000", true],
    ["https://amazon.co.uk/dp/B000", true],
    ["https://www.AMAZON.de/dp/B000", true],
    ["https://www.amazonsupplier.com/x", false],
    ["https://example.com/amazon", false]
  ])("isAmazonURL(%s) is %s", (url, expected) => {
    expect(isAmazonURL(url)).toBe(expected)
  })

  it.each([
    ["https://en.wikipedia.org/wiki/Recursion", true],
    ["https://en.m.wikipedia.org/wiki/Recursion", true],
    ["https://en.wikipedia.org/w/index.php?title=Recursion", false],
    ["https://example.com/wiki/Recursion", false]
  ])("isWikipedia(%s) is %s", (url, expected) => {
    expect(isWikipedia(url)).toBe(expected)
  })
})
