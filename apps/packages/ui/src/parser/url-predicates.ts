// URL checks for the specialized page parsers. This module has no imports on purpose: a caller
// decides whether a parser applies, and so whether to load it, without pulling that parser's
// cheerio or turndown dependency into its own chunk.

export const isTweet = (url: string) => {
  const TWEET_REGEX = /twitter\.com\/[a-zA-Z0-9_]+\/status\/[0-9]+/g
  const X_REGEX = /x\.com\/[a-zA-Z0-9_]+\/status\/[0-9]+/g
  return TWEET_REGEX.test(url) || X_REGEX.test(url)
}

export const isTwitterTimeline = (url: string) => {
  return url === "https://twitter.com/home" || url === "https://x.com/home"
}

export const isTwitterProfile = (url: string) => {
  const PROFILE_REGEX = /x\.com\/[a-zA-Z0-9_]+/g
  const X_REGEX = /x\.com\/[a-zA-Z0-9_]+/g
  return PROFILE_REGEX.test(url) || X_REGEX.test(url)
}

export const isAmazonURL = (url: string) => {
  const AMAZON_REGEX = /amazon\.[a-z]{2,}/gi
  return AMAZON_REGEX.test(url)
}

export const isWikipedia = (url: string) => {
  const WIKI_REGEX = /wikipedia\.org\/wiki\//g
  return WIKI_REGEX.test(url)
}
