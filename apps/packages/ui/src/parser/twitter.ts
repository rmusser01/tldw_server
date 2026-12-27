import * as cheerio from "cheerio"

export { isTweet, isTwitterProfile, isTwitterTimeline } from "./url-predicates"

export const parseTwitterTimeline = (html: string) => {
  const $ = cheerio.load(html)
  const postElements = $("[data-testid=tweetText]")
  const authorElements = $("[data-testid=User-Name]")

  const posts = postElements
    .map((index, element) => {
      const post = $(element).text()
      const author = $(authorElements[index]).text()
      return {
        author,
        post
      }
    })
    .get()

  return posts
    .map((post) => {
      return `## Author: ${post.author}\n\n${post.post}\n\n---\n\n`
    })
    .filter((value, index, self) => self.indexOf(value) === index)
    .join("\n")
}

export const parseTweet = (html: string) => {
  const $ = cheerio.load(html)
  const postElements = $("[data-testid=tweetText]")
  const authorElements = $("[data-testid=User-Name]")

  const posts = postElements
    .map((index, element) => {
      const post = $(element).text()
      const author = $(authorElements[index]).text()
      return {
        author,
        post,
        isReply: index !== 0
      }
    })
    .get()

  return posts
    .map((post) => {
      return `##Author: ${post.author}\n\n${post.isReply ? "Reply:" : "Post:"} ${post.post}\n\n---\n\n`
    })
    .join("\n")
}

export const parseTweetProfile = (html: string) => {
  const $ = cheerio.load(html)

  const profileName = $("[data-testid=UserProfileHeader_Items]")
    .find("h1")
    .text()
  const profileBio = $("[data-testid=UserProfileHeader_Items]").find("p").text()
  const profileLocation = $("[data-testid=UserProfileHeader_Items]")
    .find("span")
    .text()
  const profileJoinDate = $("[data-testid=UserProfileHeader_Items]")
    .find("span")
    .text()
  const profileFollowers = $(
    "[data-testid=UserProfileHeader_Items] span"
  ).text()
  const profileFollowing = $(
    "[data-testid=UserProfileHeader_Items] span"
  ).text()

  const postElements = $("[data-testid=tweetText]")
  const authorElements = $("[data-testid=User-Name]")

  const posts = postElements
    .map((index, element) => {
      const post = $(element).text()
      const author = $(authorElements[index]).text()
      return {
        author,
        post
      }
    })
    .get()

  return `## Profile: ${profileName}\n\nBio: ${profileBio}\n\nLocation: ${profileLocation}\n\nJoin Date: ${profileJoinDate}\n\nFollowers: ${profileFollowers}\n\nFollowing: ${profileFollowing}\n\nPosts: ${posts.map((post) => `Author: ${post.author}\n\nPost: ${post.post}\n\n---\n\n`).join("\n")}`
}
