import { describe, expect, it } from "vitest"
import { buildOpmlPreflightSummary } from "../opml-preflight"

describe("opml preflight", () => {
  it("classifies ready, duplicate and invalid entries", () => {
    const opml = `
      <opml version="1.0">
        <body>
          <outline text="Tech" xmlUrl="https://example.com/tech.xml" />
          <outline text="Tech Duplicate" xmlUrl="https://example.com/tech.xml" />
          <outline text="Broken" xmlUrl="not-a-url" />
          <outline text="Missing URL" />
        </body>
      </opml>
    `

    const summary = buildOpmlPreflightSummary(opml, {
      existingUrls: ["https://existing.com/feed.xml"]
    })

    expect(summary.total).toBe(4)
    expect(summary.ready).toBe(1)
    expect(summary.duplicateFile).toBe(1)
    expect(summary.invalidUrl).toBe(1)
    expect(summary.missingUrl).toBe(1)
    expect(summary.duplicateExisting).toBe(0)
    expect(summary.parseError).toBe(false)
  })

  it("flags duplicates against existing feeds", () => {
    const opml = `
      <opml version="1.0">
        <body>
          <outline text="Existing" xmlUrl="https://existing.com/feed.xml" />
          <outline text="Fresh" xmlUrl="https://new.com/feed.xml" />
        </body>
      </opml>
    `

    const summary = buildOpmlPreflightSummary(opml, {
      existingUrls: ["https://existing.com/feed.xml"]
    })

    expect(summary.ready).toBe(1)
    expect(summary.duplicateExisting).toBe(1)
  })

  it("reports parse error when no OPML outlines are present", () => {
    const summary = buildOpmlPreflightSummary("<not-opml />")
    expect(summary.total).toBe(0)
    expect(summary.parseError).toBe(true)
  })

  it("recognizes nested category outlines as folders rather than missing_url errors", () => {
    const opml = `
      <opml version="2.0">
        <body>
          <outline text="Security" title="Security">
            <outline text="Krebs on Security" xmlUrl="https://krebsonsecurity.com/feed/" />
            <outline text="BleepingComputer" xmlUrl="https://www.bleepingcomputer.com/feed/" />
          </outline>
          <outline text="AI &amp; ML">
            <outline text="OpenAI Blog" xmlUrl="https://openai.com/blog/rss.xml" />
          </outline>
        </body>
      </opml>
    `

    const summary = buildOpmlPreflightSummary(opml)

    expect(summary.parseError).toBe(false)
    expect(summary.missingUrl).toBe(0)
    expect(summary.total).toBe(3)
    expect(summary.ready).toBe(3)
    expect(summary.folderCount).toBe(2)
    expect(summary.folders).toEqual(["Security", "AI & ML"])
    expect(summary.items.map((item) => item.folder)).toEqual(["Security", "Security", "AI & ML"])
  })

  it("recovers gracefully when OPML contains unescaped ampersands", () => {
    const opml = `
      <opml version="2.0">
        <body>
          <outline text="News & Media">
            <outline text="R&D Weekly" xmlUrl="https://example.com/rss?a=1&b=2" />
          </outline>
        </body>
      </opml>
    `

    const summary = buildOpmlPreflightSummary(opml)

    expect(summary.parseError).toBe(false)
    expect(summary.missingUrl).toBe(0)
    expect(summary.ready).toBe(1)
    expect(summary.folderCount).toBe(1)
    expect(summary.folders).toEqual(["News & Media"])
  })
})
