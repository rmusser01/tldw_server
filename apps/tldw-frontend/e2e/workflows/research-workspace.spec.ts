/**
 * Research Workspace Workflow E2E Tests
 *
 * Dedicated interaction coverage for /research-workspace beyond smoke checks.
 */
import { test, expect, assertNoCriticalErrors } from "../utils/fixtures"
import { seedAuth } from "../utils/helpers"
import { ResearchWorkspacePage } from "../utils/page-objects"
import type { Locator, Page } from "@playwright/test"
import servicePromptFixture from "../../../packages/ui/src/utils/__fixtures__/service-prompt-rendering.json"

const DESKTOP_VIEWPORT = { width: 1440, height: 900 }
const SUMMARY_TEST_MODEL = "gpt-4o-mini"
const SUMMARY_SOURCE_TEXT =
  "Workspace studio source content that should keep generation busy until the test releases it."

const seedClaimLedgerTable = async (page: Page) => {
  await page.evaluate(() => {
    const store = (window as unknown as {
      __tldw_useWorkspaceStore: { setState(state: Record<string, unknown>): void }
    }).__tldw_useWorkspaceStore
    const rows = Array.from({ length: 12 }, (_, i) => String(i + 1))
    store.setState({
      generatedArtifacts: [{
        id: "ledger-study", type: "data_table", title: "Study outputs",
        status: "completed", createdAt: new Date(), ownerScope: "user",
        content: ["| Output |", "| --- |", ...rows.map(n => "| " + n + " |")].join("\n"),
        data: { claimVerification: {
          verdict: "grounded",
          report: { claims: rows.map(n => ({
            claim_id: "c" + n, claim_text: "Output: " + n, status: "verified"
          })) },
          unitResults: rows.map(n => ({ unit_id: "data_table:row:" + n, claim_ids: ["c" + n] }))
        } }
      }]
    })
  })
}

const createDeferred = () => {
  let resolve!: () => void
  const promise = new Promise<void>((resolver) => {
    resolve = resolver
  })
  return { promise, resolve }
}

const setWorkspaceSelectedModel = async (page: Parameters<typeof seedAuth>[0]) => {
  await page.evaluate((modelId) => {
    const store = (window as { __tldw_useStoreMessageOption?: unknown })
      .__tldw_useStoreMessageOption as
        | {
            setState?: (nextState: Record<string, unknown>) => void
          }
        | undefined
    if (!store?.setState) {
      throw new Error("Message option store is unavailable on window")
    }
    store.setState({ selectedModel: modelId })
  }, SUMMARY_TEST_MODEL)
}

const locatorContainsFocus = async (locator: Locator): Promise<boolean> =>
  (await locator.count()) > 0
    ? locator
        .evaluate((element) => {
          const active = document.activeElement
          const activeIsDocumentRoot =
            active === document.body || active === document.documentElement
          const activeIsCheckboxWrapper =
            active instanceof HTMLElement &&
            active.matches("label, .ant-checkbox-wrapper, [role='checkbox']")
          return (
            active === element ||
            (active instanceof Node && element.contains(active)) ||
            (active instanceof HTMLElement &&
              !activeIsDocumentRoot &&
              activeIsCheckboxWrapper &&
              active.contains(element))
          )
        })
        .catch(() => false)
    : false

const describeActiveElement = async (page: Page): Promise<string> =>
  page.evaluate(() => {
    const active = document.activeElement as HTMLElement | null
    if (!active) return "none"
    const label = active.getAttribute("aria-label")
    const role = active.getAttribute("role")
    const testId = active.getAttribute("data-testid")
    const text = active.textContent?.replace(/\s+/g, " ").trim().slice(0, 80)
    return [
      active.tagName.toLowerCase(),
      role ? `role=${role}` : null,
      label ? `aria-label=${label}` : null,
      testId ? `data-testid=${testId}` : null,
      text ? `text=${text}` : null
    ]
      .filter(Boolean)
      .join(" ")
  })

const pressTabUntilFocused = async (
  page: Page,
  locator: Locator,
  maxTabs = 40
): Promise<void> => {
  for (let attempt = 0; attempt < maxTabs; attempt += 1) {
    if (await locatorContainsFocus(locator)) {
      return
    }
    await page.keyboard.press("Tab")
  }

  throw new Error(
    `Expected keyboard focus to reach target after ${maxTabs} Tab presses; active=${await describeActiveElement(
      page
    )}`
  )
}

test.describe("Research Workspace Workflow", () => {
  test.beforeEach(async ({ page }) => {
    await seedAuth(page)
    await page.setViewportSize(DESKTOP_VIEWPORT)

    await page.route("**/api/v1/llm/models/metadata**", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ models: [] })
      })
    })

    const ragPrompts = (["chat.rag.answer", "chat.rag.question_rewrite"] as const).map((id) => {
      const parts = servicePromptFixture.defaults[id]
      const variables = id === "chat.rag.answer" ? ["context", "question"] : ["chat_history", "question"]
      return {
        id, label: id, description: id, affected_workflows: [],
        parts: [{ key: "template", label: "Template", mode: "template", required_variables: variables }],
        default_parts: parts, effective_parts: parts, saved_parts: null, source: "packaged", revision: null
      }
    })
    await page.route("**/api/v1/service-prompts", (route) => route.fulfill({ json: ragPrompts }))
    for (const prompt of ragPrompts) {
      await page.route(`**/api/v1/service-prompts/${prompt.id}`, (route) => route.fulfill({ json: prompt }))
    }

    await page.route("**/api/v1/chat/commands**", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ commands: [] })
      })
    })

    const chatId = "workspace-grounded-chat"
    let chat: Record<string, unknown> | null = null
    const messages: Record<string, unknown>[] = []
    await page.route("**/api/v1/chats**", async (route) => {
      const request = route.request()
      const path = new URL(request.url()).pathname.replace(/\/$/, "")
      if (path === "/api/v1/chats" && request.method() === "POST") {
        chat = { ...request.postDataJSON(), id: chatId, version: 1, created_at: new Date().toISOString() }
        await route.fulfill({ json: chat })
      } else if (path === `/api/v1/chats/${chatId}`) {
        await route.fulfill({ json: chat })
      } else if (path.endsWith("/settings")) {
        await route.fulfill({ json: { chat_id: chatId, settings: {}, version: 1 } })
      } else if (path.endsWith("/messages") && request.method() === "POST") {
        const message = { ...request.postDataJSON(), chat_id: chatId, id: `message-${messages.length + 1}`, version: 1 }
        messages.push(message)
        await route.fulfill({ json: message })
      } else if (path.endsWith("/messages")) {
        await route.fulfill({ json: { items: messages, total: messages.length } })
      } else {
        await route.fulfill({ json: { items: chat ? [chat] : [], total: chat ? 1 : 0 } })
      }
    })

    await page.route("**/api/v1/chat/conversations**", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ items: [], total: 0 })
      })
    })

    await page.route("**/api/v1/chat/conversations/**", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({ items: [], total: 0 })
      })
    })

    await page.route(/\/api\/v1\/workspaces\/[^/]+(?:\/.*)?$/i, async (route) => {
      const request = route.request()
      const url = new URL(request.url())
      const workspaceId = decodeURIComponent(
        url.pathname.match(/\/api\/v1\/workspaces\/([^/]+)/i)?.[1] || "workspace-e2e"
      )
      const method = request.method().toUpperCase()
      const path = url.pathname

      if (path.endsWith("/context")) {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({
            workspace_id: workspaceId,
            sources: {
              items: [],
              summary: {
                total: 0,
                selected: 0,
                queryable: 0,
                partially_queryable: 0,
                processing: 0,
                failed: 0,
                missing: 0
              }
            },
            capabilities: {
              workspace_id: workspaceId,
              capabilities: {}
            },
            partial_errors: []
          })
        })
        return
      }

      if (path.endsWith("/sources/status")) {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({
            workspace_id: workspaceId,
            sources: [],
            summary: {
              total: 0,
              selected: 0,
              queryable: 0,
              partially_queryable: 0,
              processing: 0,
              failed: 0,
              missing: 0
            }
          })
        })
        return
      }

      if (path.endsWith("/capabilities")) {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({
            workspace_id: workspaceId,
            capabilities: {}
          })
        })
        return
      }

      if (method === "GET" && path.endsWith("/source-views")) {
        await route.fulfill({ json: { items: [] } })
        return
      }

      if (path.endsWith("/sources")) {
        if (method === "GET") {
          await route.fulfill({
            status: 200,
            contentType: "application/json",
            body: JSON.stringify([])
          })
          return
        }

        const body = request.postDataJSON() as
          | {
              source_id?: string
              media_id?: number
              title?: string
              selected?: boolean
            }
          | undefined
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({
            id: body?.source_id || `source-${body?.media_id || "mock"}`,
            workspace_id: workspaceId,
            media_id: body?.media_id || null,
            title: body?.title || "Mock source",
            selected: Boolean(body?.selected),
            state: "queryable",
            readiness: {
              metadata_ready: true,
              text_extracted: true,
              fts_ready: true,
              vector_ready: true,
              citation_ready: true,
              summary_ready: true,
              tool_accessible: true
            }
          })
        })
        return
      }

      if (path.endsWith("/sources/selection")) {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({ workspace_id: workspaceId, selected_source_ids: [] })
        })
        return
      }

      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          id: workspaceId,
          workspace_id: workspaceId,
          name: "Workspace E2E"
        })
      })
    })
  })

  for (const [layout, viewport] of [
    ["desktop", DESKTOP_VIEWPORT],
    ["mobile", { width: 360, height: 800 }]
  ] as const) {
    test(`reviews a saved claim ledger, rechecks and retires stale evidence on ${layout}`, async ({
      authedPage: page
    }) => {
      test.setTimeout(180_000)
      await page.setViewportSize(viewport)
      page.setDefaultTimeout(30_000)
      const root = "/api/v1/workspaces/ledger-e2e"
      const ledgerPath = root + "/artifacts/native-table/ledger"
      const version = "native-table:v1"
      const ledgerId = "10000000-0000-4000-8000-000000000001"
      const run = "20000000-0000-4000-8000-000000000001"
      const occurrence = "30000000-0000-4000-8000-000000000001"
      const time = "2026-12-17T19:00:00Z"
      let revision = 0
      let operation = ""
      let stale = false
      let polls = 0
      let decisions = 0
      const head = () => ({
        artifact_version_id: version, ledger_id: ledgerId, revision, run_id: revision ? run : null
      })
      await page.route("**/api/v1/notes/search/**", route => route.fulfill({ json: { notes: [] } }))
      await page.route("**/api/v1/workspaces/ledger-e2e**", async route => {
        const request = route.request()
        const { pathname, searchParams } = new URL(request.url())
        const respond = (json: unknown, status = 200) => route.fulfill({ json, status })
        if (pathname === root) return respond({
          id: "ledger-e2e", name: "Ledger E2E", workspace_profile: "research",
          study_materials_policy: "workspace", version: 1, created_at: time
        })
        if (pathname === root + "/sources") return respond([{
          workspace_id: "ledger-e2e", id: "study", title: "Field notes", source_type: "text",
          media_id: 42, selected: true, added_at: time
        }])
        if (pathname === root + "/notes") return respond([])
        if (pathname === root + "/artifacts") return respond([{
          workspace_id: "ledger-e2e", id: "native-table", artifact_version_id: version,
          artifact_type: "data_table", version: 1, status: "completed", owner_scope: "user",
          review_state: "draft", title: "Measured outputs", content_type: "text/markdown",
          content: "| Output |\n| --- |\n| 13% |", created_at: time
        }])
        if (!pathname.startsWith(ledgerPath)) return route.fallback()
        if (request.method() === "POST") {
          const body = request.postDataJSON()
          expect(body.artifact_version_id).toBe(version)
          if (pathname === ledgerPath) return respond(head())
          expect(body.expected_ledger_revision).toBe(revision)
          expect(body.ledger_id).toBe(ledgerId)
          expect(body.run_id).toBe(head().run_id)
          expect(body.operation_id).toMatch(/^[0-9a-f-]{36}$/)
          if (pathname === ledgerPath + "/rechecks") {
            expect(body.scope).toBe("full")
            operation = body.operation_id
            return respond({ state: "queued", operation_id: operation, job_uuid: operation, run_id: null }, 202)
          }
          expect(pathname).toBe(ledgerPath + "/" + occurrence + "/decisions")
          expect(body.action).toBe("approve")
          expect(body.expected_review_version).toBe(0)
          decisions++
          revision++
          return respond({ ...head(), event_id: body.operation_id })
        }
        if (pathname === ledgerPath + "/rechecks/" + operation && operation) {
          expect(searchParams.get("ledger_id")).toBe(ledgerId)
          if (++polls > 1) revision = 1
          return respond({ operation_id: operation, job_uuid: operation, run_id: head().run_id,
            state: revision ? "installed" : "awaiting_installation" })
        }
        if (pathname === ledgerPath + "/worksheet") {
          const format = searchParams.get("format")!
          expect(Object.fromEntries(searchParams)).toEqual({
            ledger_id: ledgerId, run_id: run, artifact_version_id: version,
            expected_ledger_revision: String(revision), format
          })
          const files = {
            json: ["application/json", JSON.stringify({ run_id: run, worksheet_status: "reviewed" })],
            csv: ["text/csv", "run_id,worksheet_status\r\n" + run + ",reviewed\r\n"],
            md: ["text/markdown", "# Private worksheet\n\n" + run]
          }
          const [contentType, body] = files[format as keyof typeof files]
          return route.fulfill({ contentType, body })
        }
        if (pathname === ledgerPath + "/" + occurrence + "/history") {
          expect(searchParams.get("ledger_id")).toBe(ledgerId)
          expect(searchParams.get("run_id")).toBe(run)
          expect(searchParams.get("artifact_version_id")).toBe(version)
          return respond({ events: [{
            event_id: occurrence, action: "approve", reason: "Checked in field notes",
            review_version: 1, decided_at: time, actor: "1"
          }] })
        }
        expect(pathname).toBe(ledgerPath)
        expect(searchParams.get("artifact_version_id")).toBe(version)
        if (!revision) return respond({ state: "uninitialized", artifact_version_id: version, occurrences: [] })
        if (stale) return respond({ ...head(), state: "stale", occurrences: [] })
        return respond({ ...head(), state: "current", expected_units: 1, checked_units: 1, occurrences: [{
          occurrence_id: occurrence, unit_key: "data_table:row:1", unit_ordinal: 1,
          machine_status: "verified", checked_at: time, review_version: decisions,
          action: decisions ? "approve" : "pending", issues: [],
          evidence: [{ source_id: "study", snippet: "Observed output was 13%", start: 0, end: 23 }]
        }] })
      })

      await page.goto("/research-workspace?workspace=ledger-e2e")
      const workspace = new ResearchWorkspacePage(page)
      await workspace.waitForReady()
      if (layout === "mobile") {
        const studio = page.getByRole("tab", { name: /^Studio(?: \d+)?$/ })
        await studio.click()
        await expect(studio).toHaveAttribute("aria-selected", "true")
      }
      const card = workspace.getStudioArtifactCards().filter({ hasText: "Measured outputs" })
      await card.getByRole("button", { name: "View", exact: true }).click()
      await page.locator("summary").filter({ hasText: /claims verification/i }).click()
      const ledger = page.getByRole("region", { name: "Claim Ledger" })
      await expect(ledger.getByText("Recheck this saved table to start reviewing.")).toBeVisible()
      expect(operation).toBe("")
      await ledger.getByRole("button", { name: "Recheck table" }).click()
      await ledger.getByRole("button", { name: "Start recheck" }).click()
      await expect(ledger.getByText("Observed output was 13%")).toBeVisible()
      expect(polls).toBe(2)
      await expect.poll(() => ledger.evaluate(el => {
        const { left, right } = el.getBoundingClientRect()
        return left >= -1 && right <= window.innerWidth + 1 && el.scrollWidth <= el.clientWidth + 1
      })).toBe(true)
      await ledger.getByRole("button", { name: "Approve", exact: true }).click()
      await expect(ledger.getByText("Approved", { exact: true })).toBeVisible()
      await expect(ledger.getByRole("listitem").getByText("Supported", { exact: true })).toBeVisible()
      expect(decisions).toBe(1)
      for (const [label, ext] of [["JSON", "json"], ["CSV", "csv"], ["Markdown", "md"]]) {
        const button = ledger.getByRole("button", { name: `Download ${label} worksheet` })
        await expect(button).toBeEnabled()
        const [file] = await Promise.all([page.waitForEvent("download"), button.click()])
        expect(file.suggestedFilename()).toBe("claim-worksheet." + ext)
        const stream = await file.createReadStream()
        let text = ""
        for await (const chunk of stream) text += chunk.toString()
        expect(text).toContain(run)
        expect(text).not.toContain("Checked in field notes")
      }
      await ledger.getByRole("button", { name: "Review history", exact: true }).click()
      await expect(ledger.getByText("Checked in field notes")).toBeVisible()
      stale = true
      await ledger.getByRole("button", { name: "Refresh ledger" }).click()
      await expect(ledger.getByText(/Evidence changed or is unavailable/)).toBeVisible()
      await expect(ledger.getByText("Observed output was 13%")).toHaveCount(0)
      await expect(ledger.getByText("Checked in field notes")).toHaveCount(0)
      await expect(ledger.getByRole("button", { name: /Download .* worksheet/ })).toHaveCount(0)
      await expect(ledger.getByRole("button", { name: "Reopen" })).toHaveCount(0)
      await expect(ledger.getByRole("button", { name: "Recheck table" })).toBeEnabled()
    })

    test(`inspects the saved claim ledger and locates a row after filtering on ${layout}`, async ({
      authedPage: page
    }) => {
      test.setTimeout(180_000)
      await page.setViewportSize(viewport)
      const workspace = new ResearchWorkspacePage(page)
      await workspace.goto()
      await workspace.waitForReady()
      if (layout === "mobile") {
        const studioTab = page.getByRole("tab", { name: "Studio", exact: true })
        await studioTab.click()
        await expect(studioTab).toHaveAttribute("aria-selected", "true")
      }
      await expect(workspace.studioPanel).toBeVisible()
      await seedClaimLedgerTable(page)
      const card = workspace.getStudioArtifactCards().filter({ hasText: "Study outputs" })
      await card.getByRole("button", { name: "View", exact: true }).click()

      const filter = page.getByLabel("Filter table rows")
      const target = page.locator('tr[data-row-key="12"]')
      await filter.fill("7")
      await expect(page.locator('tr[data-row-key="7"]')).toBeVisible()
      await expect(target).toBeHidden()
      await page.locator("summary").filter({ hasText: /claims verification/i }).click()
      const ledger = page.getByRole("region", { name: "Claim Ledger" })
      await expect(ledger).toContainText("12 of 12 rows checked")
      await ledger.getByRole("searchbox").fill("Output: 12")
      await expect(ledger).toContainText("1 of 12 entries")
      await expect(ledger).toContainText("12 of 12 rows checked")
      await expect.poll(() => ledger.evaluate(el => {
        const { left, right } = el.getBoundingClientRect()
        return left >= -1 && right <= window.innerWidth + 1 && el.scrollWidth <= el.clientWidth + 1
      })).toBe(true)

      await ledger.getByRole("button", { name: "Row 12", exact: true }).press("Enter")
      await expect(filter).toHaveValue("")
      await expect(target).toBeFocused()
      await expect(target).toBeInViewport()
    })
  }

  test("loads research workspace and renders core panes", async ({
    authedPage,
    diagnostics
  }) => {
    const workspacePage = new ResearchWorkspacePage(authedPage)
    await workspacePage.goto()
    await workspacePage.waitForReady()

    await expect(workspacePage.headerTitle).toBeVisible()
    await expect(workspacePage.sourcesPanel).toBeVisible()
    await expect(workspacePage.chatPanel).toBeVisible()
    await expect(workspacePage.studioPanel).toBeVisible()

    await assertNoCriticalErrors(diagnostics)
  })

  test("opens and closes workspace search modal with keyboard shortcut", async ({
    authedPage,
    diagnostics
  }) => {
    const workspacePage = new ResearchWorkspacePage(authedPage)
    await workspacePage.goto()
    await workspacePage.waitForReady()

    await workspacePage.openGlobalSearchWithShortcut()
    await expect(
      workspacePage.globalSearchModal.getByPlaceholder(
        /search sources, chat, and notes/i
      )
    ).toBeVisible()

    await workspacePage.closeGlobalSearchWithEscape()

    await assertNoCriticalErrors(diagnostics)
  })

  test("collapses and restores sources + studio panes", async ({
    authedPage,
    diagnostics
  }) => {
    const workspacePage = new ResearchWorkspacePage(authedPage)
    await workspacePage.goto()
    await workspacePage.waitForReady()

    await workspacePage.hideSourcesPane()
    await expect(workspacePage.restoreSourcesButton).toBeVisible()
    await workspacePage.showSourcesPane()
    await workspacePage.hideStudioPane()
    await expect(workspacePage.restoreStudioButton).toBeVisible()
    await workspacePage.showStudioPane()

    await assertNoCriticalErrors(diagnostics)
  })

  test("keeps the chat composer visible on first load", async ({
    authedPage,
    diagnostics
  }) => {
    const workspacePage = new ResearchWorkspacePage(authedPage)
    await workspacePage.goto()
    await workspacePage.waitForReady()

    await workspacePage.expectComposerVisibleWithoutPageScroll()

    await assertNoCriticalErrors(diagnostics)
  })

  test("opens and dismisses add-sources modal from sources pane", async ({
    authedPage,
    diagnostics
  }) => {
    const workspacePage = new ResearchWorkspacePage(authedPage)
    await workspacePage.goto()
    await workspacePage.waitForReady()

    await workspacePage.openAddSourcesModal()
    await workspacePage.closeAddSourcesModal()

    await assertNoCriticalErrors(diagnostics)
  })

  test("preserves advanced source filters and temporary sort across sources pane remounts", async ({
    authedPage,
    diagnostics
  }) => {
    const workspacePage = new ResearchWorkspacePage(authedPage)
    await workspacePage.goto()
    await workspacePage.waitForReady()

    await workspacePage.seedSources([
      {
        mediaId: 8_833_001,
        title: "Zulu Ready",
        type: "pdf",
        status: "ready"
      },
      {
        mediaId: 8_833_002,
        title: "Alpha Error",
        type: "website",
        status: "error"
      },
      {
        mediaId: 8_833_003,
        title: "Bravo Ready",
        type: "document",
        status: "ready"
      }
    ])

    await expect
      .poll(async () => (await workspacePage.getSourceIds()).length, {
        timeout: 10_000
      })
      .toBe(3)

    const getRenderedSourceTitles = async (): Promise<string[]> =>
      workspacePage.sourcesPanel
        .getByTestId(/^preview-source-/)
        .evaluateAll((entries) => entries.map((entry) => entry.getAttribute("aria-label") ?? ""))

    const organizer = workspacePage.sourcesPanel.getByRole("button", { name: "Organize sources" })
    await organizer.click()
    await workspacePage.sourcesPanel
      .getByRole("button", { name: "Advanced" })
      .click()
    await workspacePage.sourcesPanel
      .getByRole("checkbox", { name: "Status Ready" })
      .click()
    await workspacePage.sourcesPanel
      .getByRole("combobox", { name: "Sort by" })
      .selectOption("name_asc")

    await expect
      .poll(async () => await getRenderedSourceTitles(), { timeout: 10_000 })
      .toEqual(["Bravo Ready", "Zulu Ready"])
    await workspacePage.sourcesPanel
      .getByRole("button", { name: "Advanced" })
      .click()
    await expect(
      workspacePage.sourcesPanel.getByText("Status=Ready · Sort: Name (A-Z)")
    ).toBeVisible()

    await organizer.click()
    await workspacePage.hideSourcesPane()
    await workspacePage.showSourcesPane()

    await expect(workspacePage.sourcesPanel.getByRole("status")).toContainText("Status=Ready · Sort: Name (A-Z)")
    await organizer.click()
    await workspacePage.sourcesPanel
      .getByRole("button", { name: "Advanced" })
      .click()
    await expect(
      workspacePage.sourcesPanel.getByRole("checkbox", { name: "Status Ready" })
    ).toBeChecked()
    await expect(
      workspacePage.sourcesPanel.getByRole("combobox", { name: "Sort by" })
    ).toHaveValue("name_asc")
    await expect
      .poll(async () => await getRenderedSourceTitles(), { timeout: 10_000 })
      .toEqual(["Bravo Ready", "Zulu Ready"])

    await assertNoCriticalErrors(diagnostics)
  })

  test("adds a source through the URL tab and shows processing state in the sources pane", async ({
    authedPage,
    diagnostics
  }) => {
    const addedSource = {
      mediaId: 8_811_001,
      title: "Workspace URL Ingested Source",
      url: "https://example.com/workspace-url-ingested",
      mediaType: "website"
    }
    const keywordUpdates: Array<{
      keywords?: string[]
      mode?: string
    }> = []

    await authedPage.route("**/api/v1/media/add", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          results: [
            {
              media_id: addedSource.mediaId,
              title: addedSource.title,
              url: addedSource.url,
              media_type: addedSource.mediaType
            }
          ]
        })
      })
    })

    await authedPage.route("**/api/v1/media/*/keywords", async (route) => {
      keywordUpdates.push(route.request().postDataJSON() as { keywords?: string[]; mode?: string })
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          media_id: addedSource.mediaId,
          keywords: keywordUpdates.at(-1)?.keywords || []
        })
      })
    })

    const workspacePage = new ResearchWorkspacePage(authedPage)
    await workspacePage.goto()
    await workspacePage.waitForReady()

    await workspacePage.openAddSourcesModal()
    await workspacePage.addSourceModal.getByRole("tab", { name: /^url$/i }).click()
    await workspacePage.addSourceModal
      .getByPlaceholder("https://example.com/article or YouTube URL")
      .fill(addedSource.url)
    await workspacePage.addSourceModal.getByRole("button", { name: /^add url$/i }).click()

    await expect(workspacePage.addSourceModal).toBeHidden({ timeout: 10_000 })

    const sourceRow = workspacePage.sourcesPanel
      .locator("[data-source-id]", { hasText: addedSource.title })
      .first()
    await expect(sourceRow).toBeVisible()
    await expect(
      sourceRow.locator("span").filter({ hasText: /^processing$/i }).first()
    ).toBeVisible()
    await expect(sourceRow.locator('input[type="checkbox"]')).toBeDisabled()
    await expect
      .poll(() => keywordUpdates.length, { timeout: 10_000 })
      .toBeGreaterThanOrEqual(1)
    await expect
      .poll(() => keywordUpdates[0]?.mode || null, { timeout: 10_000 })
      .toBe("add")
    expect(keywordUpdates[0]?.keywords?.[0]).toMatch(/^workspace:/)

    await assertNoCriticalErrors(diagnostics)
  })

  test("adds a ready source from My Media and allows selecting it without store seeding", async ({
    authedPage,
    diagnostics
  }) => {
    const librarySource = {
      mediaId: 8_822_002,
      title: "Workspace Library Source",
      type: "pdf",
      url: "https://example.com/workspace-library-source.pdf"
    }
    const keywordUpdates: Array<{
      keywords?: string[]
      mode?: string
    }> = []

    await authedPage.route("**/api/v1/media?*", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          media: [
            {
              id: librarySource.mediaId,
              title: librarySource.title,
              type: librarySource.type,
              url: librarySource.url
            }
          ],
          total_count: 1
        })
      })
    })

    await authedPage.route("**/api/v1/media/*/keywords", async (route) => {
      keywordUpdates.push(route.request().postDataJSON() as { keywords?: string[]; mode?: string })
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          media_id: librarySource.mediaId,
          keywords: keywordUpdates.at(-1)?.keywords || []
        })
      })
    })

    const workspacePage = new ResearchWorkspacePage(authedPage)
    await workspacePage.goto()
    await workspacePage.waitForReady()

    await workspacePage.openAddSourcesModal()
    await workspacePage.addSourceModal.getByRole("tab", { name: /my media/i }).click()
    await expect(
      workspacePage.addSourceModal.getByText(librarySource.title)
    ).toBeVisible()

    await workspacePage.addSourceModal.getByText(librarySource.title).click()
    await workspacePage.addSourceModal
      .getByRole("button", { name: /^add 1 selected$/i })
      .click()

    await expect(workspacePage.addSourceModal).toBeHidden({ timeout: 10_000 })

    const sourceRow = workspacePage.sourcesPanel
      .locator("[data-source-id]", { hasText: librarySource.title })
      .first()
    await expect(sourceRow).toBeVisible()

    const sourceId = await sourceRow.getAttribute("data-source-id")
    expect(sourceId).toBeTruthy()

    await workspacePage.selectSourceById(sourceId!)
    await workspacePage.expectSourceSelected(sourceId!)
    await expect(workspacePage.sourcesPanel.getByRole("status")).toHaveText("1 selected")
    const sourceTitle = sourceRow.getByRole("button", { name: librarySource.title })
    await sourceTitle.press("Enter")
    const preview = authedPage.getByRole("dialog", { name: "Source preview and annotations" })
    await expect(preview).toBeVisible()
    await expect(preview.getByRole("button", { name: "Remove", exact: true })).toBeVisible()
    await authedPage.keyboard.press("Escape")
    await expect(preview).toBeHidden()
    await expect(sourceTitle).toBeFocused()
    await expect
      .poll(() => keywordUpdates[0]?.mode || null, { timeout: 10_000 })
      .toBe("add")
    expect(keywordUpdates[0]?.keywords?.[0]).toMatch(/^workspace:/)

    await assertNoCriticalErrors(diagnostics)
  })

  test("submits grounded chat for selected sources and reopens the matching assistant turn from workspace search", async ({
    authedPage,
    diagnostics
  }) => {
    const sourceMediaId = 8_844_003
    const userQuestion = "What does the grounded workspace source say about evidence handling?"
    const answerSearchToken = "workspace-chat-search-token"
    const groundedAnswer = `Grounded answer for ${answerSearchToken}`
    const ragRequests: Array<Record<string, unknown>> = []
    const chatCompletionRequests: Array<Record<string, unknown>> = []
    const streamChunk = (text: string) =>
      `data: ${JSON.stringify({ choices: [{ delta: { content: text } }] })}\n\n`

    await authedPage.route("**/api/v1/rag/search/stream", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "text/plain",
        body: ""
      })
    })

    await authedPage.route("**/api/v1/rag/search", async (route) => {
      ragRequests.push((route.request().postDataJSON() as Record<string, unknown>) || {})
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          results: [
            {
              id: "workspace-grounded-source-1",
              content: "A source excerpt about handling evidence carefully and citing your sources.",
              metadata: {
                title: "Workspace Grounded Source",
                source: "Workspace Grounded Source",
                source_type: "media_db",
                media_id: sourceMediaId,
                url: "https://example.com/workspace-grounded-source"
              },
              score: 0.93
            }
          ],
          generated_answer: groundedAnswer,
          answer: groundedAnswer,
          citations: [
            {
              source: "Workspace Grounded Source",
              media_id: sourceMediaId
            }
          ]
        })
      })
    })

    await authedPage.route("**/api/v1/chat/completions", async (route) => {
      chatCompletionRequests.push(
        (route.request().postDataJSON() as Record<string, unknown>) || {}
      )
      const midpoint = Math.max(1, Math.floor(groundedAnswer.length / 2))
      await route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        headers: {
          "Cache-Control": "no-cache",
          Connection: "keep-alive"
        },
        body:
          streamChunk(groundedAnswer.slice(0, midpoint)) +
          streamChunk(groundedAnswer.slice(midpoint)) +
          "data: [DONE]\n\n"
      })
    })

    const workspacePage = new ResearchWorkspacePage(authedPage)
    await workspacePage.goto()
    await workspacePage.waitForReady()
    await setWorkspaceSelectedModel(authedPage)

    await workspacePage.seedSources([
      {
        mediaId: sourceMediaId,
        title: "Workspace Grounded Source",
        type: "document",
        status: "ready"
      }
    ])

    await expect
      .poll(async () => (await workspacePage.getSourceIds()).length, {
        timeout: 10_000
      })
      .toBe(1)

    const [sourceId] = await workspacePage.getSourceIds()
    await workspacePage.selectSourceById(sourceId)
    await workspacePage.expectSourceSelected(sourceId)
    await expect(
      workspacePage.chatPanel.getByText("1 source selected", { exact: true })
    ).toBeVisible()

    const chatInput = workspacePage.chatPanel.getByPlaceholder(/ask about your sources/i)
    await chatInput.fill(userQuestion)
    await chatInput.press("Enter")

    await expect
      .poll(() => ragRequests.length, { timeout: 10_000 })
      .toBe(1)
    expect(ragRequests[0]?.query).toBe(userQuestion)
    expect(ragRequests[0]?.include_media_ids).toEqual([sourceMediaId])
    await expect
      .poll(() => chatCompletionRequests.length, { timeout: 10_000 })
      .toBe(1)
    expect(chatCompletionRequests[0]?.model).toBe(SUMMARY_TEST_MODEL)

    await expect(workspacePage.chatPanel.getByText(groundedAnswer)).toBeVisible({
      timeout: 10_000
    })
    const citationsToggle = workspacePage.chatPanel
      .getByRole("button", { name: /citations/i })
      .first()
    await expect(citationsToggle).toBeVisible()
    await citationsToggle.click()
    await expect(citationsToggle).toHaveAttribute("aria-expanded", "true")

    const assistantMessage = workspacePage.chatPanel
      .locator("[data-chat-message-id]", { hasText: groundedAnswer })
      .first()
    await expect
      .poll(async () => (await assistantMessage.getAttribute("class")) || "")
      .not.toContain("ring-2")

    await workspacePage.openGlobalSearchWithShortcut()
    await workspacePage.globalSearchInput.fill(answerSearchToken)

    const assistantResult = workspacePage.globalSearchModal
      .getByRole("button", { name: /assistant message/i })
      .first()
    await expect(assistantResult).toBeVisible()
    await assistantResult.click()

    await expect(workspacePage.globalSearchModal).toBeHidden({ timeout: 10_000 })
    await expect
      .poll(async () => (await assistantMessage.getAttribute("class")) || "", {
        timeout: 10_000
      })
      .toContain("ring-2")

    await authedPage.setViewportSize({ width: 900, height: 844 })
    const chatTab = authedPage.getByRole("tab", { name: /^Chat/i })
    await chatTab.click()
    await chatInput.fill("Follow up on this evidence.")
    await assistantMessage.locator("summary").filter({ hasText: "Workspace Grounded Source" }).click()
    const preview = authedPage.getByRole("dialog", { name: "Source preview and annotations" })
    await expect(preview).toBeVisible()
    await expect(preview.locator("blockquote")).toHaveText(
      "A source excerpt about handling evidence carefully and citing your sources."
    )
    await authedPage.keyboard.press("Escape")
    await expect(preview).toBeHidden()
    await expect(authedPage.getByRole("tab", { name: /^Sources/i })).toHaveAttribute("aria-selected", "true")
    await chatTab.click()
    await expect(chatInput).toHaveValue("Follow up on this evidence.")
    await expect(assistantMessage).toBeVisible()

    await assertNoCriticalErrors(diagnostics)
  })

  test("uses readable theme colors for chat text and its placeholder", async ({ authedPage }) => {
    const workspace = new ResearchWorkspacePage(authedPage)
    await workspace.goto()
    await workspace.waitForReady()
    const chatInput = workspace.getChatInput()
    const themeButton = authedPage.getByRole("button", { name: /Switch to (light|dark) theme/ })
    const checkColors = async () => {
      const colors = await chatInput.evaluate((input) => {
        const style = getComputedStyle(input)
        const rgb = (token: string) => `rgb(${style.getPropertyValue(token).trim().split(/\s+/).join(", ")})`
        return { text: rgb("--color-text"), placeholder: rgb("--color-text-muted") }
      })
      await expect(chatInput).toHaveCSS("color", colors.text)
      await expect.poll(() => chatInput.evaluate((input) => getComputedStyle(input, "::placeholder").color))
        .toBe(colors.placeholder)
    }
    await checkColors()
    const current = await themeButton.getAttribute("aria-label")
    await themeButton.click()
    await expect(themeButton).not.toHaveAttribute("aria-label", current!)
    await checkColors()
  })

  test("supports keyboard-only source selection and grounded chat submission", async ({
    authedPage,
    diagnostics
  }) => {
    const sourceMediaId = 8_844_903
    const sourceTitle = "Keyboard Grounded Source"
    const userQuestion = "What evidence does the keyboard-selected source provide?"
    const groundedAnswer = "Keyboard selected source evidence is cited and ready."
    const ragRequests: Array<Record<string, unknown>> = []
    const streamChunk = (text: string) =>
      `data: ${JSON.stringify({ choices: [{ delta: { content: text } }] })}\n\n`

    await authedPage.route("**/api/v1/rag/search/stream", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "text/plain",
        body: ""
      })
    })

    await authedPage.route("**/api/v1/rag/search", async (route) => {
      ragRequests.push((route.request().postDataJSON() as Record<string, unknown>) || {})
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          results: [
            {
              id: "keyboard-source-result",
              content: "Evidence from the keyboard-selected source.",
              metadata: {
                title: sourceTitle,
                source: sourceTitle,
                source_type: "media_db",
                media_id: sourceMediaId
              },
              score: 0.92
            }
          ],
          generated_answer: groundedAnswer,
          answer: groundedAnswer,
          citations: [{ source: sourceTitle, media_id: sourceMediaId }]
        })
      })
    })

    await authedPage.route("**/api/v1/chat/completions", async (route) => {
      await route.fulfill({
        status: 200,
        contentType: "text/event-stream",
        headers: {
          "Cache-Control": "no-cache",
          Connection: "keep-alive"
        },
        body: streamChunk(groundedAnswer) + "data: [DONE]\n\n"
      })
    })

    const workspacePage = new ResearchWorkspacePage(authedPage)
    await workspacePage.goto()
    await workspacePage.waitForReady()
    await setWorkspaceSelectedModel(authedPage)

    await workspacePage.seedSources([
      {
        mediaId: sourceMediaId,
        title: sourceTitle,
        type: "document",
        status: "ready"
      }
    ])

    await expect
      .poll(async () => (await workspacePage.getSourceIds()).length, {
        timeout: 10_000
      })
      .toBe(1)
    const [sourceId] = await workspacePage.getSourceIds()
    const sourceCheckbox = workspacePage.sourcesPanel.getByRole("checkbox", {
      name: `Select ${sourceTitle}`
    })

    await expect(sourceCheckbox).toHaveCount(1, { timeout: 5_000 })
    const skipToSourcesLink = authedPage.getByRole("link", {
      name: /skip to sources panel/i
    })
    await pressTabUntilFocused(authedPage, skipToSourcesLink, 40)
    await skipToSourcesLink.press("Enter")
    await expect
      .poll(
        () =>
          workspacePage.sourcesPanel.evaluate((panel) =>
            panel.contains(document.activeElement)
          ),
        { timeout: 5_000 }
      )
      .toBe(true)
    await pressTabUntilFocused(authedPage, sourceCheckbox)
    await expect
      .poll(() => locatorContainsFocus(sourceCheckbox), { timeout: 5_000 })
      .toBe(true)
    await expect
      .poll(
        async () =>
          authedPage.evaluate(() => {
            const active = document.activeElement as HTMLElement | null
            return active
              ?.closest("[data-source-id]")
              ?.getAttribute("data-source-id") ?? null
          }),
        { timeout: 5_000 }
      )
      .toBe(sourceId)

    await authedPage.keyboard.press("Space")
    await workspacePage.expectSourceSelected(sourceId)
    await expect(workspacePage.chatPanel.getByText("1 source selected", { exact: true })).toBeVisible()

    const chatInput = workspacePage.chatPanel.getByPlaceholder(/ask about your sources/i)
    await pressTabUntilFocused(authedPage, chatInput, 80)
    await expect(chatInput).toBeFocused({ timeout: 5_000 })
    await authedPage.keyboard.type(userQuestion)
    await expect(chatInput).toHaveValue(userQuestion)
    await authedPage.keyboard.press("Enter")

    await expect
      .poll(() => ragRequests.length, { timeout: 10_000 })
      .toBe(1)
    expect(ragRequests[0]?.query).toBe(userQuestion)
    expect(ragRequests[0]?.include_media_ids).toEqual([sourceMediaId])
    await expect(workspacePage.chatPanel.getByText(groundedAnswer)).toBeVisible({
      timeout: 10_000
    })

    await assertNoCriticalErrors(diagnostics)
  })

  test("generates compare-sources output for two selected sources through the studio pane", async ({
    authedPage,
    diagnostics
  }) => {
    const sourceA = {
      mediaId: 8_844_101,
      title: "Workspace Comparison Source A",
      type: "document" as const
    }
    const sourceB = {
      mediaId: 8_844_102,
      title: "Workspace Comparison Source B",
      type: "website" as const
    }
    const comparisonToken = "workspace-compare-sources-token"
    const comparisonOutput = `## Agreements\n- Both sources reference ${comparisonToken}.\n\n## Disagreements\n- Source B adds extra caveats.\n\n## Evidence Strength\n- Evidence is moderate.\n\n## Open Questions\n- Verify the missing caveat.`
    const chatCompletionRequests: Array<Record<string, unknown>> = []

    await authedPage.route(/\/api\/v1\/media\/\d+\?.*include_content=true/i, async (route) => {
      const url = new URL(route.request().url())
      const mediaId = Number(url.pathname.match(/\/media\/(\d+)$/)?.[1] || 0)
      const source =
        mediaId === sourceA.mediaId
          ? sourceA
          : mediaId === sourceB.mediaId
            ? sourceB
            : null
      await route.fulfill({
        status: source ? 200 : 404,
        contentType: "application/json",
        body: JSON.stringify(
          source
            ? {
                source: { title: source.title, media_id: source.mediaId },
                content: {
                  text:
                    source.mediaId === sourceA.mediaId
                      ? "Source A states both documents reference the shared comparison token."
                      : "Source B references the shared comparison token and adds caveats."
                }
              }
            : { detail: "not found" }
        )
      })
    })

    await authedPage.route("**/api/v1/chat/completions", async (route) => {
      chatCompletionRequests.push(
        (route.request().postDataJSON() as Record<string, unknown>) || {}
      )
      await route.fulfill({
        status: 200,
        contentType: "application/json",
        body: JSON.stringify({
          choices: [
            {
              message: {
                content: comparisonOutput
              }
            }
          ],
          usage: {
            total_tokens: 321,
            total_cost_usd: 0.12
          }
        })
      })
    })

    const workspacePage = new ResearchWorkspacePage(authedPage)
    await workspacePage.goto()
    await workspacePage.waitForReady()
    await setWorkspaceSelectedModel(authedPage)

    await workspacePage.seedSources([sourceA, sourceB])

    await expect
      .poll(async () => (await workspacePage.getSourceIds()).length, {
        timeout: 10_000
      })
      .toBe(2)

    const sourceIds = await workspacePage.getSourceIds()
    await workspacePage.selectSourceById(sourceIds[0])
    await workspacePage.expectSourceSelected(sourceIds[0])
    const compareButton = await workspacePage.revealStudioOutput("Compare Sources")
    await expect(compareButton).toBeDisabled()

    await workspacePage.selectSourceById(sourceIds[1])
    await workspacePage.expectSourceSelected(sourceIds[1])
    await expect(workspacePage.sourcesPanel.getByRole("status")).toHaveText("2 selected")
    await expect(compareButton).toBeEnabled()

    await compareButton.click()

    await expect
      .poll(() => chatCompletionRequests.length, { timeout: 10_000 })
      .toBe(1)
    expect(chatCompletionRequests[0]?.model).toBe(SUMMARY_TEST_MODEL)
    const comparisonMessages = chatCompletionRequests[0]?.messages as
      | Array<{ role?: string; content?: string }>
      | undefined
    expect(comparisonMessages?.[0]?.content).toContain(
      "source-grounded comparison analyst"
    )
    expect(comparisonMessages?.[1]?.content).toContain(sourceA.title)
    expect(comparisonMessages?.[1]?.content).toContain(sourceB.title)
    expect(comparisonMessages?.[1]?.content).toContain(
      "Source B references the shared comparison token"
    )

    const artifactCard = workspacePage.studioPanel
      .locator('[data-testid^="studio-artifact-card-"]')
      .first()
    await expect(artifactCard).toBeVisible({ timeout: 10_000 })
    await expect(artifactCard).toContainText("Compare Sources")
    await expect(artifactCard).toContainText("Tokens: 321")
    await expect(artifactCard).toContainText("Cost: $0.120")
    await expect(workspacePage.studioPanel).toContainText(
      "Estimated workspace usage: 321 tokens • $0.120"
    )
    await artifactCard.getByRole("button", { name: /view/i }).click()
    await expect(authedPage.getByText(comparisonToken)).toBeVisible({ timeout: 10_000 })
    await expect(
      artifactCard.getByRole("button", { name: /download/i })
    ).toBeVisible({ timeout: 10_000 })

    await assertNoCriticalErrors(diagnostics)
  })

  test("opens collapsed Quick Notes and focuses the title from the new-note shortcut", async ({ authedPage }) => {
    const workspacePage = new ResearchWorkspacePage(authedPage)
    await workspacePage.goto()
    await workspacePage.waitForReady()
    await expect(workspacePage.studioPanel.getByRole("button", { name: "Quick Notes" }))
      .toHaveAttribute("aria-expanded", "false")

    await authedPage.keyboard.press("Alt+n")

    await expect(workspacePage.studioPanel.getByRole("textbox", { name: "Note title" })).toBeFocused()
  })

  test("cancels in-flight summary generation and marks the artifact failed", async ({
    authedPage,
    diagnostics
  }) => {
    const mediaDetailsRequested = createDeferred()
    const releaseMediaDetails = createDeferred()

    await authedPage.route(/\/api\/v1\/media\/\d+\?.*include_content=true/i, async (route) => {
      mediaDetailsRequested.resolve()
      await releaseMediaDetails.promise
      try {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({
            source: { title: "Research Workspace Summary Source" },
            content: { text: SUMMARY_SOURCE_TEXT }
          })
        })
      } catch {
        await route.abort().catch(() => {})
      }
    })

    const workspacePage = new ResearchWorkspacePage(authedPage)
    await workspacePage.goto()
    await workspacePage.waitForReady()
    await setWorkspaceSelectedModel(authedPage)

    await workspacePage.seedSources([
      {
        mediaId: 8_844_001,
        title: "Research Workspace Summary Source",
        type: "document",
        status: "ready"
      }
    ])

    await expect
      .poll(async () => (await workspacePage.getSourceIds()).length, {
        timeout: 10_000
      })
      .toBe(1)

    const [sourceId] = await workspacePage.getSourceIds()
    await workspacePage.selectSourceById(sourceId)
    await workspacePage.expectSourceSelected(sourceId)

    const summaryButton = await workspacePage.revealStudioOutput("Summary")
    await summaryButton.click()

    await mediaDetailsRequested.promise
    await expect(
      workspacePage.studioPanel.getByRole("button", { name: /^Cancel$/i })
    ).toBeVisible()
    await expect(
      workspacePage.studioPanel.locator('[data-testid^="studio-artifact-card-"]')
    ).toHaveCount(1)

    await workspacePage.studioPanel
      .getByRole("button", { name: /^Cancel$/i })
      .click()
    releaseMediaDetails.resolve()

    await expect(
      workspacePage.studioPanel.getByText(
        "Generation canceled before completion."
      )
    ).toBeVisible({ timeout: 10_000 })
    await expect(
      workspacePage.studioPanel.locator('[data-testid^="studio-artifact-card-"]')
    ).toHaveCount(1)

    await assertNoCriticalErrors(diagnostics)
  })

  test("recovers interrupted summary generation as a failed artifact after reload", async ({
    authedPage,
    diagnostics
  }) => {
    const mediaDetailsRequested = createDeferred()
    const releaseMediaDetails = createDeferred()

    await authedPage.route(/\/api\/v1\/media\/\d+\?.*include_content=true/i, async (route) => {
      mediaDetailsRequested.resolve()
      await releaseMediaDetails.promise
      try {
        await route.fulfill({
          status: 200,
          contentType: "application/json",
          body: JSON.stringify({
            source: { title: "Research Workspace Reload Source" },
            content: { text: SUMMARY_SOURCE_TEXT }
          })
        })
      } catch {
        await route.abort().catch(() => {})
      }
    })

    const workspacePage = new ResearchWorkspacePage(authedPage)
    await workspacePage.goto()
    await workspacePage.waitForReady()
    await setWorkspaceSelectedModel(authedPage)

    await workspacePage.seedSources([
      {
        mediaId: 8_844_002,
        title: "Research Workspace Reload Source",
        type: "document",
        status: "ready"
      }
    ])

    await expect
      .poll(async () => (await workspacePage.getSourceIds()).length, {
        timeout: 10_000
      })
      .toBe(1)

    const [sourceId] = await workspacePage.getSourceIds()
    await workspacePage.selectSourceById(sourceId)
    await workspacePage.expectSourceSelected(sourceId)

    const summaryButton = await workspacePage.revealStudioOutput("Summary")
    await summaryButton.click()

    await mediaDetailsRequested.promise
    await expect(
      workspacePage.studioPanel.getByRole("button", { name: /^Cancel$/i })
    ).toBeVisible()
    await expect(
      workspacePage.studioPanel.locator('[data-testid^="studio-artifact-card-"]')
    ).toHaveCount(1)

    await authedPage.reload({ waitUntil: "commit" })
    releaseMediaDetails.resolve()
    await workspacePage.waitForReady()

    const recoveredCard = workspacePage.getStudioArtifactCards()
    await expect(recoveredCard).toHaveCount(1)
    // A graceful reload persists cancellation. A pending write is recovered on rehydration.
    await expect(recoveredCard).toContainText(
      /Generation was interrupted\. Click regenerate to try again\.|Generation canceled before completion\./
    )
    await expect(recoveredCard.getByRole("button", { name: "Retry", exact: true })).toBeEnabled()
    await expect(
      workspacePage.studioPanel.getByRole("button", { name: /^Cancel$/i })
    ).toHaveCount(0)

    await assertNoCriticalErrors(diagnostics)
  })
})
