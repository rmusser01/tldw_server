/**
 * Notes regressions from the round-2 review after ADR-142
 * (Docs/Design/2026-12-11-notes-ux-review-round2.md). Each test names its finding.
 */
import { test, expect, skipIfServerUnavailable } from "../utils/fixtures"
import { generateTestId, TEST_CONFIG } from "../utils/helpers"
import { createSeedApi, readNote, warmBackendOnce } from "../utils/seed-api"

const NOTE_EDITOR_PLACEHOLDER = "Write your note here... (Markdown supported)"

test.use({ trace: "retain-on-failure" })
test.describe("Notes round 2", () => {
  test("R2-TSK-01: /notes?view=tasks opens the Tasks workspace and keeps the address", async ({
    authedPage,
    serverInfo,
    request,
  }) => {
    skipIfServerUnavailable(serverInfo)
    await warmBackendOnce(createSeedApi(request))

    await authedPage.goto("/notes?view=tasks")

    await expect(authedPage.getByRole("region", { name: "Note tasks workspace" })).toBeVisible()
    await authedPage.waitForTimeout(1_000)
    expect(new URL(authedPage.url()).searchParams.get("view")).toBe("tasks")
  })

  test("R2-WRI-01: table + fenced-code opens in Rich while indented code stays in Markdown (TASK-16452, ADR-031)", async ({
    authedPage,
    serverInfo,
    request,
  }) => {
    skipIfServerUnavailable(serverInfo)
    const api = createSeedApi(request)
    await warmBackendOnce(api)

    // Table + fenced-code note now opens in Rich and preserves its Markdown on save (TASK-16452).
    const richBody = "| a | b |\n| --- | --- |\n| 1 | 2 |\n\n```\nkeep  \n```"
    const richNote = await (
      await api.post("/api/v1/notes/", { title: generateTestId("uxr-r2-table"), content: richBody })
    ).json()

    await authedPage.goto(`/notes?note=${encodeURIComponent(String(richNote.id))}`)
    const richEditor = authedPage.getByPlaceholder(NOTE_EDITOR_PLACEHOLDER)
    await expect(richEditor).toHaveValue(richBody)
    await authedPage.getByTestId("notes-input-mode-wysiwyg").click()

    const wysiwyg = authedPage.getByTestId("notes-wysiwyg-editor")
    await expect(wysiwyg).toBeVisible()
    await expect(wysiwyg.locator("tbody td")).toHaveCount(2)
    await authedPage.getByRole("button", { name: "Save note" }).click()
    await expect.poll(async () => (await readNote(api, String(richNote.id))).content).toBe(richBody)

    // Indented code blocks still cannot round-trip through Rich and stay in Markdown (ADR-031).
    const guardedBody = "    print(1)"
    const guardedNote = await (
      await api.post("/api/v1/notes/", { title: generateTestId("uxr-r2-indented"), content: guardedBody })
    ).json()

    await authedPage.goto(`/notes?note=${encodeURIComponent(String(guardedNote.id))}`)
    const editor = authedPage.getByPlaceholder(NOTE_EDITOR_PLACEHOLDER)
    await expect(editor).toHaveValue(guardedBody)
    await authedPage.getByTestId("notes-input-mode-wysiwyg").click()

    await expect(authedPage.locator("#tldw-portal-root").getByText(/This note stays in Markdown/)).toBeVisible()
    await expect(authedPage.getByTestId("notes-wysiwyg-editor")).toHaveCount(0)
    await editor.click()
    await editor.evaluate((el: HTMLTextAreaElement) => el.setSelectionRange(el.value.length, el.value.length))
    await authedPage.keyboard.type("Z")
    await authedPage.getByRole("button", { name: "Save note" }).click()
    await expect.poll(async () => (await readNote(api, String(guardedNote.id))).content).toBe(`${guardedBody}Z`)
  })

  test("R2-LNK-02: a Markdown [[link to a missing title offers + Create note", async ({
    authedPage,
    serverInfo,
    request,
  }) => {
    skipIfServerUnavailable(serverInfo)
    await warmBackendOnce(createSeedApi(request))
    const title = generateTestId("uxr-r2-missing")

    await authedPage.goto("/notes")
    await authedPage.getByRole("button", { name: "New note" }).first().click()
    const editor = authedPage.getByPlaceholder(NOTE_EDITOR_PLACEHOLDER)
    await editor.click()
    await authedPage.keyboard.type(`See [[${title}`)

    await expect(authedPage.getByRole("button", { name: `+ Create note "${title}"` })).toBeVisible()
  })

  test("R2-WRI-10: typing right after opening /notes?new=1 stays in the editor", async ({
    authedPage,
    serverInfo,
    request,
  }) => {
    skipIfServerUnavailable(serverInfo)
    await warmBackendOnce(createSeedApi(request))
    const text = `${generateTestId("uxr-r2-capture")} first thought`

    await authedPage.goto("/notes?new=1")
    const editor = authedPage.getByPlaceholder(NOTE_EDITOR_PLACEHOLDER)
    await editor.click()
    await authedPage.keyboard.type(text, { delay: 30 })
    await authedPage.waitForTimeout(4_000)

    await expect(editor).toHaveValue(text)
  })

  test("R2-SAF-01: permanent delete says synced copies go too, not that a cloud backup remains", async ({
    authedPage,
    serverInfo,
    request,
  }) => {
    skipIfServerUnavailable(serverInfo)
    const api = createSeedApi(request)
    await warmBackendOnce(api)
    const note = await (
      await api.post("/api/v1/notes/", { title: generateTestId("uxr-r2-purge"), content: "to purge" })
    ).json()
    const trashed = await request.delete(`${api.serverUrl}/api/v1/notes/${encodeURIComponent(String(note.id))}`, {
      headers: { "X-API-KEY": TEST_CONFIG.apiKey, "expected-version": String(note.version ?? 1) },
    })
    expect(trashed.ok()).toBe(true)

    await authedPage.goto("/notes")
    await authedPage.getByTestId("notes-mode-trash").click()
    await authedPage.getByTestId(`notes-trash-purge-${String(note.id)}`).click()

    const dialog = authedPage.getByRole("dialog")
    await expect(dialog).toContainText("Synced devices remove their copies too.")
    await expect(dialog).not.toContainText("cloud backup")
    await dialog.getByRole("button", { name: "Cancel" }).click()
  })

  test("R2-XS-01 + R2-XS-03: Open in Notes asks about an unsaved dock edit, and Save & Close carries it to /notes", async ({
    authedPage,
    serverInfo,
    request,
  }) => {
    skipIfServerUnavailable(serverInfo)
    await warmBackendOnce(createSeedApi(request))

    await authedPage.goto("/chat")
    await authedPage.getByRole("button", { name: "Quick note", exact: true }).click()
    const dock = authedPage.getByRole("dialog", { name: "Quick note", exact: true })
    await dock.getByRole("button", { name: "New note" }).click()
    await dock.getByRole("textbox", { name: "Note title" }).fill(generateTestId("uxr-r2-dock"))
    const body = dock.getByPlaceholder("Jot down notes, ideas, or observations...")
    await body.fill("first body")
    await dock.getByRole("button", { name: "Save", exact: true }).click()
    await expect(dock.getByRole("button", { name: "Update", exact: true })).toBeVisible()
    await body.fill("first body plus an unsaved dock edit")

    await dock.getByRole("button", { name: "Open in Notes" }).click()

    const choice = authedPage.getByRole("dialog", { name: "Unsaved notes" })
    await expect(choice).toBeVisible()
    expect(new URL(authedPage.url()).pathname).toBe("/chat")
    await choice.getByRole("button", { name: "Save & Close" }).click()

    await expect(authedPage).toHaveURL(/\/notes\?note=/)
    await expect(authedPage.getByPlaceholder(NOTE_EDITOR_PLACEHOLDER)).toHaveValue("first body plus an unsaved dock edit", {
      timeout: 30_000,
    })
  })

  test("R2-TSK-02: a failed task fetch says so and Retry recovers", async ({ authedPage, serverInfo, request }) => {
    skipIfServerUnavailable(serverInfo)
    await warmBackendOnce(createSeedApi(request))
    let failTasks = true
    await authedPage.route(/\/api\/v1\/notes\/tasks(\?|$)/, (route) =>
      failTasks && route.request().method() === "GET"
        ? route.fulfill({ status: 503, contentType: "application/json", body: '{"detail":"unavailable"}' })
        : route.continue()
    )

    await authedPage.goto("/notes?view=tasks")

    await expect(authedPage.getByRole("alert").filter({ hasText: "Couldn't load tasks." })).toBeVisible()
    await expect(authedPage.getByTestId("notes-tasks-empty")).toHaveCount(0)
    failTasks = false
    await authedPage.getByRole("button", { name: "Retry" }).click()
    await expect(authedPage.getByTestId("notes-tasks-list").or(authedPage.getByTestId("notes-tasks-empty"))).toBeVisible()
  })

  test("R2-VIS-02: hiding the Inspector with its own button returns focus to the header toggle", async ({
    authedPage,
    serverInfo,
    request,
  }) => {
    skipIfServerUnavailable(serverInfo)
    const api = createSeedApi(request)
    await warmBackendOnce(api)
    const note = await (
      await api.post("/api/v1/notes/", { title: generateTestId("uxr-r2-inspector"), content: "inspector body" })
    ).json()

    await authedPage.goto(`/notes?note=${encodeURIComponent(String(note.id))}`)
    await expect(authedPage.getByPlaceholder(NOTE_EDITOR_PLACEHOLDER)).toHaveValue("inspector body", { timeout: 30_000 })
    // The Inspector starts closed (R2-WRI-04): open it from the header first.
    await authedPage.getByRole("button", { name: "Toggle note inspector" }).click()
    await authedPage.getByRole("button", { name: "Hide inspector" }).click()

    await expect(authedPage.getByRole("button", { name: "Toggle note inspector" })).toBeFocused()
  })

  test("R2-WRI-07: ?note= opens the requested note even after leaving an unsaved new draft", async ({
    authedPage,
    serverInfo,
    request,
  }) => {
    skipIfServerUnavailable(serverInfo)
    const api = createSeedApi(request)
    await warmBackendOnce(api)
    const target = await (
      await api.post("/api/v1/notes/", { title: generateTestId("uxr-r2-target"), content: "target body" })
    ).json()

    await authedPage.goto("/notes?new=1")
    const body = authedPage.getByPlaceholder(NOTE_EDITOR_PLACEHOLDER)
    await body.click()
    await authedPage.keyboard.type("left behind on purpose")
    authedPage.once("dialog", (dialog) => void dialog.accept())
    await authedPage.goto(`/notes?note=${encodeURIComponent(String(target.id))}`)

    await expect(body).toHaveValue("target body", { timeout: 30_000 })
    await authedPage.waitForTimeout(1_500)
    expect(new URL(authedPage.url()).searchParams.get("note")).toBe(String(target.id))
    await expect(body).toHaveValue("target body")
  })
})
