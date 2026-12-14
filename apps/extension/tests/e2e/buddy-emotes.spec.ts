import { type Page, expect, test } from "@playwright/test"
import { cpSync, readFileSync, writeFileSync } from "node:fs"
import path from "node:path"

import { launchWithExtension } from "./utils/extension"
import { forkAt, historySeedConfig } from "./utils/history-selection"
import { grantHostPermission } from "./utils/permissions"

// Run with python -m tldw_Server_API.tests.Chat.buddy_emote_browser and a local WebUI.
const api = "http://127.0.0.1:18450"
test.describe.configure({ mode: "default" })
test.skip(
  process.env.TLDW_EMOTE_FIXTURE !== "1",
  "Requires the loopback Buddy emote fixture"
)

for (const surface of ["web", "extension"]) {
  test(
    surface + " character emote settles, edits and forks",
    async ({ browser, request }) => {
      test.setTimeout(150_000)
      test.skip(
        surface === "web" && !process.env.TLDW_BUDDY_WEB_URL,
        "Requires a running local WebUI"
      )
      const setup = await request.post(api + "/fixture/prepare")
      expect(setup.ok()).toBe(true)
      const chat = await setup.json()
      const { tldwConfig } = historySeedConfig(api)
      const seed = {
        __tldw_first_run_complete: true,
        isMigrated: true,
        tldw_skip_landing_hub: true,
        selectedModel: JSON.stringify("tldw:openai:h1-model"),
        tldwConfig
      }
      const dir = test.info().outputPath("extension")
      if (surface === "extension") {
        cpSync(path.resolve(".output/chrome-mv3"), dir, { recursive: true })
        const manifestPath = path.join(dir, "manifest.json")
        const manifest = JSON.parse(readFileSync(manifestPath, "utf8"))
        manifest.host_permissions = [
          ...(manifest.host_permissions ?? []),
          api + "/*"
        ]
        writeFileSync(manifestPath, JSON.stringify(manifest))
      }
      const ext =
        surface === "extension"
          ? await launchWithExtension(dir, { seedConfig: seed })
          : null
      const context = ext?.context ?? (await browser.newContext())
      const page: Page = ext?.page ?? (await context.newPage())
      page.setDefaultTimeout(15000)
      try {
        if (ext)
          expect(
            await grantHostPermission(context, ext.extensionId, api + "/*")
          ).toBe(true)
        else
          await page.addInitScript((config) => {
            for (const [key, value] of Object.entries(config))
              localStorage.setItem(
                key,
                typeof value === "string" ? value : JSON.stringify(value)
              )
          }, seed)
        const base = ext
          ? ext.optionsUrl + "#/chat"
          : process.env.TLDW_BUDDY_WEB_URL + "/chat"
        // The first WebUI request compiles /chat on a cold Next.js server.
        await page.goto(base + "?chat=" + chat.id, {
          timeout: ext ? 15000 : 75000
        })
        const input = page.getByTestId("chat-input")
        await expect(input).toBeEditable({ timeout: 75000 })
        const frame = page.getByTestId("persona-visual-frame")
        await expect(frame).toHaveAttribute("data-visual-state", "idle")
        await expect(
          page.getByText("River", { exact: true }).first()
        ).toBeVisible()
        const stage = page.getByTestId("visual-identity-stage").locator("img")
        const message = (id: string) =>
          page.locator(
            '[data-testid="chat-message"][data-message-id="' + id + '"]'
          )
        const read = async (id: string) => {
          const response = await request.get(
            api + "/api/v1/messages/" + id + "?include_metadata=true"
          )
          expect(response.ok()).toBe(true)
          return response.json()
        }
        await input.fill("How are you?")
        await page
          .getByRole("button", { name: "Send message", exact: true })
          .click()
        await expect(frame).toHaveAttribute("data-visual-state", "sad-smile", {
          timeout: 15000
        })
        const reply = page
          .getByTestId("chat-message")
          .filter({ hasText: "Answer" })
        await expect(reply).not.toContainText("Emote:")
        await expect(stage).toHaveAttribute("src", /sad-smile/)
        await expect(
          reply.locator('img[src*="sad-smile"]').first()
        ).toBeVisible()
        const mid = await reply.getAttribute("data-message-id")
        if (!mid) throw new Error("Missing saved reply ID")
        const firstCue = { state: "happy", at_char: 0 }
        expect(await read(mid)).toMatchObject({
          conversation_id: chat.id,
          content: "Hello 😀\nAnswer",
          metadata_extra: {
            mood_label: "sad-smile",
            emote_events: [firstCue, { state: "sad-smile", at_char: 9 }]
          }
        })
        await expect(frame).toHaveAttribute("data-visual-state", "idle")
        // Watch from document creation so even a short-lived replay fails this check.
        await page.addInitScript(() => {
          new MutationObserver(() => {
            const state = document
              .querySelector('[data-testid="persona-visual-frame"]')
              ?.getAttribute("data-visual-state")
            if (state === "happy" || state === "sad-smile")
              document.documentElement.dataset.replayedCue = state
          }).observe(document, {
            subtree: true,
            childList: true,
            attributeFilter: ["data-visual-state"]
          })
        })
        await page.reload()
        await expect(message(mid)).toContainText("Answer")
        await expect(stage).toHaveAttribute("src", /sad-smile/)
        await expect(frame).toHaveAttribute("data-visual-state", "idle")
        await message(mid).hover()
        await message(mid)
          .getByRole("button", { name: "Edit", exact: true })
          .click()
        await message(mid).locator("textarea").fill("Hello")
        await message(mid)
          .getByRole("button", { name: "Save", exact: true })
          .click()
        const expected = {
          content: "Hello",
          metadata_extra: { mood_label: "happy", emote_events: [firstCue] }
        }
        await expect
          .poll(() => read(mid))
          .toMatchObject({ ...expected, conversation_id: chat.id })
        await expect(stage).toHaveAttribute("src", /happy/)
        const noReplay = async () => {
          expect(
            await page.locator("html").getAttribute("data-replayed-cue")
          ).toBeNull()
        }
        await noReplay()
        await forkAt(page, mid)
        const fork = async () =>
          (await request.get(api + "/fixture/fork/" + chat.id)).json()
        await expect.poll(fork).toMatchObject({
          fidelity: "strict",
          receipt: { state: "committed" }
        })
        const { receipt } = await fork()
        const child = receipt.child_id
        const copy = receipt.message_map[mid]
        expect(child).not.toBe(chat.id)
        expect(copy).not.toBe(mid)
        await expect(message(copy)).toContainText("Hello")
        expect(await read(copy)).toMatchObject({
          ...expected,
          conversation_id: child
        })
        await expect(page).toHaveURL(new RegExp("chat=" + child))
        await expect(frame).toHaveAttribute("data-visual-state", "idle")
        await noReplay()
        await page.reload()
        await expect(message(copy)).toContainText("Hello")
        await expect(frame).toHaveAttribute("data-visual-state", "idle")
        await noReplay()
      } finally {
        await context.close()
      }
    }
  )
}
