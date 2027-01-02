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
  for (const scenario of [
    "character emote settles, edits and forks",
    "linked Persona",
    "visual tool",
    "stale link",
    "reduced motion"
  ]) {
    test(surface + " " + scenario, async ({ browser, request }) => {
      test.setTimeout(150_000)
      test.skip(
        surface === "web" && !process.env.TLDW_BUDDY_WEB_URL,
        "Requires a running local WebUI"
      )
      const control = scenario.startsWith("character")
      const shell = !control && scenario !== "visual tool"
      const native = !control && scenario !== "linked Persona"
      const setup = await request.post(api + "/fixture/prepare?shell=" + shell)
      expect(setup.ok()).toBe(true)
      const chat = await setup.json()
      const { tldwConfig } = historySeedConfig(api)
      const seed = {
        __tldw_first_run_complete: true,
        isMigrated: true,
        tldw_skip_landing_hub: true,
        selectedModel: JSON.stringify(
          native ? "tldw:openai:gpt-4o-mini" : "tldw:openai:h1-model"
        ),
        tldwConfig: { ...tldwConfig, apiKey: "h1-fixture-key-test" }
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
        if (scenario === "reduced motion")
          await page.emulateMedia({ reducedMotion: "reduce" })
        const base = ext
          ? ext.optionsUrl + "#/chat"
          : process.env.TLDW_BUDDY_WEB_URL + "/chat"
        // The first WebUI request compiles /chat on a cold Next.js server.
        await page.goto(base + "?chat=" + chat.id, {
          timeout: ext ? 15000 : 75000
        })
        const input = page.getByTestId("chat-input")
        await expect(input).toBeEditable({ timeout: 75000 })
        const reloadChat = async () => {
          await page.reload({ waitUntil: "domcontentloaded", timeout: 75000 })
          await expect(input).toBeEditable({ timeout: 75000 })
        }
        const frame = page.getByTestId("persona-visual-frame")
        const settings = page.getByText("Avatar reactions", { exact: true })
        const unlink = page.getByRole("button", {
          name: "Unlink artwork",
          exact: true
        })
        if (!control) {
          if (!shell)
            await expect(frame).toHaveAttribute("data-visual-state", "idle")
          await settings.click()
          if (shell) {
            await page.getByLabel("Character artwork").selectOption("owl")
            await page
              .getByRole("button", { name: "Link artwork", exact: true })
              .click()
            await expect(unlink).toBeVisible()
          } else {
            await expect(page.getByLabel("Character artwork")).toHaveCount(0)
          }
        }
        await expect(frame.first()).toHaveAttribute("data-visual-state", "idle")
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
        if (!control) {
          const cue = shell
            ? page.getByTestId("persona-shell-character-cue")
            : frame
          const share = page.getByRole("checkbox", {
            name: /Use native streaming/
          })
          if (native) {
            await expect(page.getByText(/happy, sad-smile/)).toBeVisible()
            await share.click()
            await expect(
              page.getByText(/Native streaming active/)
            ).toBeVisible()
          } else await expect(share).toHaveCount(0)
          const prompts =
            scenario === "visual tool"
              ? ["Tool mixed", "Tool none", "Tool duplicate"]
              : [
                  scenario === "reduced motion"
                    ? "Tool reduced"
                    : scenario === "stale link"
                      ? "Tool stale"
                      : "Tool unsupported"
                ]
          const records = async () =>
            (
              await (
                await request.get(api + "/fixture/provider-records")
              ).json()
            ).calls
          for (const [i, prompt] of prompts.entries()) {
            await input.fill(prompt)
            await page
              .getByRole("button", { name: "Send message", exact: true })
              .click()
            if (prompt === "Tool stale") {
              await expect.poll(records).toHaveLength(1)
              await unlink.click()
            }
            const answer = page
              .getByTestId("chat-message")
              .filter({ hasText: "Answer" })
              .nth(i)
            await expect(answer).toBeVisible()
            await expect(answer).not.toContainText("Emote:")
            if (prompt === "Tool stale" || prompt === "Tool none") {
              await expect(input).toBeEditable()
              if (shell) await expect(cue).toHaveCount(0)
              else
                await expect(frame).toHaveAttribute("data-visual-state", "idle")
            } else {
              await expect(cue).toHaveAttribute(
                "data-visual-state",
                native ? "happy" : "sad-smile"
              )
              await expect(cue).toBeVisible()
              if (shell) await expect(cue).toHaveCount(0)
              else
                await expect(frame).toHaveAttribute("data-visual-state", "idle")
            }
            await expect(stage).toHaveAttribute("src", /sad-smile/)
            const calls = await records()
            expect(calls).toHaveLength(native ? i + 1 : 0)
            if (native)
              expect(calls[i]).toMatchObject({
                model: "gpt-4o-mini",
                prompt,
                tools: [
                  {
                    type: "function",
                    function: {
                      name: "set_visual_state",
                      parameters: {
                        properties: { state: { enum: ["happy", "sad-smile"] } }
                      }
                    }
                  }
                ]
              })
          }
          if (scenario === "linked Persona") {
            await unlink.click()
            await expect(frame).toHaveCount(0)
          }
          await reloadChat()
          await expect(stage).toHaveAttribute("src", /sad-smile/)
          await settings.click()
          await expect(unlink).toHaveCount(0)
          await expect(page.getByText(/Native streaming active/)).toHaveCount(0)
          if (shell) await expect(frame).toHaveCount(0)
          else await expect(frame).toHaveAttribute("data-visual-state", "idle")
          return
        }
        // Wait for the saved setup and the owned view before starting the control turn.
        await expect(settings).toBeVisible()
        await expect(
          page.getByText(/Saved roleplay setup: River/)
        ).toBeVisible()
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
        await reloadChat()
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
        await reloadChat()
        await expect(message(copy)).toContainText("Hello")
        await expect(frame).toHaveAttribute("data-visual-state", "idle")
        await noReplay()
      } finally {
        await context.close()
      }
    })
  }
}
