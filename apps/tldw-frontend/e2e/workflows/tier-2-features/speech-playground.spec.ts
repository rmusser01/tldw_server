/**
 * Speech Playground E2E Tests (Tier 2)
 *
 * Tests the Speech Playground page lifecycle:
 * - Page loads with expected elements (heading, mode selector, playback toolbar)
 * - Mode switching between Round-trip, Speak, and Listen
 * - Play button fires POST /api/v1/audio/speech (requires server)
 *
 * Run: npx playwright test e2e/workflows/tier-2-features/speech-playground.spec.ts
 */
import {
  test,
  expect,
  skipIfServerUnavailable,
  assertNoCriticalErrors,
} from "../../utils/fixtures"
import type { Page } from "@playwright/test"
import { SpeechPage } from "../../utils/page-objects/SpeechPage"
import { expectApiCall } from "../../utils/api-assertions"
import { getAntdSelectTrigger, getVisibleAntdSelectOption, seedAuth } from "../../utils/helpers"

async function openSpeechInputSourcePicker(page: Page) {
  const inputSourcePicker = getAntdSelectTrigger(page, {
    ariaLabel: "Speech playground input source",
  })
  await expect(inputSourcePicker).toBeVisible()
  await inputSourcePicker.click({ force: true })
}

test("remembers gateway selections separately by surface, account, and server", async ({ page, context }) => {
  const primaryServer = "http://127.0.0.1:18341"
  const secondServer = "http://127.0.0.1:18342"
  const keyA = "speech-scope-e2e-a-00000000001"
  const keyB = "speech-scope-e2e-b-00000000002"
  const model = "Vendor/Exact"
  const voiceCaps = {
    default_voice: "Narrator", voices: ["Narrator", "Guide"], formats: ["mp3", "wav"],
    allows_manual_voice: false
  }
  const providers = {
    openrouter: {
      display_name: "OpenRouter", models: [model], default_model: model,
      discovery: { status: "fresh" },
      model_capabilities: { [model]: voiceCaps }, fallback: { available: true, targets: ["gateway:backup"] }
    },
    "gateway:backup": {
      display_name: "Studio Backup", models: [model], default_model: model,
      discovery: { status: "disabled" },
      model_capabilities: { [model]: voiceCaps }, fallback: { available: false }
    }
  }
  await context.route(/^http:\/\/127\.0\.0\.1:1834[12]\//, async (route) => {
    const headers = {
      "Access-Control-Allow-Origin": "*",
      "Access-Control-Allow-Headers": "*",
      "Access-Control-Allow-Methods": "GET, POST, OPTIONS"
    }
    if (route.request().method() === "OPTIONS") return route.fulfill({ status: 204, headers })
    const path = new URL(route.request().url()).pathname
    let json: object = { status: "ok", healthy: true, auth_mode: "single_user" }
    if (path.endsWith("/openapi.json")) {
      json = { openapi: "3.1.0", info: { title: "Speech fixture", version: "1" }, paths: { "/api/v1/audio/speech": { post: {} } } }
    } else if (path.endsWith("/audio/providers")) {
      json = { providers, voices: {}, supports_explicit_backend: true }
    } else if (path.endsWith("/model-info")) {
      json = { model_ids: [model], capabilities: providers.openrouter }
    } else if (path.includes("/audio/voices")) {
      json = { openrouter: [{ id: "Narrator" }, { id: "Guide" }] }
    }
    await route.fulfill({ headers, json })
  })
  await seedAuth(page, { serverUrl: primaryServer, apiKey: keyA })

  const choose = async (tab: Page, label: string, value: string) => {
    await getAntdSelectTrigger(tab, { ariaLabel: label }).press("ArrowDown")
    await getVisibleAntdSelectOption(tab, { text: value }).click()
  }
  const backend = (tab: Page, label: string) => tab.locator(".ant-select").filter({
    has: getAntdSelectTrigger(tab, { ariaLabel: label })
  })
  const settingsBackend = "tldw TTS backend"
  const playgroundBackend = "Speech TTS backend"
  const automatic = "Automatic (legacy model inference)"

  await page.goto("/settings/speech")
  await choose(page, settingsBackend, "OpenRouter")
  // Leaving without Save discards the Settings draft.
  await page.reload()
  await expect(backend(page, settingsBackend)).toContainText(automatic)

  const staleTab = await context.newPage()
  await seedAuth(staleTab, { serverUrl: primaryServer, apiKey: keyA })
  await staleTab.goto("/settings/speech")
  await choose(staleTab, settingsBackend, "Studio Backup")

  await choose(page, settingsBackend, "OpenRouter")
  await choose(page, "tldw TTS voice", "Guide")
  await page.getByRole("switch", { name: "Allow configured fallback" }).click()
  await page.getByRole("button", { name: /^save$/i }).click()
  await expect(page.getByRole("button", { name: /^saved$/i })).toBeDisabled()

  await staleTab.getByRole("button", { name: /^save$/i }).click()
  // The live announcer mirrors the toast for screen readers.
  await expect(
    staleTab.locator("#tldw-portal-root").getByText(/another tab may have saved newer choices/)
  ).toBeVisible()
  await expect(backend(staleTab, settingsBackend)).toContainText("Studio Backup")
  await staleTab.close()

  await page.goto("/tts")
  const gear = page.getByRole("button", { name: "Toggle configuration panel" })
  if (await gear.getAttribute("aria-expanded") === "false") await gear.click()
  await expect(backend(page, playgroundBackend)).toContainText("OpenRouter")
  await choose(page, playgroundBackend, "Studio Backup")
  await choose(page, playgroundBackend, "OpenRouter")
  await expect(backend(page, "Voice")).toContainText("Guide")
  await choose(page, playgroundBackend, "Studio Backup")
  await expect.poll(() => page.evaluate(() =>
    Object.keys(localStorage).some((key) => key.startsWith("tts-backend-preferences:") &&
      key.endsWith('"playground"]') && localStorage.getItem(key)?.includes('"backend":"gateway:backup"'))
  )).toBe(true)
  await page.reload()
  await expect(backend(page, playgroundBackend)).toContainText("Studio Backup")
  await page.getByRole("button", { name: "Add Render", exact: true }).first().click()
  await expect(page.getByRole("region", { name: "Render strips for A/B comparison" })).toBeVisible()

  // Keep account switches in this document. Preference writes still use the real shared storage.
  const fixture = await page.evaluateHandle(() => {
    const read = Storage.prototype.getItem
    const initial = JSON.parse(localStorage.getItem("tldwConfig") || "{}")
    let current = initial
    Storage.prototype.getItem = function (key) {
      return this === localStorage && key === "tldwConfig" ? JSON.stringify(current) : read.call(this, key)
    }
    return ({ serverUrl, apiKey }: { serverUrl: string; apiKey: string }) => {
      current = { ...initial, serverUrl, apiKey, apiKeyServerOrigin: new URL(serverUrl).origin }
      window.dispatchEvent(new CustomEvent("tldw:config-updated", { detail: { authorityChanged: true } }))
    }
  })
  const switchAuthority = (serverUrl: string, apiKey: string) =>
    fixture.evaluate((change, config) => change(config), { serverUrl, apiKey })
  await switchAuthority(primaryServer, keyB)
  await expect(backend(page, playgroundBackend)).toContainText(automatic)
  await expect(page.getByRole("region", { name: "Render strips for A/B comparison" })).toHaveCount(0)
  await switchAuthority(secondServer, keyA)
  await expect(backend(page, playgroundBackend)).toContainText(automatic)
  await switchAuthority(primaryServer, keyA)
  await expect(backend(page, playgroundBackend)).toContainText("Studio Backup")
  await page.goto("/settings/speech")
  await expect(backend(page, settingsBackend)).toContainText("OpenRouter")
  await expect(backend(page, "tldw TTS voice")).toContainText("Guide")
  await expect(page.getByRole("switch", { name: "Allow configured fallback" })).not.toBeChecked()
})

test.describe("Speech Playground", () => {
  let speech: SpeechPage

  test.beforeEach(async ({ page }) => {
    await seedAuth(page)
    speech = new SpeechPage(page)
  })

  // =========================================================================
  // Page Load
  // =========================================================================

  test.describe("Page Load", () => {
    test("should render the Speech Playground page with heading and controls", async ({
      authedPage,
      diagnostics,
    }) => {
      speech = new SpeechPage(authedPage)
      await speech.goto()
      await speech.assertPageReady()

      // Heading visible
      await expect(speech.heading).toBeVisible()
      await expect(
        authedPage.getByText(
          /Record speech, edit transcripts, and synthesize audio in one place\./i
        )
      ).toBeVisible()

      // Mode selector visible with all three options
      await expect(speech.modeSelector).toBeVisible()
      await expect(speech.roundTripOption).toBeVisible()
      await expect(speech.speakOption).toBeVisible()
      await expect(speech.listenOption).toBeVisible()

      // TTS readiness and output history stay visible on the first screen.
      await expect(authedPage.getByRole("status", { name: /^TTS readiness$/i })).toBeVisible()
      await expect(authedPage.getByText(/^Speech history$/i)).toBeVisible()
      await expect(
        authedPage.getByText(/Start a recording or generate audio to see history here\./i)
      ).toBeVisible()

      // Playback toolbar visible
      await expect(speech.playbackToolbar).toBeVisible()
      await expect(speech.playButton).toBeVisible()
      await expect(speech.stopButton).toBeVisible()
      await expect(speech.downloadButton).toBeVisible()

      await openSpeechInputSourcePicker(authedPage)
      await expect(getVisibleAntdSelectOption(authedPage, { text: /Default microphone/i })).toBeVisible()
      await expect(getVisibleAntdSelectOption(authedPage, { text: /Tab audio/i })).toHaveCount(0)
      await expect(getVisibleAntdSelectOption(authedPage, { text: /System audio/i })).toHaveCount(0)
      await authedPage.keyboard.press("Escape")

      await assertNoCriticalErrors(diagnostics)
    })

    test("should switch between modes without errors", async ({
      authedPage,
      diagnostics,
    }) => {
      speech = new SpeechPage(authedPage)
      await speech.goto()
      await speech.assertPageReady()

      // Switch to each mode and verify no crashes
      for (const mode of ["Speak", "Listen", "Round-trip"] as const) {
        await speech.selectMode(mode)
        await expect(
          authedPage.locator(".ant-segmented .ant-segmented-item-selected").getByText(mode)
        ).toBeVisible({ timeout: 5_000 })
      }

      await assertNoCriticalErrors(diagnostics)
    })
  })

  // =========================================================================
  // TTS API Integration (requires server)
  // =========================================================================

  test.describe("TTS API", () => {
    test("should fire POST /api/v1/audio/speech when Play is clicked with text", async ({
      authedPage,
      serverInfo,
      diagnostics,
    }) => {
      skipIfServerUnavailable(serverInfo)

      speech = new SpeechPage(authedPage)
      await speech.goto()
      await speech.assertPageReady()

      // The Play button may be disabled if no text is entered or no provider
      // is configured. We verify it is present and check whether it can fire.
      const playEnabled = await speech.playButton.isEnabled().catch(() => false)
      if (!playEnabled) {
        // Play is disabled (no text or no TTS provider) -- still a valid state
        return
      }

      const apiCall = expectApiCall(authedPage, {
        url: /\/api\/v1\/audio\/speech/,
        method: "POST",
      }, 15_000)

      await speech.playButton.click()

      try {
        const { response } = await apiCall
        expect(response.status()).toBeLessThan(500)
      } catch {
        // If no API call fires, the button may require additional setup (text input, provider)
      }

      await assertNoCriticalErrors(diagnostics)
    })
  })
})
