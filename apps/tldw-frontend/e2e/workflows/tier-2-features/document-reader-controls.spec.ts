import { randomUUID } from "node:crypto"
import { readFile } from "node:fs/promises"
import path from "node:path"
import { expect, test } from "../../utils/fixtures"
import { seedAuth, TEST_CONFIG } from "../../utils/helpers"
import { DocumentWorkspacePage } from "../../utils/page-objects"

test("operates the reader controls on real EPUB and PDF documents", async ({ page, request }) => {
  test.skip(process.env.TLDW_LIVE_TIER_UAT !== "1", "Uses the disposable live-tier media library.")
  test.setTimeout(180_000)
  const id = randomUUID().slice(0, 8)
  const titles = { epub: `Reader controls EPUB ${id}`, pdf: `Reader controls PDF ${id}` }
  for (const extension of ["epub", "pdf"] as const) {
    const file = `sample.${extension}`
    const response = await request.post(`${TEST_CONFIG.serverUrl}/api/v1/media/add`, {
      headers: { "X-API-KEY": TEST_CONFIG.apiKey },
      multipart: {
        media_type: extension === "epub" ? "ebook" : "pdf",
        title: titles[extension], perform_analysis: "false", keep_original_file: "true",
        files: {
          name: file,
          mimeType: extension === "epub" ? "application/epub+zip" : "application/pdf",
          buffer: await readFile(path.resolve("../../tldw_Server_API/tests/Media_Ingestion_Modification/test_media", file))
        }
      }
    })
    expect(response.ok(), `Ingesting ${extension} returned HTTP ${response.status()}`).toBe(true)
    expect((await response.json()).results[0].db_id).toBeTruthy()
  }

  await seedAuth(page, { allowOffline: false })
  await page.addInitScript(() => {
    localStorage.setItem("dw-tips-tour-completed", "true")
    localStorage.setItem("tldw-tutorials", JSON.stringify({
      state: { completedTutorials: [], seenPromptPages: ["/document-workspace"] }, version: 0
    }))
  })
  const workspace = new DocumentWorkspacePage(page)
  const openFromLibrary = async (title: string) => {
    await workspace.openPicker()
    const row = workspace.pickerModal.getByRole("listitem").filter({ hasText: title })
    await row.getByRole("button", { name: "Open", exact: true }).click()
    await expect(workspace.pickerModal).toBeHidden()
  }
  await page.setViewportSize({ width: 390, height: 844 })
  await workspace.goto()
  await workspace.assertPageReady()
  await openFromLibrary(titles.epub)
  const viewer = page.getByTestId("document-viewer")
  const book = viewer.frameLocator("iframe").first().locator("body")
  await expect(book).toBeVisible()
  const fontSize = () => book.evaluate(el => parseFloat(getComputedStyle(el).fontSize))
  const baseFont = await fontSize()
  const settings = viewer.getByRole("button", { name: "Reader Settings" })
  const panel = page.getByRole("dialog", { name: "Reader Settings" })
  for (const [width, percent, theme, color] of [
    [390, 110, "Dark", "rgb(26, 26, 26)"], [767, 120, "Sepia", "rgb(244, 236, 216)"]
  ] as const) {
    await page.setViewportSize({ width, height: 844 })
    if (width === 390) await settings.press("Enter")
    else await settings.click()
    await expect(panel).toBeFocused()
    await panel.getByRole("button", { name: "Increase font size" }).press("Enter")
    await panel.getByText(theme, { exact: true }).click()
    await expect(panel.getByText(`${percent}%`, { exact: true })).toBeVisible()
    await panel.getByRole("button", { name: "Increase font size" }).press("Escape")
    await expect(settings).toBeFocused()
    await expect(book).toHaveCSS("background-color", color)
    await expect.poll(fontSize).toBeCloseTo(baseFont * percent / 100, 1)
  }
  await page.setViewportSize({ width: 768, height: 844 })
  await expect(settings).toHaveCount(1)
  await settings.click()
  await expect(panel.getByRole("radio", { name: "Sepia" })).toBeChecked()
  await expect(panel.getByText("120%", { exact: true })).toBeVisible()
  await panel.press("Escape")
  await expect(settings).toBeFocused()

  await page.setViewportSize({ width: 390, height: 844 })
  await openFromLibrary(titles.pdf)
  const pdf = viewer.locator("canvas").first()
  await expect(pdf).toBeVisible()
  const canvasWidth = () => pdf.evaluate(el => (el as HTMLCanvasElement).width)
  const initialWidth = await canvasWidth()
  await viewer.getByRole("button", { name: "Zoom in" }).click()
  await expect.poll(canvasWidth).toBeGreaterThan(initialWidth)
  await viewer.getByRole("button", { name: "More" }).click()
  await page.getByRole("menuitem", { name: "Single" }).click()

  await page.setViewportSize({ width: 1280, height: 900 })
  const list = page.getByRole("tablist", { name: "Open documents" })
  const epubTab = list.getByRole("tab", { name: titles.epub, exact: true })
  const pdfTab = list.getByRole("tab", { name: titles.pdf, exact: true })
  await pdfTab.press("Home")
  await expect(epubTab).toBeFocused()
  await expect(epubTab).toHaveAttribute("aria-selected", "true")
  await epubTab.press("Space")
  await epubTab.press("End")
  await expect(pdfTab).toBeFocused()
  await expect(pdfTab).toHaveAttribute("aria-selected", "true")
  await list.getByRole("button", { name: `Close ${titles.pdf}`, exact: true }).press("Enter")
  await expect(epubTab).toBeFocused()
  await expect(epubTab).toHaveAttribute("aria-selected", "true")
  await list.getByRole("button", { name: `Close ${titles.epub}`, exact: true }).click()
  await expect(list).toBeHidden()
  await expect(page).toHaveURL(url => !url.searchParams.has("open"))
  await expect(workspace.openDocumentButton).toBeFocused()
})
