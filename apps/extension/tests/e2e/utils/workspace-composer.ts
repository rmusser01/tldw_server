import { expect, type Page } from '@playwright/test'

export async function checkNarrowDraft(page: Page, surface: 'full page' | 'pro' | 'casual') {
  const sidePanel = surface !== 'full page'
  const input = page.getByTestId('chat-input')
  const send = page.getByRole('button', { name: 'Send message', exact: true })
  const tools = page.getByTestId(sidePanel ? 'control-more-menu' : 'composer-options-toggle')
  const options = sidePanel
    ? page.getByRole('dialog', { name: 'Tools', exact: true })
    : page.getByRole('region', { name: 'Composer tools' })
  const draft = 'Check the source before quoting it.\n'.repeat(24) + 'evidence'.repeat(50)
  await expect(input).toBeEditable({ timeout: 60_000 })
  await page.evaluate(async () => { await document.fonts.ready })
  await input.fill(draft)
  for (const width of [390, 320]) {
    await page.setViewportSize({ width, height: 780 })
    await expect(input).toHaveValue(draft)
    const controls = surface === 'casual' ? [input, send] : [input, tools, send]
    for (const control of controls) {
      await expect(control).toBeInViewport({ ratio: 1 })
      await expect.poll(() => control.evaluate(el => {
        const { x, y, width, height } = el.getBoundingClientRect()
        return el.contains(document.elementFromPoint(x + width / 2, y + height / 2))
      }), { message: `${control} covered at ${width}px` }).toBe(true)
    }
    await expect.poll(() => input.evaluate(el => ({
      page: document.documentElement.scrollWidth - window.innerWidth,
      draft: el.scrollWidth - el.clientWidth,
    })), { message: `Draft overflow at ${width}px` }).toEqual({ page: 0, draft: 0 })
    if (surface === 'casual') continue
    await tools.press('Enter')
    await expect(options).toBeVisible()
    await expect(tools).toHaveAttribute('aria-expanded', 'true')
    await expect.poll(() => options.evaluate(el => el.scrollWidth - el.clientWidth),
      { message: `Tools overflow at ${width}px` }).toBe(0)
    if (sidePanel) await expect(options).toBeFocused()
    else await options.getByRole('button', { name: 'Search & Context', exact: true }).focus()
    await page.keyboard.press('Escape')
    await expect(options).toBeHidden()
    await expect(tools).toBeFocused()
    await expect(input).toHaveValue(draft)
    await expect(send).toBeInViewport({ ratio: 1 })
  }
}
