import { expect, type Locator, type Page } from '@playwright/test'

export const workspaceItems = [
  { id: 'coast', title: 'Coastal survey', content: 'Measure the tide' },
  { id: 'forest', title: 'Forest survey', content: 'Record the canopy' },
].map(item => ({
  ...item, version: 1, state: 'in-progress', keywords: [],
  created_at: '2026-09-11T00:00:00Z', updated_at: '2026-09-11T00:00:00Z',
}))

export async function checkWorkspaceHistory(page: Page, workspace: 'Notes' | 'Chat', optionsUrl?: string) {
  await page.setViewportSize({ width: 1440, height: 900 })
  const notes = workspace === 'Notes'
  const items = workspaceItems
  const address = (id: string) => (optionsUrl ? optionsUrl + '#' : '') + (notes ? '/notes?note=' : '/chat?chat=') + id
  const expectItem = async (item: typeof items[number]) => {
    await expect(page).toHaveURL(address(item.id))
    if (notes) {
      await expect(page.getByRole('textbox', { name: 'Note content' })).toHaveValue(item.content)
    } else {
      await expect(page.getByRole('article').filter({ hasText: item.content })).toBeVisible()
    }
    await expect(page).toHaveTitle(item.title + (notes ? ' · Notes | tldw' : optionsUrl ? '' : ' | tldw'))
  }
  await page.goto(address(items[0].id), { waitUntil: 'domcontentloaded' })
  await expectItem(items[0])
  if (notes) {
    await page.getByRole('button', { name: 'Open note Forest survey' }).press('Enter')
  } else {
    const expand = page.getByRole('button', { name: 'Expand sidebar', exact: true })
    if (await expand.isVisible()) await expand.click()
    await page.getByTestId('chat-sidebar').getByRole('button', { name: /^Forest survey/ }).press('Enter')
  }
  await expectItem(items[1])
  await page.reload({ waitUntil: 'domcontentloaded' })
  await expectItem(items[1])
  await page.goBack()
  await expectItem(items[0])
  await page.goForward()
  await expectItem(items[1])
  if (notes) return

  const composer = page.getByTestId('chat-input')
  const draft = 'Which canopy measurements are missing?\nCheck the survey notes.'
  await expect(composer).toBeEditable()
  await composer.fill(draft)
  await page.getByRole('button', { name: 'New…', exact: true }).press('ArrowUp')
  await expect(page.getByRole('menuitem', { name: 'New note', exact: true })).toBeFocused()
  await page.keyboard.press('Enter')
  await expect(page).toHaveURL((optionsUrl ? optionsUrl + '#' : '') + '/notes')
  const title = page.getByRole('textbox', { name: 'Note title' })
  await expect(title).toBeFocused()
  await expect(title).toHaveValue('')
  await expect(page.getByRole('textbox', { name: 'Note content' })).toHaveValue('')

  await page.goBack()
  await expectItem(items[1])
  await expect(composer).toBeEditable()
  await expect(composer).toHaveValue(draft)
  await page.goBack()
  await expectItem(items[0])
  await expect(composer).toBeEditable()
  await expect(composer).toHaveValue('')
  await page.goForward()
  await expectItem(items[1])
  await expect(composer).toHaveValue(draft)
}

export async function checkWorkspaceLandmarks(page: Page, notes: boolean, theme: 'light' | 'dark', savedUrl?: string) {
  const panel = page.getByTestId(notes ? 'notes-sidebar-results' : 'composer-toolbar')
  await expect(panel).toBeVisible()
  await expect.poll(() => page.locator('html').evaluate(el => el.classList.contains('dark'))).toBe(theme === 'dark')
  await page.evaluate(async () => { await document.fonts.ready; })
  await expect(page.getByRole('main')).toHaveCount(1)
  await expect(page.getByRole('heading', { level: 1 })).toHaveCount(1)

  for (const width of [1920, 1440, 1024, 768, 390, 320]) {
    await page.setViewportSize({ width, height: 900 })
    if (notes && width === 390) await page.getByRole('button', { name: 'Browse notes' }).click()
    await expect(panel).toBeVisible()
    await page.evaluate(() => new Promise<void>(done => requestAnimationFrame(() => requestAnimationFrame(() => done()))))
    await expect.poll(() => panel.evaluate(el => ({
      page: document.documentElement.scrollWidth - window.innerWidth,
      panel: el.scrollWidth - el.clientWidth,
    })), { message: `Horizontal overflow at ${width}px`, timeout: 4000 }).toEqual({ page: 0, panel: 0 })
  }

  if (notes) {
    await page.keyboard.press('Escape')
    await expect(page.getByRole('button', { name: 'Browse notes' })).toBeFocused()
  }
  for (const name of notes ? ['Skip to main content', 'Skip to editor', 'Skip to notes list'] : ['Skip to main content', 'Skip to chat']) {
    const link = page.getByRole('link', { name, exact: true })
    const id = (await link.getAttribute('href'))?.slice(1)
    await link.press('Enter')
    await expect.poll(() => page.evaluate(target =>
      Boolean(target && document.getElementById(target)?.contains(document.activeElement)), id
    )).toBe(true)
    if (savedUrl) await expect(page).toHaveURL(savedUrl)
  }
}

export async function checkFootnoteNavigation(container: Locator) {
  const page = container.page()
  const address = page.url()
  const reference = container.locator('[data-footnote-ref]')
  const definition = container.locator('[data-footnotes] li')
  await expect(reference).not.toHaveAttribute('target', '_blank')
  await reference.press('Enter')
  await expect(definition).toBeFocused()
  await expect(definition).toBeInViewport()
  await expect(page).toHaveURL(address)
  await definition.locator('[data-footnote-backref]').press('Enter')
  await expect(reference).toBeFocused()
  await expect(reference).toBeInViewport()
  await expect(page).toHaveURL(address)
}
