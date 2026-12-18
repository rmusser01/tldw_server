import { expect, type Page } from '@playwright/test'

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
