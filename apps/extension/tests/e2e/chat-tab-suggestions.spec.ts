import { expect, test, type Page } from '@playwright/test'
import path from 'node:path'
import { launchWithExtension } from './utils/extension'
import { grantHostPermission } from './utils/permissions'
import { historySeedConfig, startHistoryServer } from './utils/history-selection'

async function expectActiveTab(page: Page, title: string) {
  const input = page.getByTestId('chat-input')
  const list = page.getByRole('listbox').filter({ hasText: title })
  const option = list.getByRole('option', { name: new RegExp(title), selected: true })
  await expect(option).toBeVisible()
  await expect(input).toHaveAttribute('aria-controls', await list.evaluate(el => el.id))
  await expect(input).toHaveAttribute('aria-activedescendant', await option.evaluate(el => el.id))
}

test('keyboard tab suggestions follow browser tab changes in both Chat composers', async () => {
  const server = await startHistoryServer()
  try {
    const { context, page, extensionId, optionsUrl, openSidepanel } = await launchWithExtension(
      path.resolve('build/chrome-mv3'),
      { seedConfig: { ...historySeedConfig(server.url), tabMentionsEnabled: true } }
    )
    try {
      expect(await grantHostPermission(context, extensionId, server.url + '/*')).toBe(true)
      const openTab = async (title: string) => {
        const tab = await context.newPage()
        const url = server.url + '/tab/' + encodeURIComponent(title)
        await tab.route(url, route => route.fulfill({
          contentType: 'text/html', body: '<title>' + title + '</title>'
        }))
        await tab.goto(url)
        return tab
      }
      const original = await openTab('Atlas original')
      const second = await openTab('Atlas second')
      await page.bringToFront()
      await page.goto(optionsUrl + '#/chat')
      const input = page.getByTestId('chat-input')
      await expect(input).toBeEditable()
      await input.pressSequentially('@atlas')
      await expectActiveTab(page, 'Atlas original')
      await input.press('ArrowDown')
      await expectActiveTab(page, 'Atlas second')
      await openTab('Atlas replacement')
      await page.bringToFront()
      await input.press('Tab')
      const refresh = page.getByRole('button', { name: 'Refresh tabs' })
      await expect(refresh).toBeFocused()
      await page.keyboard.press('Enter')
      await expect(page.getByRole('option', { name: /Atlas replacement/ })).toBeVisible()
      await expectActiveTab(page, 'Atlas second')
      await expect(refresh).toBeFocused()
      await original.close()
      await second.close()
      await page.keyboard.press('Enter')
      await expectActiveTab(page, 'Atlas replacement')
      await expect(page.getByRole('option', { name: /Atlas original/ })).toHaveCount(0)
      await expect(refresh).toBeFocused()
      await page.keyboard.press('Escape')
      await expect(input).toBeFocused()
      await expect(input).not.toHaveAttribute('aria-controls', /.+/)
      await expect(input).toHaveValue('@atlas')
      await input.press('ArrowLeft')
      await expectActiveTab(page, 'Atlas replacement')
      await input.press('Tab')
      await expect(refresh).toBeFocused()
      await page.keyboard.press('Tab')
      await expect(page.locator(':focus')).toHaveAccessibleName('Close')
      await page.keyboard.press('Tab')
      await expect(input).not.toHaveAttribute('aria-controls')
      await expect(input).not.toBeFocused()
      await expect(input).toHaveValue('@atlas')
      await input.fill('')

      const panel = await openSidepanel('/chat')
      await panel.setViewportSize({ width: 390, height: 780 })
      const compact = panel.getByTestId('chat-input')
      await expect(compact).toBeEditable()
      await compact.pressSequentially('@atlas')
      await expectActiveTab(panel, 'Atlas replacement')
      await expect(compact).toBeFocused()
      await compact.press('Escape')
      await expect(compact).toBeFocused()
      await expect(compact).not.toHaveAttribute('aria-activedescendant', /.+/)
      await expect(compact).toHaveValue('@atlas')
      await compact.press('ArrowLeft')
      await expectActiveTab(panel, 'Atlas replacement')
      await compact.press('Shift+Tab')
      await expect(compact).not.toBeFocused()
      await expect(compact).not.toHaveAttribute('aria-controls')
      await expect(compact).not.toHaveAttribute('aria-activedescendant')
      await expect(compact).toHaveValue('@atlas')
    } finally {
      await context.close()
    }
  } finally {
    await server.close()
  }
})
