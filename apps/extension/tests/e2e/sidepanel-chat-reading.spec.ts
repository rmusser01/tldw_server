import { expect, test } from '@playwright/test'
import path from 'node:path'
import { launchWithExtension } from './utils/extension'
import { grantHostPermission } from './utils/permissions'
import { startHistoryServer, historySeedConfig, seedHistory } from './utils/history-selection'

test('side panel preserves the keyboard reading position across a long saved chat', async () => {
  const server = await startHistoryServer()
  try {
    const { context, page, optionsUrl, extensionId, openSidepanel } = await launchWithExtension(
      path.resolve('build/chrome-mv3'), { seedConfig: historySeedConfig(server.url) }
    )
    try {
      expect(await grantHostPermission(context, extensionId, `${server.url}/*`)).toBe(true)
      await page.goto(optionsUrl + '#/chat')
      await expect(page.getByTestId('chat-input')).toBeVisible()
      const historyId = await seedHistory(page, { count: 120 })
      const panel = await openSidepanel('/chat')
      await panel.setViewportSize({ width: 390, height: 780 })
      await panel.emulateMedia({ reducedMotion: 'reduce' })
      await expect(panel.getByTestId('chat-input')).toBeEditable()
      await panel.evaluate(id => {
        window.dispatchEvent(new CustomEvent('tldw:open-history', { detail: { historyId: id } }))
      }, historyId)

      const skip = panel.getByRole('link', { name: 'Skip to messages' })
      const log = panel.getByRole('log', { name: 'Chat messages' })
      await expect(skip).toBeAttached()
      await skip.press('Enter')
      await expect(log).toBeFocused()
      await expect(log).toHaveAttribute('aria-keyshortcuts', 'Alt+ArrowUp Alt+ArrowDown')
      await panel.keyboard.press('Alt+ArrowDown')
      const first = log.getByRole('article', { name: 'User message 1 of 120', exact: true })
      await expect(first).toBeFocused()
      await expect(first).toBeInViewport()
      await expect(first.getByRole('heading', { level: 2, name: /^You/ })).toHaveCount(1)

      const last = log.getByRole('article', { name: /^Assistant message 120 of 120/ })
      await expect(last).toHaveCount(0)
      await panel.getByTestId('chat-messages').evaluate(el => { el.scrollTop = el.scrollHeight })
      await expect(last).toBeInViewport()
      await expect(first).toBeFocused()
      await panel.keyboard.press('Alt+ArrowDown')
      const second = log.getByRole('article', { name: /^Assistant message 2 of 120/ })
      await expect(second).toBeFocused()
      await expect(second).toBeInViewport()
      await expect(second.getByRole('heading', { level: 2, name: /^Reply from / })).toHaveCount(1)
      await expect(second.getByRole('heading', { level: 3, name: 'Answer 1' })).toBeVisible()
      await expect(second.getByRole('heading', { level: 4, name: 'Details 1' })).toBeVisible()
      await panel.keyboard.press('Alt+ArrowUp')
      await expect(first).toBeFocused()

      await skip.press('Enter')
      await panel.keyboard.press('Alt+ArrowUp')
      await expect(last).toBeFocused()
      await expect(last).toBeInViewport()
      const composer = panel.getByTestId('chat-input')
      await composer.fill('Keep this draft')
      await composer.press('Alt+ArrowUp')
      await expect(composer).toBeFocused()
      await expect(composer).toHaveValue('Keep this draft')
    } finally {
      await context.close()
    }
  } finally {
    await server.close()
  }
})
