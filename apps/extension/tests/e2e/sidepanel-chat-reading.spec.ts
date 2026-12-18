import { checkFootnoteNavigation, checkWorkspaceHistory, checkWorkspaceLandmarks, workspaceItems } from './utils/workspace-history'
import AxeBuilder from '@axe-core/playwright'
import { expect, test, type Page } from '@playwright/test'
import path from 'node:path'
import { launchWithExtension } from './utils/extension'
import { grantHostPermission } from './utils/permissions'
import { checkNarrowDraft } from './utils/workspace-composer'
import { startHistoryServer, historySeedConfig, historyUrl, readStore, seedHistory } from './utils/history-selection'

async function checkAccessibility(panel: Page) {
  const { violations } = await new AxeBuilder({ page: panel })
    .withTags(['wcag2a', 'wcag2aa', 'wcag21a', 'wcag21aa', 'wcag22aa', 'best-practice'])
    .analyze()
  const blocking = violations.filter(v => v.impact === 'serious' || v.impact === 'critical')
  expect(blocking.map(v => ({ rule: v.id, targets: v.nodes.map(node => node.target) }))).toEqual([])
}

function observeAnnouncements(panel: Page) {
  return panel.evaluateHandle(() => {
    const messages: string[] = []
    const observer = new MutationObserver(records => {
      for (const record of records) {
        for (const node of record.addedNodes) messages.push(node.textContent ?? '')
      }
    })
    const regions = document.querySelectorAll('[data-testid="live-announcer-polite"], [data-testid="chat-reply-announcer"]')
    if (!regions.length) throw new Error('Missing Chat live region')
    for (const region of regions) observer.observe(region, { childList: true, subtree: true })
    return { messages, observer }
  })
}

type Surface = 'side panel' | 'full-page Chat'

async function checkWorkspaceFit(panel: Page, surface: Surface) {
  const sidePanel = surface === 'side panel'
  const composer = panel.getByTestId(sidePanel ? 'sidepanel-composer-dock' : 'composer-toolbar')
  await panel.evaluate(async () => { await document.fonts.ready })
  for (const width of sidePanel ? [320, 390] : [1920, 1440, 1024, 768, 320, 390]) {
    await panel.setViewportSize({ width, height: 780 })
    await expect(composer).toBeVisible()
    await expect(panel.getByRole('main')).toHaveCount(1)
    await expect(panel.getByRole('heading', { level: 1 })).toHaveCount(1)
    await expect.poll(() => composer.evaluate(el => ({
      page: document.documentElement.scrollWidth - window.innerWidth,
      composer: el.scrollWidth - el.clientWidth
    })), { message: `${surface} horizontal overflow at ${width}px` }).toEqual({ page: 0, composer: 0 })
  }
}

test('side panel Compact rows preserves the current chat and search at phone width', async () => {
  const server = await startHistoryServer()
  try {
    const { context, extensionId, openSidepanel } = await launchWithExtension(
      path.resolve('build/chrome-mv3'),
      { seedConfig: { ...historySeedConfig(server.url), ff_workspaceListDensity: true } }
    )
    try {
      expect(await grantHostPermission(context, extensionId, server.url + '/*')).toBe(true)
      const panel = await openSidepanel('/chat')
      await panel.setViewportSize({ width: 320, height: 780 })
      await expect(panel.getByTestId('chat-input')).toBeEditable()
      await panel.getByRole('button', { name: /Open sidebar|Expand sidebar/i }).click()
      const sidebar = panel.getByTestId('sidepanel-chat-sidebar')
      await expect(sidebar).toBeInViewport({ ratio: 1 })
      const current = sidebar.locator('button[aria-current="true"]')
      const label = await current.getAttribute('title')
      expect(label).toBeTruthy()
      const search = sidebar.getByTestId('sidepanel-sidebar-search')
      await search.fill(label!)
      const toggle = sidebar.getByRole('button', { name: 'Compact rows' })
      await expect(toggle).toHaveAttribute('aria-pressed', 'false')
      const height = () => current.evaluate(el => el.parentElement!.getBoundingClientRect().height)
      const initial = await height()
      await toggle.press('Space')
      await expect(toggle).toBeFocused()
      await expect(toggle).toHaveAttribute('aria-pressed', 'true')
      await expect.poll(height).toBeLessThan(initial)
      await expect(search).toHaveValue(label!)
      await expect(current).toHaveAttribute('title', label!)
      expect(await sidebar.evaluate(el => el.scrollWidth - el.clientWidth)).toBe(0)
      await toggle.press('Enter')
      await expect.poll(height).toBe(initial)

      const cdp = await context.newCDPSession(panel)
      await cdp.send('Emulation.setTouchEmulationEnabled', { enabled: true })
      await expect.poll(() => panel.evaluate(() => matchMedia('(pointer: coarse)').matches)).toBe(true)
      const row = current.locator('..')
      const buttons = row.getByRole('button')
      for (const compact of [false, true]) {
        if (compact) await toggle.click()
        await expect(toggle).toHaveAttribute('aria-pressed', String(compact))
        await expect(buttons).toHaveCount(4)
        const targets = await buttons.evaluateAll(items => items.map(item => {
          const { width, height } = item.getBoundingClientRect()
          return Math.min(width, height)
        }))
        expect(Math.min(...targets)).toBeGreaterThanOrEqual(44)
        expect(await current.locator('span.truncate').first().evaluate(el => el.clientWidth)).toBeGreaterThan(0)
        expect(await row.evaluate(el => el.scrollWidth - el.clientWidth)).toBe(0)
      }
      await sidebar.getByRole('button', { name: 'Select chats', exact: true }).click()
      const checkbox = row.getByRole('checkbox')
      const target = await checkbox.evaluate(input =>
        (input.closest('label') ?? input).getBoundingClientRect().toJSON()
      )
      expect(Math.min(target.width, target.height)).toBeGreaterThanOrEqual(44)
      await cdp.send('Input.dispatchTouchEvent', {
        type: 'touchStart', touchPoints: [{ x: target.x + 3, y: target.y + 3 }]
      })
      await cdp.send('Input.dispatchTouchEvent', { type: 'touchEnd', touchPoints: [] })
      await expect(checkbox).toBeChecked()
    } finally {
      await context.close()
    }
  } finally {
    await server.close()
  }
})

async function withSavedWorkspace(theme: 'light' | 'dark', run: (page: Page, optionsUrl: string) => Promise<void>) {
  const server = await startHistoryServer({ native: true, workspaceItems })
  try {
    const { context, extensionId, page, optionsUrl } = await launchWithExtension(
      path.resolve('build/chrome-mv3'), {
        seedConfig: {
          ...historySeedConfig(server.url), theme: JSON.stringify(theme), ff_workspaceTitle: true, ff_workspaceSaveDetails: true,
          ff_workspaceFilterChips: true, ff_workspaceListDensity: true, ff_workspaceNewMenu: true
        }
      }
    )
    try {
      expect(await grantHostPermission(context, extensionId, server.url + '/*')).toBe(true)
      await run(page, optionsUrl)
    } finally {
      await context.close()
    }
  } finally {
    await server.close()
  }
}

for (const workspace of ['Notes', 'Chat'] as const) {
  test(`${workspace} keeps saved item links and titles through reload, Back and Forward`, async () => {
    await withSavedWorkspace('light', (page, url) => checkWorkspaceHistory(page, workspace, url))
  })

  for (const theme of ['light', 'dark'] as const) {
    test(`${workspace} skip links preserve the saved route in ${theme} mode`, async () => {
      await withSavedWorkspace(theme, async (page, url) => {
        const notes = workspace === 'Notes'
        const savedUrl = url + (notes ? '#/notes?note=coast' : '#/chat?chat=coast')
        await page.addInitScript(value => localStorage.setItem('theme', value), theme)
        await page.goto(savedUrl)
        if (notes) {
          await expect(page.getByRole('textbox', { name: 'Note content' })).toHaveValue('Measure the tide')
        } else {
          await expect(page.getByRole('article').filter({ hasText: 'Measure the tide' })).toBeVisible()
        }
        await checkWorkspaceLandmarks(page, notes, theme, savedUrl)
      })
    })
  }
}

for (const surface of ['casual', 'pro', 'full page'] as const) {
  test(`Chat (${surface}) keeps a long draft through phone reflow`, async () => {
    const server = await startHistoryServer()
    try {
      const { context, extensionId, openSidepanel, page, optionsUrl } = await launchWithExtension(
        path.resolve('build/chrome-mv3'), {
          seedConfig: {
            ...historySeedConfig(server.url), ff_workspaceTitle: true, ff_workspaceSaveDetails: true,
            ff_workspaceFilterChips: true, ff_workspaceListDensity: true, ff_workspaceNewMenu: true
          },
          seedLocalStorage: { 'tldw-ui-mode': JSON.stringify({ state: { mode: surface === 'casual' ? 'casual' : 'pro' }, version: 1 }) }
        }
      )
      try {
        expect(await grantHostPermission(context, extensionId, server.url + '/*')).toBe(true)
        if (surface === 'full page') await page.goto(optionsUrl + '#/chat')
        await checkNarrowDraft(surface === 'full page' ? page : await openSidepanel('/chat'), surface)
      } finally {
        await context.close()
      }
    } finally {
      await server.close()
    }
  })
}

for (const surface of ['side panel', 'full-page Chat'] as const) {
  for (const theme of ['dark', 'light'] as const) {
    test(`${surface} preserves the keyboard reading position across a long saved chat in ${theme} mode`, async () => {
      await checkSavedChat(surface, theme)
    })
  }

  test(`${surface} announces only the settled follow-up after stopping a stream`, async () => {
    await checkStreaming(surface)
  })
}

async function checkStreaming(surface: Surface) {
  const server = await startHistoryServer()
  try {
    const { context, extensionId, openSidepanel, page, optionsUrl } = await launchWithExtension(
      path.resolve('build/chrome-mv3'), { seedConfig: historySeedConfig(server.url) }
    )
    try {
      expect(await grantHostPermission(context, extensionId, `${server.url}/*`)).toBe(true)
      if (surface === 'full-page Chat') await page.goto(optionsUrl + '#/chat')
      const panel = surface === 'side panel' ? await openSidepanel('/chat') : page
      await panel.setViewportSize({ width: 390, height: 780 })
      const composer = panel.getByTestId('chat-input')
      const log = panel.getByRole('log', { name: 'Chat messages' })
      await expect(composer).toBeEditable()
      const region = panel.getByTestId('live-announcer-polite')
      const announcements = await observeAnnouncements(panel)
      const completionCount = () => announcements.evaluate(({ messages }) =>
        messages.filter(text => text.trim() === 'Response complete').length
      )
      for (const stop of [true, false]) {
        const partial = stop ? 'Interrupted opening' : 'Follow-up opening'
        const firstDelta = stop ? partial : '# Evidence\n\n## Details\n\n' + partial
        const stream = server.holdNext('POST', '/api/v1/chat/completions', firstDelta)
        try {
          await composer.fill(stop ? 'Start a long reply' : 'Answer again')
          await composer.press('Enter')
          await expect(log).toContainText(partial)
          await expect(log).toHaveAttribute('aria-busy', 'true')
          await expect(composer).toBeFocused()
          expect(await completionCount()).toBe(0)
          if (stop) {
            const stopId = surface === 'side panel' ? 'chat-stop-streaming' : 'chat-message-stop-streaming'
            await panel.getByTestId(stopId).click()
            await expect(log).toContainText('Stopped')
          } else {
            await composer.fill('Keep this draft')
          }
        } finally {
          stream.release()
        }
        await expect(log).not.toHaveAttribute('aria-busy', 'true')
        await stream.responseSettled
        if (stop) {
          // A fresh full-page chat attaches its saved history after Stop clears aria-busy.
          if (surface === 'full-page Chat') {
            await expect.poll(async () => {
              const saved = (await readStore(panel, 'messages')).find(row => row.content?.trim() === partial)
              return !!saved && (await readStore(panel, 'historySelections')).some(row =>
                row.conversation_id === saved.history_id && row.view.cursor.message_id === saved.id
              )
            }).toBe(true)
            await expect(log.getByRole('button', { name: 'Retry same model' })).toBeEnabled()
          }
          expect(await completionCount()).toBe(0)
        }
      }
      await expect(log).toContainText('Follow-up opening H1 deterministic reply')
      await expect(log.getByText(/H1 deterministic reply/)).toHaveCount(1)
      await expect.poll(completionCount).toBe(1)
      expect(await region.ariaSnapshot()).toContain('Response complete')
      await expect(composer).toBeFocused()
      await expect(composer).toHaveValue('Keep this draft')
      const reply = log.getByRole('article').filter({ hasText: 'H1 deterministic reply' })
      await expect(reply.getByRole('heading', { level: 2 })).toHaveCount(1)
      await expect(reply.getByRole('heading', { level: 3, name: 'Evidence' })).toBeVisible()
      await expect(reply.getByRole('heading', { level: 4, name: 'Details' })).toBeVisible()
      await expect(log).toHaveAttribute('aria-live', 'polite')
      await expect(log).toHaveAttribute('aria-relevant', 'additions')
      await expect(composer).toBeFocused()
      expect(await completionCount()).toBe(1)
      await announcements.evaluate(state => state.observer.disconnect())
    } finally {
      await context.close()
    }
  } finally {
    await server.close()
  }
}

async function checkSavedChat(surface: Surface, theme: 'dark' | 'light') {
  const server = await startHistoryServer()
  try {
    const { context, page, optionsUrl, extensionId, openSidepanel } = await launchWithExtension(
      path.resolve('build/chrome-mv3'), { seedConfig: { ...historySeedConfig(server.url), theme: JSON.stringify(theme) } }
    )
    try {
      expect(await grantHostPermission(context, extensionId, `${server.url}/*`)).toBe(true)
      await page.goto(optionsUrl + '#/chat')
      await expect(page.getByTestId('chat-input')).toBeVisible()
      const historyId = await seedHistory(page, {
        count: 120,
        replyMetadata: {
          1: { content: '# Answer 1\n\n## Details 1\n\nSource[^a]\n\n[^a]: Original study', generationInfo: { model: 'requested', routing: { resolved_model: 'tldw:routed' } } },
          119: {
            generationInfo: { resolved_model: 'older' },
            metadataExtra: { model_id: 'tldw:recorded', generation_status: 'error' }
          }
        }
      })
      // History can render before the composer is editable. Capture even transient
      // completion announcements during startup and across live region remounts.
      await context.addInitScript(value => {
        localStorage.setItem('theme', value)
        const selector = '[data-testid="live-announcer-polite"], [data-testid="chat-reply-announcer"]'
        const messages: string[] = []
        const observer = new MutationObserver(records => {
          for (const record of records) {
            for (const node of record.addedNodes) {
              if (record.target instanceof Element && record.target.closest(selector)) messages.push(node.textContent ?? '')
              else if (node instanceof Element) {
                if (node.matches(selector)) messages.push(node.textContent ?? '')
                for (const region of node.querySelectorAll(selector)) messages.push(region.textContent ?? '')
              }
            }
          }
        })
        observer.observe(document, { childList: true, subtree: true })
        Object.assign(window, { savedChatAnnouncements: { messages, observer } })
      }, theme)
      const phone = { width: 390, height: 780 }
      if (surface === 'full-page Chat') {
        await page.setViewportSize(phone)
        await page.goto(historyUrl(optionsUrl + '#/chat', historyId))
        await page.reload()
        await expect(page.getByRole('button', { name: 'Expand sidebar', exact: true })).toBeVisible()
      }
      const panel = surface === 'side panel' ? await openSidepanel('/chat') : page
      if (surface === 'side panel') await panel.setViewportSize(phone)
      await panel.emulateMedia({ reducedMotion: 'reduce' })
      await expect(panel.getByTestId('chat-input')).toBeEditable()
      await expect(panel.locator('html')).toHaveClass(new RegExp(`\\b${theme}\\b`))
      await expect(panel.getByTestId('live-announcer-polite')).toBeAttached()
      const cues = await panel.evaluateHandle(() => {
        const state = (window as Window & { savedChatAnnouncements?: { messages: string[], observer: MutationObserver } }).savedChatAnnouncements
        if (!state) throw new Error('Missing saved Chat announcement observer')
        return state
      })
      if (surface === 'side panel') {
        await panel.evaluate(id => {
          window.dispatchEvent(new CustomEvent('tldw:open-history', { detail: { historyId: id } }))
        }, historyId)
      }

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

      const last = log.getByRole('article', { name: 'Assistant message 120 of 120, model recorded', exact: true })
      await expect(last).toHaveCount(0)
      await log.evaluate(element => {
        const viewport = element.closest('[data-testid="chat-messages"], .overflow-y-auto')
        if (!viewport) throw new Error('Missing transcript scroll container')
        viewport.scrollTop = viewport.scrollHeight
      })
      await expect(last).toBeInViewport()
      await expect(first).toBeFocused()
      await panel.keyboard.press('Alt+ArrowDown')
      const second = log.getByRole('article', { name: 'Assistant message 2 of 120, model routed', exact: true })
      await expect(second).toBeFocused()
      await expect(second).toBeInViewport()
      await expect(second.getByTestId('message-model-badge')).toHaveText('routed')
      await expect(second.getByTestId('message-fallback-audit')).toContainText('Using: routed')
      await expect(second.getByRole('heading', { level: 2, name: /^Reply from / })).toHaveCount(1)
      await expect(second.getByRole('heading', { level: 3, name: 'Answer 1' })).toBeVisible()
      await expect(second.getByRole('heading', { level: 4, name: 'Details 1' })).toBeVisible()
      await checkAccessibility(panel)
      await panel.keyboard.press('Alt+ArrowUp')
      await expect(first).toBeFocused()
      await panel.keyboard.press('Alt+ArrowDown')
      await expect(second).toBeFocused()
      await checkFootnoteNavigation(second)
      await panel.keyboard.press('Alt+ArrowUp')
      await expect(second.locator('[data-footnote-ref]')).toBeFocused()

      await skip.press('Enter')
      await panel.keyboard.press('Alt+ArrowUp')
      await expect(last).toBeFocused()
      await expect(last).toBeInViewport()
      await expect(last.getByTestId('message-model-badge')).toHaveText('recorded')
      await expect(last.getByTestId('message-fallback-audit')).toHaveText('Using: recorded')
      await expect(last.getByText('Generation failed', { exact: true })).toBeVisible()
      await expect(last.getByRole('heading', { level: 3, name: 'Answer 119' })).toBeVisible()
      await checkWorkspaceFit(panel, surface)
      await checkAccessibility(panel)
      expect(await cues.evaluate(({ messages }) => messages.join(' '))).not.toContain('Response complete')
      const composer = panel.getByTestId('chat-input')
      await composer.fill('  /we')
      await expect(composer).toHaveAttribute('aria-activedescendant', /-option-0$/)
      await composer.evaluate((input: HTMLTextAreaElement) => input.setSelectionRange(3, 5))
      await composer.press('Escape')
      await expect(composer).toBeFocused()
      await expect(composer).toHaveValue('  /we')
      await expect(composer).not.toHaveAttribute('aria-controls')
      await expect(composer).not.toHaveAttribute('aria-activedescendant')
      expect(await composer.evaluate((input: HTMLTextAreaElement) =>
        [input.selectionStart, input.selectionEnd]
      )).toEqual([3, 5])
      await composer.press('w')
      await expect(composer).toHaveValue('  /w')
      await expect(composer).toHaveAttribute('aria-activedescendant', /-option-0$/)
      await skip.focus()
      await expect(skip).toBeFocused()
      await expect(composer).toHaveValue('  /w')
      await expect(composer).not.toHaveAttribute('aria-controls')
      await expect(composer).not.toHaveAttribute('aria-activedescendant')
      await expect(panel.getByRole('listbox', { name: 'Commands' })).toHaveCount(0)
      await composer.fill('Keep this draft')
      await composer.press('Alt+ArrowUp')
      await expect(composer).toBeFocused()
      await expect(composer).toHaveValue('Keep this draft')

      const completions = () => cues.evaluate(({ messages }) =>
        messages.filter(text => text.trim() === 'Response complete').length
      )
      const stream = server.holdNext('POST', '/api/v1/chat/completions', 'Offscreen opening')
      const start = log.getByRole('article', { name: 'User message 1 of 122', exact: true })
      try {
        await composer.fill('Summarize the earlier turns')
        await composer.press('Enter')
        await expect(log).toContainText('Offscreen opening')
        await expect(log).toHaveAttribute('aria-busy', 'true')
        await skip.press('Enter')
        await panel.keyboard.press('Alt+ArrowDown')
        await expect(start).toBeFocused()
        await expect(start).toBeInViewport()
        await expect(log.getByText('Offscreen opening', { exact: true })).not.toBeInViewport()
        expect(await completions()).toBe(0)
      } finally {
        stream.release()
      }
      await stream.responseSettled
      await expect.poll(completions).toBe(1)
      await expect(log).not.toContainText('H1 deterministic reply')
      await expect(start).toBeFocused()
      await expect(start).toBeInViewport()
      await skip.press('Enter')
      await panel.keyboard.press('Alt+ArrowUp')
      const finished = log.getByRole('article').filter({ hasText: 'H1 deterministic reply' })
      await expect(finished).toBeFocused()
      await expect(finished.getByText(/H1 deterministic reply/)).toBeInViewport()
      expect(await completions()).toBe(1)
      await cues.evaluate(state => state.observer.disconnect())
    } finally {
      await context.close()
    }
  } finally {
    await server.close()
  }
}
