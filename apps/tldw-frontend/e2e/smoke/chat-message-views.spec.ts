import { expect, test, type Page } from '@playwright/test';
import AxeBuilder from '@axe-core/playwright';
import type { useStoreMessageOption } from '../../../packages/ui/src/store/option';

const prepare = async (page: Page, theme: string) => {
  await page.route('http://127.0.0.1:8000/**', route => route.fulfill({status:503,contentType:'application/json',body:'{"detail":"Offline preview"}'}));
  await page.route('**/api/v1/llm/models/metadata**', route => route.fulfill({status:200,contentType:'application/json',body:'{"models":[]}'}));
  await page.route('**/api/v1/llm/providers**', route => route.fulfill({status:200,contentType:'application/json',body:'{"providers":[]}'}));
  await page.addInitScript(theme => {
    localStorage.setItem('theme', theme);
    localStorage.setItem('assistant_setup_dismissed','true');
    localStorage.setItem('__tldw_first_run_complete','true');
    localStorage.setItem('__tldw_test_bypass','true');
    localStorage.setItem('playgroundChatContextRailVisible','false');
    localStorage.setItem('playgroundChatRuntimeRailVisible','false');
    localStorage.setItem('tldwConfig',JSON.stringify({serverUrl:'http://127.0.0.1:8000',authMode:'single-user',apiKey:'THIS-IS-A-SECURE-KEY-123-FAKE-KEY'}));
  },theme);
  await page.goto('/chat',{waitUntil:'domcontentloaded'});
  await expect(page.getByTestId('chat-input')).toBeVisible({timeout:60000});
  const exitFocus = page.getByRole('button', { name: /Exit focus/i });
  if (await exitFocus.isVisible()) await exitFocus.click();
  await expect(page.getByRole('combobox', { name: 'Message view', exact: true })).toBeVisible();
  await page.evaluate(() => {
    const store=(window as unknown as {__tldw_useStoreMessageOption: typeof useStoreMessageOption}).__tldw_useStoreMessageOption;
    store.getState().setMessages([
      {id:'example-question',isBot:false,role:'user',name:'You',createdAt:1792785600000,sources:[],message:'Synthetic preview: What should we verify before using these sources in a research brief?'},
      {id:'example-answer',isBot:true,role:'assistant',name:'Example assistant',modelName:'Example model',createdAt:1792785610000,message:'## Check the evidence first\n\nStart with the **original publication**, then compare its claims with an independent source. Keep the distinction between a documented finding and your interpretation visible.\n\n| Check | What to look for |\n| --- | --- |\n| Provenance | Author, publication date, and original data |\n| Corroboration | An independent account of the same claim |\n\nA useful next step is to collect the passages that support the brief, then note any unresolved disagreement.',sources:[{name:'Example field notes',url:'https://example.com/field-notes',content:'Synthetic source used for interface preview.'},{name:'Example research methods',url:'https://example.com/methods',content:'Synthetic source used for interface preview.'}],generationInfo:{usage:{prompt_tokens:1280,completion_tokens:342,total_tokens:1622}}}
    ]);
  });
  await expect(page.getByText('Check the evidence first',{exact:true})).toBeVisible();
  await page.evaluate(async()=>{await document.fonts.ready;await new Promise(requestAnimationFrame);await new Promise(requestAnimationFrame)});
};

const chooseView = async (page: Page, label: string) => {
  const picker = page.getByRole('combobox', { name: 'Message view', exact: true });
  await picker.press('ArrowDown');
  await page.getByRole('option', { name: new RegExp(`^${label}`) }).click();
  await expect(picker).toHaveAttribute('aria-expanded', 'false');
};

for (const width of [1440, 390]) {
  for (const theme of ['light', 'dark']) {
    for (const [view, label] of [['transcript', 'Transcript'], ['conversation', 'Roleplay'], ['research', 'Research']]) {
      test(`${view} ${width} ${theme}`, async ({ page }, info) => {
        const errors: string[] = [];
        page.on('pageerror', error => errors.push(error.message));
        await page.setViewportSize({ width, height: width === 390 ? 844 : 1000 });
        await prepare(page, theme);
        if (view !== 'transcript') await chooseView(page, label);
        const answer = page.locator('[data-testid="chat-message"][data-role="assistant"]');
        await expect(answer).toHaveAttribute('data-message-view', view);
        const table = answer.getByRole('table');
        await expect(table).toBeVisible();
        if (width < 400) {
          await expect(table).toHaveCSS('display', 'block');
          await expect(table.getByRole('columnheader', { name: 'What to look for' })).toBeAttached();
          const cell = table.getByRole('cell', { name: 'An independent account of the same claim' });
          await expect(cell).toBeVisible();
          expect(await cell.evaluate(element => getComputedStyle(element, '::before').content))
            .toContain('What to look for');
          await expect.poll(() => table.evaluate(element => {
            const region = element.closest('[role="region"]')!;
            return region.scrollWidth - region.clientWidth;
          })).toBeLessThanOrEqual(1);
          const axe = await new AxeBuilder({ page }).include('[data-testid="table-scroll-region"]').analyze();
          expect(axe.violations).toEqual([]);
          await table.screenshot({ path: info.outputPath(`table-${view}-${width}-${theme}.png`), animations: 'disabled' });
        }
        if (width === 1440) {
          await expect(table).toHaveCSS('display', 'table');
          await expect.poll(() => table.evaluate(element => {
            const frame = element.closest('[role="region"]');
            const width = element.getBoundingClientRect().width;
            return frame && width > 0
              ? Math.abs(frame.getBoundingClientRect().width - width)
              : Infinity;
          })).toBeLessThanOrEqual(2);
        }
        await expect(page.getByTestId('message-sources').getByRole('button', { name: /2 sources/ })).toHaveAttribute('aria-expanded', String(view === 'research'));
        if (view === 'research') {
          await expect(answer.getByText(/1280 prompt/)).toContainText('1622 tokens');
          await expect(answer.getByText('Example field notes', { exact: true })).toBeVisible();
        }
        expect(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth)).toBe(true);
        const axe = await new AxeBuilder({ page }).include('[data-testid="chat-message"]').analyze();
        expect(axe.violations).toEqual([]);
        expect(errors).toEqual([]);
        await answer.evaluate(element => {
          let parent = element.parentElement;
          while (parent) {
            if (getComputedStyle(parent).overflowY === 'auto') { parent.scrollTop = 0; break; }
            parent = parent.parentElement;
          }
        });
        await page.mouse.move(0, 0);
        await page.screenshot({ path: info.outputPath(`${view}-${width}-${theme}.png`), animations: 'disabled' });
        if (view === 'research') {
          const feedback = answer.locator('[data-source-feedback]').first();
          await feedback.scrollIntoViewIfNeeded();
          const targets = await feedback.locator('button').evaluateAll(buttons => buttons.map(button => button.getBoundingClientRect().height));
          expect(targets.every(height => height >= 44)).toBe(true);
          await page.screenshot({ path: info.outputPath(`${view}-${width}-${theme}-sources.png`), animations: 'disabled' });
        }
      });
    }
  }
}

test('Markdown table reflow switches at 400 pixels of reading space', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 1000 });
  await prepare(page, 'light');
  const region = page.getByRole('region', { name: 'Table: Check, What to look for' });
  const table = region.getByRole('table');
  await expect(table).toHaveCSS('display', 'table');

  await region.evaluate(element => { element.style.width = '399px'; });
  expect(await region.evaluate(element => element.clientWidth)).toBe(399);
  await expect(table).toHaveCSS('display', 'block');
  await expect(table.getByRole('columnheader', { name: 'What to look for' })).toBeAttached();
  const cell = table.getByRole('cell', { name: 'An independent account of the same claim' });
  await expect(cell).toBeVisible();
  expect(await cell.evaluate(element => getComputedStyle(element, '::before').content))
    .toContain('What to look for');

  await region.evaluate(element => { element.style.width = '400px'; });
  expect(await region.evaluate(element => element.clientWidth)).toBe(400);
  await expect(table).toHaveCSS('display', 'table');
});

test('switching views preserves messages, drafts and explicit source disclosure', async ({ page }) => {
  await prepare(page, 'light');
  const input = page.getByTestId('chat-input');
  await input.fill('An unfinished follow-up');
  const before = await page.evaluate(() => (window as unknown as { __tldw_useStoreMessageOption: typeof useStoreMessageOption }).__tldw_useStoreMessageOption.getState().messages);
  await chooseView(page, 'Research');
  const sources = page.getByTestId('message-sources').getByRole('button', { name: /2 sources/ });
  await sources.click();
  await expect(sources).toHaveAttribute('aria-expanded', 'false');
  await chooseView(page, 'Roleplay');
  await chooseView(page, 'Research');
  await expect(sources).toHaveAttribute('aria-expanded', 'false');
  await expect(input).toHaveValue('An unfinished follow-up');
  const after = await page.evaluate(() => (window as unknown as { __tldw_useStoreMessageOption: typeof useStoreMessageOption }).__tldw_useStoreMessageOption.getState().messages);
  expect(after).toEqual(before);
  await page.reload();
  await expect(page.getByRole('combobox', { name: 'Message view', exact: true })).toBeVisible();
  await expect(page.getByRole('combobox', { name: 'Message view', exact: true }).locator('..')).toContainText('Research');
});

test('message view options stay on screen with reduced motion', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.setViewportSize({ width: 390, height: 844 });
  await prepare(page, 'light');
  await page.getByRole('combobox', { name: 'Message view', exact: true }).press('ArrowDown');
  const roleplay = page.getByRole('option', { name: /^Roleplay/ });
  await expect(roleplay).toBeInViewport({ ratio: 1 });
  await roleplay.click();
  await expect(page.locator('[data-testid="chat-message"][data-role="assistant"]')).toHaveAttribute('data-message-view', 'conversation');
});

test('cancelling a Temporary chat discard keeps the messages and draft', async ({ page }) => {
  await prepare(page, 'light');
  await page.evaluate(() => {
    const store = (window as unknown as { __tldw_useStoreMessageOption: typeof useStoreMessageOption }).__tldw_useStoreMessageOption;
    store.getState().setTemporaryChat(true);
  });
  const input = page.getByTestId('chat-input');
  await input.fill('Keep this temporary draft');
  let confirmation = '';
  page.once('dialog', async dialog => {
    confirmation = dialog.message();
    await dialog.dismiss();
  });
  await page.getByRole('button', { name: 'New saved chat', exact: true }).click();
  expect(confirmation).toContain('Discard this Temporary chat?');
  expect(confirmation).toContain('Cancel keeps it on this device');
  await expect(page.getByText('Check the evidence first', { exact: true })).toBeVisible();
  await expect(input).toHaveValue('Keep this temporary draft');
  await expect(page.getByTestId('chat-header-persistence-badge')).toHaveAttribute('data-persistence-kind', 'temporary');
});

test('compatibility headings stay below the speaker across message views', async ({ page }) => {
  await page.addInitScript(() => localStorage.setItem('chatRichTextMode', JSON.stringify('st_compat')));
  await prepare(page, 'light');
  await page.evaluate(() => {
    const store = (window as unknown as { __tldw_useStoreMessageOption: typeof useStoreMessageOption }).__tldw_useStoreMessageOption;
    const [question, answer] = store.getState().messages;
    store.getState().setMessages([question, {
      ...answer,
      message: '<div role="heading" aria-level="1">Reply summary</div>\n\n#### Supporting evidence',
    }]);
  });
  const log = page.getByRole('log', { name: 'Chat messages' });
  const reply = log.getByRole('article', { name: /^Assistant message 2 of 2/ });
  for (const view of ['Transcript', 'Roleplay', 'Research']) {
    if (view !== 'Transcript') await chooseView(page, view);
    await page.getByRole('link', { name: 'Skip to messages' }).press('Enter');
    await expect(log).toBeFocused();
    await page.keyboard.press('Alt+ArrowUp');
    await expect(reply).toBeFocused();
    await expect(reply.getByRole('heading', { level: 2 })).toHaveCount(1);
    await expect(reply.getByRole('heading', { name: 'Reply summary', level: 3 })).toBeVisible();
    await expect(reply.getByRole('heading', { name: 'Supporting evidence', level: 4 })).toBeVisible();
  }
});

async function seedLongChat(page: Page) {
  await page.evaluate(() => {
    const store = (window as unknown as { __tldw_useStoreMessageOption: typeof useStoreMessageOption }).__tldw_useStoreMessageOption;
    const [question, answer] = store.getState().messages;
    store.getState().setMessages(Array.from({ length: 120 }, (_, index) => ({
      ...(index % 2 ? answer : question),
      id: 'turn-' + index,
      message: index % 2 ? '# Evidence ' + index + '\n\n## Details ' + index : 'Question ' + index,
      createdAt: 1792785600000 + index * 1000,
      sources: [],
      metadataExtra: index % 2 ? { model_id: 'tldw:recorded-model' } : undefined
    })));
  });
}

test('keyboard readers can enter either end of a virtualized chat and follow its outline', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.setViewportSize({ width: 390, height: 844 });
  await prepare(page, 'light');
  await seedLongChat(page);

  const skip = page.getByRole('link', { name: 'Skip to messages' });
  const log = page.getByRole('log', { name: 'Chat messages' });
  const enter = async () => {
    await skip.focus();
    await skip.press('Enter');
    await expect(log).toBeFocused();
    await expect(log).toHaveAttribute('aria-keyshortcuts', 'Alt+ArrowUp Alt+ArrowDown');
  };
  await enter();
  await page.keyboard.press('Alt+ArrowUp');
  const last = log.getByRole('article', { name: 'Assistant message 120 of 120, model recorded-model', exact: true });
  await expect(last).toBeFocused();
  await expect(last).toBeInViewport();
  await expect(last.getByRole('heading', { level: 2, name: /^Reply from .+, / })).toHaveCount(1);
  await expect(last.getByRole('heading', { level: 3, name: 'Evidence 119' })).toBeVisible();
  await expect(last.getByRole('heading', { level: 4, name: 'Details 119' })).toBeVisible();

  const first = log.getByRole('article', { name: 'User message 1 of 120', exact: true });
  await expect(first).toHaveCount(0);
  await enter();
  await page.keyboard.press('Alt+ArrowDown');
  await expect(first).toBeFocused();
  await expect(first).toBeInViewport();
  await expect(first.getByRole('heading', { level: 2, name: /^You, / })).toHaveCount(1);

  // Scrolling away must not drop focus on the body when the window recycles rows.
  await log.evaluate(element => {
    const viewport = element.closest('.overflow-y-auto');
    if (!viewport) throw new Error('Missing transcript scroll container');
    viewport.scrollTop = viewport.scrollHeight;
  });
  await expect(last).toBeInViewport();
  await expect(first).toBeFocused();
  await page.keyboard.press('Alt+ArrowDown');
  const second = log.getByRole('article', { name: 'Assistant message 2 of 120, model recorded-model' });
  await expect(second).toBeFocused();
  await expect(second).toBeInViewport();
  await page.keyboard.press('Alt+ArrowUp');
  await expect(first).toBeFocused();
  const composer = page.getByTestId('chat-input');
  await composer.fill('Keep this draft');
  await composer.press('Alt+ArrowUp');
  await expect(composer).toBeFocused();
  await expect(composer).toHaveValue('Keep this draft');
});

function observeCompletions(page: Page) {
  return page.getByTestId('live-announcer-polite').evaluateHandle(region => {
    const messages: string[] = [];
    const observer = new MutationObserver(records => {
      for (const record of records) {
        for (const node of record.addedNodes) {
          if (node.textContent === 'Response complete') messages.push(node.textContent);
        }
      }
    });
    observer.observe(region, { childList: true });
    return { messages, observer };
  });
}

test('reading earlier turns during a stream keeps focus and announces completion once', async ({ page }) => {
  await page.emulateMedia({ reducedMotion: 'reduce' });
  await page.setViewportSize({ width: 390, height: 844 });
  await prepare(page, 'light');
  await seedLongChat(page);
  const log = page.getByRole('log', { name: 'Chat messages' });
  const first = log.getByRole('article', { name: 'User message 1 of 120', exact: true });
  const announcements = await observeCompletions(page);
  const completions = () => announcements.evaluate(state => state.messages.length);
  const updateReply = (streaming: boolean) => page.evaluate(active => {
    const store = (window as unknown as { __tldw_useStoreMessageOption: typeof useStoreMessageOption }).__tldw_useStoreMessageOption;
    const messages = [...store.getState().messages];
    messages[119] = { ...messages[119], message: active ? 'Streaming answer' : 'Final answer' };
    store.setState({ streaming: active, messages });
  }, streaming);

  await log.focus();
  await page.keyboard.press('Alt+ArrowUp');
  await updateReply(true);
  await expect(log.getByText('Streaming answer', { exact: true })).toBeInViewport();
  await log.focus();
  await page.keyboard.press('Alt+ArrowDown');
  await expect(first).toBeFocused();
  await expect(first).toBeInViewport();
  await expect(log.getByText('Streaming answer', { exact: true })).toBeAttached();
  await expect(log.getByText('Streaming answer', { exact: true })).not.toBeInViewport();
  expect(await completions()).toBe(0);

  await updateReply(false);
  await expect.poll(completions).toBe(1);
  await expect(log.getByText('Final answer', { exact: true })).toHaveCount(0);
  await expect(first).toBeFocused();
  await expect(first).toBeInViewport();
  await log.focus();
  await page.keyboard.press('Alt+ArrowUp');
  await expect(log.getByText('Final answer', { exact: true })).toBeInViewport();
  expect(await completions()).toBe(1);
  await announcements.evaluate(state => state.observer.disconnect());
});

test('only a settled answer announces completion and the draft keeps focus', async ({ page }) => {
  await prepare(page, 'light');
  const composer = page.getByTestId('chat-input');
  const log = page.getByRole('log', { name: 'Chat messages' });
  await composer.fill('Keep this draft');
  const polite = page.getByTestId('live-announcer-polite');
  const cues = await observeCompletions(page);
  // A request may end during preparation, while the saved answer is still last.
  const setActivity = (streaming: boolean, isProcessing: boolean) =>
    page.evaluate(flags => {
      const store = (window as unknown as { __tldw_useStoreMessageOption: typeof useStoreMessageOption }).__tldw_useStoreMessageOption;
      store.setState(flags);
    }, { streaming, isProcessing });
  await setActivity(true, false);
  await expect(log).toHaveAttribute('aria-busy', 'true');
  await setActivity(false, true);
  await expect(log).toHaveAttribute('aria-busy', 'true');
  await setActivity(false, false);
  await expect(log).not.toHaveAttribute('aria-busy', 'true');
  await expect(composer).toBeFocused();
  expect(await cues.evaluate(state => state.messages)).toEqual([]);

  for (const outcome of ['empty', 'sources', 'stopped', 'answer'] as const) {
    await page.evaluate(id => {
      const store = (window as unknown as { __tldw_useStoreMessageOption: typeof useStoreMessageOption }).__tldw_useStoreMessageOption;
      const [question, reply] = store.getState().messages;
      store.setState({ streaming: true, messages: [question, { ...reply, id, message: '▋', generationInfo: undefined }] });
    }, outcome);
    await expect(log).toHaveAttribute('aria-busy', 'true');
    const message = { empty: '', sources: 'Check the selected sources.', stopped: 'Partial answer', answer: 'Finished answer' }[outcome];
    await page.evaluate(({ outcome, message }) => {
      const store = (window as unknown as { __tldw_useStoreMessageOption: typeof useStoreMessageOption }).__tldw_useStoreMessageOption;
      const [question, reply] = store.getState().messages;
      const generationInfo = outcome === 'sources'
        ? { mode: 'rag', grounded: false, reason: 'selected_source_retrieval_failed' }
        : outcome === 'stopped' ? { interrupted: true, stopped: true } : undefined;
      store.setState({ streaming: false, messages: [question, { ...reply, message, generationInfo }] });
    }, { outcome, message });
    await expect(log).not.toHaveAttribute('aria-busy', 'true');
    await expect(log).toContainText(message || 'No response text was returned.');
    await expect(composer).toBeFocused();
    await expect(composer).toHaveValue('Keep this draft');
    if (outcome !== 'answer') expect(await cues.evaluate(state => state.messages)).toEqual([]);
  }
  await expect.poll(() => cues.evaluate(state => state.messages)).toEqual(['Response complete']);
  expect(await polite.ariaSnapshot()).toContain('Response complete');
  await cues.evaluate(state => state.observer.disconnect());
});

test('composing a search keeps the chat search field open until the candidate is committed', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await prepare(page, 'light');
  const trigger = page.getByRole('button', { name: 'Search this chat', exact: true });
  await trigger.click();
  const input = page.getByRole('textbox', { name: 'Search messages in this chat' });
  await expect(input).toBeFocused();
  await input.dispatchEvent('compositionstart');
  await input.fill('original publication');
  for (const key of ['Enter', 'Escape']) {
    const keptDefault = await input.evaluate((element, key) =>
      element.dispatchEvent(new KeyboardEvent('keydown', { key, keyCode: 229, bubbles: true, cancelable: true })), key);
    expect(keptDefault).toBe(true);
    await expect(input).toBeFocused();
  }
  await input.dispatchEvent('compositionend', { data: 'original publication' });
  await expect(page.getByRole('log').locator('mark').filter({ hasText: 'original publication' })).toBeVisible();
  await input.press('Escape');
  await expect(input).toBeHidden();
  await expect(trigger).toBeFocused();
});
