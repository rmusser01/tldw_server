import { checkWorkspaceHistory, workspaceItems } from '../../../extension/tests/e2e/utils/workspace-history';
import { expect, test, type Page } from '@playwright/test';
import { seedWebStorage, startHistoryServer } from '../../../extension/tests/e2e/utils/history-selection';
import { checkNarrowDraft } from '../../../extension/tests/e2e/utils/workspace-composer';
import type { useStoreMessageOption } from '../../../packages/ui/src/store/option';
import { blockingViolations, formatAxeViolations, scanA11y, UX_RATCHET_AXE_TAGS } from '../utils/a11y';

const trials = ['Title', 'SaveDetails', 'FilterChips', 'ListDensity', 'NewMenu'] as const;
type WorkspaceFixture = {
  content?: string;
  title?: string;
  flags?: readonly (typeof trials)[number][];
};

async function setup(page: Page, {
  content = 'Recall the evidence', title = 'Workbench note', flags = trials,
}: WorkspaceFixture = {}) {
  const note = {
    id: 'test-note', title, content,
    version: 1, keywords: ['Research'], created_at: '2026-09-11T00:00:00Z',
    updated_at: '2026-09-11T00:00:00Z',
  };
  const responses: Record<string, unknown> = {
    'auth/me': { id: 1, username: 'demo', role: 'user', is_active: true },
    chats: { chats: [], total: 0 },
    notes: { items: [note], pagination: { total_items: 1 } },
    'notes/search': { notes: [note], total: 1 },
    'notes/test-note': note,
    'notes/keywords': { keywords: ['Research'], total: 1 },
    'llm/providers': { providers: [] },
    'llm/models/metadata': { models: [] },
  };
  await page.route('**/api/v1/**', route => {
    const path = new URL(route.request().url()).pathname.replace('/api/v1/', '').replace(/\/$/, '');
    return route.fulfill({ json: responses[path] ?? {} });
  });
  await page.addInitScript(flags => {
    if (sessionStorage.getItem('workspaceFixture')) return;
    sessionStorage.setItem('workspaceFixture', 'true');
    for (const flag of flags) localStorage.setItem('ff_workspace' + flag, 'true');
    for (const key of ['assistant_setup_dismissed', '__tldw_first_run_complete', '__tldw_test_bypass']) {
      localStorage.setItem(key, 'true');
    }
    localStorage.setItem('tldwConfig', JSON.stringify({
      serverUrl: 'http://127.0.0.1:8000', authMode: 'single-user',
      apiKey: 'THIS-IS-A-SECURE-KEY-123-FAKE-KEY',
    }));
  }, flags);
}

for (const flag of trials) {
  test(`workspace trial ${flag} works independently`, async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await setup(page, { flags: [flag] });
    const button = (name: string) => page.getByRole('button', { name, exact: true });
    const newMenu = button('New…');
    const density = button('Compact rows');
    if (flag === 'SaveDetails' || flag === 'FilterChips') {
      await page.goto('/chat', { waitUntil: 'domcontentloaded' });
      await expect(page.getByTestId('chat-input')).toBeEditable({ timeout: 60_000 });
      await expect(newMenu).toHaveCount(0);
      const status = button('History on');
      if (flag === 'SaveDetails') {
        await status.press('Enter');
        await expect(status).toHaveAttribute('aria-expanded', 'true');
        await expect(status).toHaveAccessibleDescription(/New messages can be stored in chat history/);
        await status.press('Escape');
        await expect(status).toHaveAttribute('aria-expanded', 'false');
        await expect(status).toBeFocused();
        return;
      }
      await expect(status).toHaveCount(0);
      await button('Expand sidebar').click();
      const filter = page.getByRole('combobox', { name: 'Chat type filter' });
      await filter.press('Enter');
      await expect(filter).toHaveAttribute('aria-expanded', 'true');
      for (let step = 0; step < 3; step++) await page.keyboard.press('ArrowDown');
      await page.keyboard.press('Enter');
      const remove = button('Remove filter Archived');
      await remove.press('Enter');
      await expect(filter).toBeFocused();
      await expect(remove).toHaveCount(0);
      await expect(density).toHaveCount(0);
      return;
    }

    await page.goto('/notes', { waitUntil: 'domcontentloaded' });
    const row = button('Open note Workbench note');
    await row.press('Enter');
    await expect(row).toHaveAttribute('aria-current', 'true');
    const title = page.getByRole('heading', { name: 'Workbench note' }).getByRole('button');
    await expect(page.getByRole('textbox', { name: 'Note title' })).toHaveValue('Workbench note');
    await expect(page.getByRole('textbox', { name: 'Note content' })).toBeFocused();
    if (flag !== 'Title') await expect(title).toHaveCount(0);
    if (flag !== 'ListDensity') await expect(density).toHaveCount(0);
    if (flag !== 'NewMenu') await expect(newMenu).toHaveCount(0);
    if (flag === 'Title') {
      await title.press('Enter');
      await expect(page.getByRole('textbox', { name: 'Note title' })).toBeFocused();
    } else if (flag === 'ListDensity') {
      await density.press('Space');
      await expect(density).toHaveAttribute('aria-pressed', 'true');
      await expect(density).toBeFocused();
      await expect(row).toHaveAttribute('aria-current', 'true');
    } else {
      await newMenu.press('ArrowDown');
      await expect(page.getByRole('menuitem', { name: 'New note', exact: true })).toBeFocused();
      await page.keyboard.press('Escape');
      await expect(newMenu).toBeFocused();
      await expect(row).toHaveAttribute('aria-current', 'true');
    }
  });
}

test('New Chat waits for the note save before resetting the conversation once', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await setup(page);
  let release!: () => void;
  const saving = new Promise<void>(resolve => { release = resolve; });
  let written = '';
  await page.route('**/api/v1/notes/test-note**', async route => {
    if (!['PUT', 'PATCH'].includes(route.request().method())) return route.fallback();
    written = route.request().postDataJSON().content;
    await saving;
    return route.fulfill({ json: { id: 'test-note', title: 'Workbench note', content: written, version: 2 } });
  });
  await page.goto('/notes', { waitUntil: 'domcontentloaded' });
  await page.getByRole('button', { name: 'Open note Workbench note' }).press('Enter');
  const editor = page.getByRole('textbox', { name: 'Note content' });
  await expect(editor).toBeFocused();
  const revision = () => page.evaluate(() => {
    const store = (window as unknown as { __tldw_useStoreMessageOption: typeof useStoreMessageOption }).__tldw_useStoreMessageOption;
    return store.getState().chatDraftRevision;
  });
  const before = await revision();
  try {
    await editor.fill('Save before leaving');
    await page.getByRole('button', { name: 'New…', exact: true }).press('ArrowUp');
    await expect(page.getByRole('menuitem', { name: 'New Chat', exact: true })).toBeFocused();
    await page.keyboard.press('Enter');
    await expect.poll(() => written).toBe('Save before leaving');
    await expect(page).toHaveURL(/note=test-note/);
    expect(await revision()).toBe(before);
  } finally {
    release();
  }
  await expect(page).toHaveURL(/\/chat$/);
  await expect(page.getByTestId('chat-input')).toBeEditable();
  expect(await revision()).toBe(before + 1);
});

test('Chat keeps a long draft through Tools and phone reflow', async ({ page }) => {
  await setup(page);
  await page.goto('/chat', { waitUntil: 'domcontentloaded' });
  await checkNarrowDraft(page, 'full page');
});

for (const workspace of ['Notes', 'Chat'] as const) {
  test(`${workspace} keeps saved item links and titles through reload, Back and Forward`, async ({ page }) => {
    const server = await startHistoryServer({ native: true, workspaceItems });
    try {
      await seedWebStorage(page, server.url);
      await page.addInitScript(flags => {
        for (const flag of flags) localStorage.setItem('ff_workspace' + flag, 'true');
        localStorage.setItem('__tldw_test_bypass', 'true');
      }, trials);
      await checkWorkspaceHistory(page, workspace);
    } finally {
      await server.close();
    }
  });
}

for (const mode of ['Markdown', 'Rich']) {
  test(`${mode} returns from Create note when a late exact title arrives`, async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await setup(page);
    let release!: () => void;
    const pending = new Promise<void>(resolve => { release = resolve; });
    await page.route('**/api/v1/notes/search/**', async route => {
      const params = new URL(route.request().url()).searchParams;
      if (params.get('title_only') !== 'true') return route.fallback();
      const exact = params.get('query') === 'weekly sync';
      if (exact) await pending;
      const items = exact ? [
        ...Array.from({ length: 8 }, (_, i) => ({ id: String(i + 1), title: `Weekly sync ${i}` })),
        { id: 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb', title: 'Weekly sync' },
      ] : [];
      await route.fulfill({ json: { items, total: items.length } });
    });
    await page.goto('/notes', { waitUntil: 'domcontentloaded' });
    if (mode === 'Rich') await page.getByTestId('notes-input-mode-wysiwyg').click();
    const editor = page.getByRole('textbox', { name: 'Note content' });
    const create = page.getByTestId('notes-wikilink-suggestion-create');
    try {
      await editor.pressSequentially('See [[weekly  sync');
      await expect(create).toBeVisible();
      await editor.press('Tab');
      await expect(create).toBeFocused();
    } finally {
      release();
    }
    await expect(create).toHaveCount(0);
    await expect(editor).toBeFocused();
    const match = page.getByRole('option', { name: 'Weekly sync', exact: true });
    await expect(match).toHaveAttribute('aria-selected', 'true');
    await expect(editor).toHaveAttribute('aria-activedescendant', await match.evaluate(el => el.id));
    await page.keyboard.press('Enter');
    if (mode === 'Rich') await expect(editor).toHaveText('See [[Weekly sync]]');
    else await expect(editor).toHaveValue('See [[Weekly sync]]');
  });

  test(`${mode} reaches Create note by keyboard and closes the source wikilink`, async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await setup(page);
    await page.route('**/api/v1/notes/search/**', route =>
      route.fulfill({ json: { items: [], total: 0 } }));
    await page.goto('/notes', { waitUntil: 'domcontentloaded' });
    if (mode === 'Rich') await page.getByTestId('notes-input-mode-wysiwyg').click();
    const editor = page.getByRole('textbox', { name: 'Note content' });
    await editor.pressSequentially('[[Novel title');
    const create = page.getByTestId('notes-wikilink-suggestion-create');
    await expect(create).toBeVisible();
    await editor.press('Tab');
    await expect(create).toBeFocused();
    await page.keyboard.press('Escape');
    await expect(editor).toBeFocused();
    await expect(create).toHaveCount(0);
    await page.keyboard.type(' A');
    await expect(create).toContainText('Novel title A');
    await editor.press('Tab');
    await expect(create).toBeFocused();
    const saved = page.waitForRequest(request => request.method() === 'POST' &&
      new URL(request.url()).pathname === '/api/v1/notes/');
    await page.keyboard.press('Enter');
    expect((await saved).postDataJSON().content).toContain('[[Novel title A]]');
  });

  test(`${mode} keeps the selected wikilink through a late title search`, async ({ page }) => {
    await page.setViewportSize({ width: 1440, height: 900 });
    await setup(page);
    const chosenId = 'cccccccc-cccc-4ccc-8ccc-cccccccccccc';
    const matches = [
      { id: 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb', title: 'Weekly agenda' },
      { id: chosenId, title: 'Weekly sync' },
    ];
    let release!: () => void;
    const pending = new Promise<void>(resolve => { release = resolve; });
    await page.route('**/api/v1/notes/search/**', async route => {
      const params = new URL(route.request().url()).searchParams;
      if (params.get('title_only') !== 'true') return route.fallback();
      const updated = params.get('query') === 'weekly';
      if (updated) await pending;
      // The choice moves to the last visible row. Its duplicate is just outside the list.
      const items = updated ? [
        ...Array.from({ length: 6 }, (_, i) => ({ id: String(i + 1), title: `Weekly action ${i}` })),
        ...matches,
        { id: 'dddddddd-dddd-4ddd-8ddd-dddddddddddd', title: 'Weekly sync' },
      ] : matches;
      await route.fulfill({ json: { items, total: items.length } });
    });
    await page.goto('/notes', { waitUntil: 'domcontentloaded' });
    if (mode === 'Rich') await page.getByTestId('notes-input-mode-wysiwyg').click();
    const editor = page.getByRole('textbox', { name: 'Note content' });
    await editor.pressSequentially('[[week');
    const list = page.getByTestId('notes-wikilink-suggestions');
    const chosen = list.getByTestId('notes-wikilink-suggestion-' + chosenId);
    try {
      await expect(list.getByRole('option')).toHaveCount(2);
      await expect(chosen).toHaveAccessibleName('Weekly sync');
      await editor.press('ArrowDown');
      await expect(chosen).toHaveAttribute('aria-selected', 'true');
      await editor.pressSequentially('ly');
      await expect(chosen).toHaveAttribute('aria-selected', 'false');
      await editor.press('ArrowDown');
      await expect(chosen).toHaveAttribute('aria-selected', 'true');
    } finally {
      release();
    }
    await expect(list.getByRole('option')).toHaveCount(8);
    await expect(chosen).toHaveAccessibleName(`Weekly sync (${chosenId})`);
    await expect(chosen).toBeInViewport();
    await expect(chosen).toHaveAttribute('aria-selected', 'true');
    await expect(editor).toHaveAttribute('aria-activedescendant', await chosen.evaluate(el => el.id));
    await expect(editor).toBeFocused();
    await editor.press('Enter');
    if (mode === 'Rich') await expect(editor).toHaveText(`[[id:${chosenId}]]`);
    else await expect(editor).toHaveValue(`[[id:${chosenId}]]`);
  });
}

test('Quick note cancels a pending search and distinguishes a duplicate beyond the wikilink menu', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await setup(page);
  await page.route('**/openapi.json', route => route.fulfill({ json: {
    openapi: '3.1.0',
    info: { title: 'Notes fixture', version: '1' },
    paths: { '/api/v1/notes/': {}, '/api/v1/notes/search/': {}, '/api/v1/chats/': {} },
  } }));
  const chosenId = 'bbbbbbbb-bbbb-4bbb-8bbb-bbbbbbbbbbbb';
  const items = [
    { id: chosenId, title: 'Launch plan' },
    ...Array.from({ length: 7 }, (_, i) => ({ id: String(i + 1), title: `Launch task ${i}` })),
    { id: 'cccccccc-cccc-4ccc-8ccc-cccccccccccc', title: 'Launch plan' },
  ];
  let release!: () => void;
  const pending = new Promise<void>(resolve => { release = resolve; });
  await page.route('**/api/v1/notes/search/**', async route => {
    const params = new URL(route.request().url()).searchParams;
    if (params.get('title_only') !== 'true') return route.fallback();
    if (params.get('query') === 'Lau') await pending;
    await route.fulfill({ json: { items, total: items.length } });
  });
  await page.goto('/chat', { waitUntil: 'domcontentloaded' });
  await page.getByRole('button', { name: 'Quick note', exact: true }).click();
  const dock = page.getByRole('dialog', { name: 'Quick note' });
  await dock.getByRole('button', { name: 'New note' }).click();
  const editor = dock.getByRole('textbox', { name: 'Note content' });
  const lookup = page.waitForRequest(request => {
    const params = new URL(request.url()).searchParams;
    return params.get('title_only') === 'true' && params.get('query') === 'Lau';
  });
  try {
    await editor.pressSequentially('See [[Lau');
    await lookup;
    await editor.press('Escape');
  } finally {
    release();
  }
  await expect(editor).toBeFocused();
  await expect(editor).toHaveValue('See [[Lau');
  await expect(page.getByRole('dialog', { name: 'Unsaved notes' })).toHaveCount(0);
  await page.keyboard.type('nch');
  await expect(dock.getByRole('option')).toHaveCount(8);
  await editor.press('Shift+Escape');
  await expect(editor).toBeFocused();
  await expect(page.getByRole('dialog', { name: 'Unsaved notes' })).toHaveCount(0);
  await expect(dock.getByRole('option', { selected: true })).toHaveAccessibleName(`Launch plan (${chosenId})`);
  await editor.press('Enter');
  await expect(editor).toHaveValue(`See [[id:${chosenId}]]`);
  await expect(editor).toBeFocused();
});

test('mobile Notes skips a quoted title and keeps quoted code literal', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 900 });
  await setup(page, { content: '> # Example\n> ~~~md\n> **literal**\n> ~~~', title: 'Example' });
  await page.goto('/notes', { waitUntil: 'domcontentloaded' });
  await page.getByRole('button', { name: 'Browse notes' }).click();
  const row = page.getByRole('button', { name: 'Open note Example', exact: true });
  await expect(row.getByText('**literal**', { exact: true })).toBeVisible();
  await expect(row).toHaveAccessibleDescription(/\*\*literal\*\*/);
});

test('mobile Notes keeps whole characters in long row titles and previews', async ({ page }) => {
  const title = 'A'.repeat(79) + '👩🏽‍💻 Research';
  const preview = 'B'.repeat(139) + '🇯🇵';
  await page.setViewportSize({ width: 390, height: 900 });
  await setup(page, { content: '**' + preview + '** more', title });
  await page.goto('/notes', { waitUntil: 'domcontentloaded' });
  await page.getByRole('button', { name: 'Browse notes' }).click();
  const row = page.getByRole('button', { name: 'Open note ' + title, exact: true });
  await expect(row).toBeVisible();
  await expect(row.getByText(title, { exact: true })).toHaveCSS('text-overflow', 'ellipsis');
  await expect(row.getByText(preview + '…', { exact: true })).toBeVisible();
  await expect(row).toHaveAccessibleDescription(/🇯🇵…/);
  expect(await row.evaluate(el => el.getBoundingClientRect().right <= window.innerWidth)).toBe(true);
});

test('mobile Notes searches only the committed composition and keeps Escape local', async ({ page }) => {
  await page.setViewportSize({ width: 390, height: 900 });
  await setup(page);
  const queries: string[] = [];
  page.on('request', request => {
    const url = new URL(request.url());
    if (url.pathname.startsWith('/api/v1/notes/search') && request.method() === 'GET') {
      queries.push(url.searchParams.get('query') ?? '');
    }
  });
  await page.goto('/notes', { waitUntil: 'domcontentloaded' });
  const browse = page.getByRole('button', { name: 'Browse notes' });
  await browse.click();
  const search = page.getByRole('textbox', { name: 'Search notes', exact: true });
  await expect(search).toBeFocused();
  const session = await page.context().newCDPSession(page);
  await session.send('Input.imeSetComposition', { text: 'とう', selectionStart: 2, selectionEnd: 2 });
  await expect(search).toHaveValue('とう');
  // Hold the candidate past the 350 ms search debounce.
  await page.waitForTimeout(500);
  expect(queries).toEqual([]);
  await session.send('Input.insertText', { text: '東京' });
  await expect.poll(() => queries).toEqual(['東京']);
  await search.press('Escape');
  await expect(search).toHaveValue('');
  await expect(search).toBeFocused();
  await search.press('Escape');
  await expect(browse).toBeFocused();
});

test('Notes explains source history and wraps long session identifiers', async ({ page }) => {
  const thread = 'session-' + 'abcdef'.repeat(24);
  const history = {
    origin: 'knowledge_qa', trust_state: 'uncited_degraded_answer',
    evidence_origin: 'local_library', thread_id: thread,
  };
  await page.setViewportSize({ width: 1440, height: 900 });
  await setup(page, { content: 'Original answer\n\n<!-- tldw-knowledge:v1:' + encodeURIComponent(JSON.stringify(history)) + ' -->' });
  await page.goto('/notes', { waitUntil: 'domcontentloaded' });
  await page.getByRole('button', { name: 'Open note Workbench note' }).click();
  const footer = page.getByTestId('notes-editor-provenance');
  await expect(footer).toHaveText('Origin: Knowledge QA · Uncited answer · Local library · Session: ' + thread);
  for (const width of [1440, 390, 320]) {
    await page.setViewportSize({ width, height: 900 });
    await expect(footer).toBeVisible();
    await expect.poll(() => footer.evaluate(el =>
      el.scrollWidth <= el.clientWidth && el.getBoundingClientRect().right <= window.innerWidth
    )).toBe(true);
  }
});

test('Notes preview keeps long lines inside the highlighted code block', async ({ page }) => {
  await page.setViewportSize({ width: 1440, height: 900 });
  await setup(page, { content: ['Use `sample`.', '', '```js', 'const sample = "' + 'abcdef'.repeat(64) + '";', '```'].join('\n') });
  await page.goto('/notes', { waitUntil: 'domcontentloaded' });
  await page.getByRole('button', { name: 'Open note Workbench note' }).click();
  await expect(page.getByRole('textbox', { name: 'Note title' })).toHaveValue('Workbench note');
  await page.getByRole('button', { name: 'Preview', exact: true }).click();
  const editor = page.getByRole('region', { name: 'Note editor' });
  const block = editor.locator('pre').filter({ hasText: 'sample' });
  const inline = editor.locator('p code').filter({ hasText: 'sample' });
  for (const width of [1440, 390]) {
    await page.setViewportSize({ width, height: 900 });
    await expect(block).toBeVisible();
    await expect(inline).toHaveCSS('font-size', '12.25px');
    await expect(block.locator('code')).toHaveCSS('font-size', '14px');
    await expect(block).toHaveCSS('overflow-x', 'auto');
    await expect.poll(() => block.evaluate(el =>
      el.scrollWidth > el.clientWidth && el.getBoundingClientRect().right <= window.innerWidth
    )).toBe(true);
  }
  await page.evaluate(() => document.documentElement.style.setProperty('--font-scale', '1.25'));
  await expect(block.locator('code')).toHaveCSS('font-size', '17.5px');
});

for (const width of [1440, 390]) {
  test(`cancelling New Chat preserves a temporary draft at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await setup(page);
    await page.goto('/chat', { waitUntil: 'domcontentloaded' });
    const composer = page.getByTestId('chat-input');
    await expect(composer).toBeEditable({ timeout: 60_000 });
    await page.evaluate(() => {
      const store = (window as unknown as { __tldw_useStoreMessageOption: typeof useStoreMessageOption }).__tldw_useStoreMessageOption;
      store.getState().setTemporaryChat(true);
      store.getState().setMessages([
        { id: 'first', role: 'user', isBot: false, name: 'You', message: 'Review this passage', sources: [] },
      ]);
    });
    const turn = page.getByText('Review this passage', { exact: true });
    await expect(turn).toBeVisible();
    await composer.fill('Keep my follow-up');
    if (width === 390) await page.getByRole('button', { name: 'Expand sidebar' }).click();
    const trigger = page.getByRole('button', { name: 'New…', exact: true });
    await trigger.press('ArrowDown');
    await expect(page.getByRole('menuitem', { name: 'New Chat', exact: true })).toBeFocused();
    let confirmation = '';
    page.once('dialog', async dialog => {
      confirmation = dialog.message();
      await dialog.dismiss();
    });
    await page.keyboard.press('Enter');
    expect(confirmation).toContain('Discard this Temporary chat?');
    await expect(trigger).toBeFocused();
    await expect(trigger).toHaveAttribute('aria-expanded', 'false');
    if (width === 390) {
      await expect(page.getByRole('dialog').getByRole('button', { name: 'New…' })).toBeVisible();
      await page.keyboard.press('Escape');
      await expect(page.getByRole('button', { name: 'Expand sidebar' })).toBeFocused();
    }
    await expect(turn).toBeVisible();
    await expect(composer).toHaveValue('Keep my follow-up');
    await expect(page.getByTestId('chat-header-persistence-badge')).toHaveAttribute('data-persistence-kind', 'temporary');
  });

  for (const action of ['New note', 'New Chat']) {
    test(`cancelling ${action} preserves the open note after a failed save at ${width}px`, async ({ page }) => {
      await page.setViewportSize({ width, height: 900 });
      await setup(page);
      const writes: string[] = [];
      await page.route('**/api/v1/notes/test-note**', route => {
        if (!['PUT', 'PATCH'].includes(route.request().method())) return route.fallback();
        writes.push(route.request().postDataJSON().content);
        return route.fulfill({ status: 403, json: { detail: 'Read only' } });
      });
      await page.goto('/notes', { waitUntil: 'domcontentloaded' });
      if (width === 390) await page.getByRole('button', { name: 'Browse notes' }).click();
      await page.getByRole('button', { name: 'Open note Workbench note' }).press('Enter');
      const editor = page.getByRole('textbox', { name: 'Note content' });
      await expect(editor).toHaveValue('Recall the evidence');
      await expect(page).toHaveURL(/note=test-note/);
      await expect(editor).toBeFocused();
      if (action === 'New Chat') {
        await page.evaluate(() => {
          const store = (window as unknown as { __tldw_useStoreMessageOption: typeof useStoreMessageOption }).__tldw_useStoreMessageOption;
          store.getState().setMessages([
            { id: 'first', role: 'user', isBot: false, name: 'You', message: 'Keep this conversation', sources: [] },
          ]);
        });
      }
      await editor.fill('Keep this edit');
      if (width === 390) await page.getByRole('button', { name: 'Expand sidebar' }).click();
      await page.getByRole('button', { name: 'New…', exact: true }).press(action === 'New Chat' ? 'ArrowUp' : 'ArrowDown');
      await expect(page.getByRole('menuitem', { name: action, exact: true })).toBeFocused();
      await page.keyboard.press('Enter');
      const dialog = page.getByRole('dialog', { name: 'Your latest edits are not saved' });
      await expect(dialog).toBeVisible();
      expect(writes).toContain('Keep this edit');
      await dialog.getByRole('button', { name: 'Stay on this note' }).press('Enter');
      await expect(dialog).toBeHidden();
      await expect(page).toHaveURL(/note=test-note/);
      if (action === 'New Chat') {
        expect(await page.evaluate(() => {
          const store = (window as unknown as { __tldw_useStoreMessageOption: typeof useStoreMessageOption }).__tldw_useStoreMessageOption;
          return store.getState().messages.map(turn => turn.message);
        })).toEqual(['Keep this conversation']);
      }
      await expect(editor).toHaveValue('Keep this edit');
      await expect(editor).toBeFocused();
      await page.keyboard.press('End');
      await page.keyboard.type('!');
      await expect(editor).toHaveValue('Keep this edit!');
    });
  }

  test(`saved Chat keeps the current result through filter and density changes at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    await setup(page);
    const items = [
      { id: 'trip', title: 'Trip plan', state: 'in-progress' },
      { id: 'old-trip', title: 'Archived trip', state: 'archived' },
    ].map(item => ({
      ...item, created_at: '2026-09-11T00:00:00Z', matched_in: ['content'],
      match_snippet: item.id === 'trip' ? '> ### **Trip** details' : '| Trip | Days | | :--- | ---: | | **Oslo** | 3 |',
    }));
    await page.route('**/api/v1/chats/conversations**', route =>
      route.fulfill({ json: { items, total: items.length } }));
    await page.goto('/chat', { waitUntil: 'domcontentloaded' });
    await expect(page.getByTestId('chat-input')).toBeEditable({ timeout: 60_000 });
    await page.evaluate(() => {
      const store = (window as unknown as { __tldw_useStoreMessageOption: typeof useStoreMessageOption }).__tldw_useStoreMessageOption;
      store.getState().setServerChatId('trip');
    });
    await page.getByRole('button', { name: 'Expand sidebar', exact: true }).click();
    const sidebar = page.getByTestId('chat-sidebar');
    const search = sidebar.getByRole('textbox', { name: 'Find chats' });
    await expect(search).toBeEditable();
    await search.fill('trip');
    const current = sidebar.getByRole('button', { name: /^Trip plan/ });
    await expect(current).toHaveAttribute('aria-current', 'true');
    await expect(current.getByTestId('server-chat-match-snippet')).toHaveText('Trip details');
    const density = sidebar.getByRole('button', { name: 'Compact rows' });
    await density.press('Space');
    await expect(density).toBeFocused();
    await expect(density).toHaveAttribute('aria-pressed', 'true');
    await expect(current).toHaveAttribute('aria-current', 'true');

    const filter = sidebar.getByRole('combobox', { name: 'Chat type filter' });
    await filter.press('Enter');
    await expect(filter).toHaveAttribute('aria-expanded', 'true');
    for (let step = 0; step < 3; step++) await page.keyboard.press('ArrowDown');
    await page.keyboard.press('Enter');
    const remove = sidebar.getByRole('button', { name: 'Remove filter Archived' });
    await expect(remove).toBeVisible();
    const archived = sidebar.getByRole('button', { name: /^Archived trip/ });
    await expect(archived.getByTestId('server-chat-row-meta')).toContainText('Archived');
    await expect(archived.getByTestId('server-chat-match-snippet')).toHaveText('Trip · Days · Oslo · 3');
    await expect(archived).not.toHaveAttribute('aria-current');
    await expect(current).toHaveCount(0);
    await remove.press('Enter');
    await expect(current).toHaveAttribute('aria-current', 'true');
    await expect(filter).toBeFocused();
    await expect(search).toHaveValue('trip');
    await expect(density).toHaveAttribute('aria-pressed', 'true');
    await expect(remove).toHaveCount(0);
  });

  test(`combined workspace trials support keyboard navigation at ${width}px`, async ({ page }) => {
    await page.setViewportSize({ width, height: 900 });
    const errors: string[] = [];
    page.on('pageerror', error => errors.push(error.message));
    await setup(page);
    await page.goto('/notes', { waitUntil: 'domcontentloaded' });
    const button = (name: string) => page.getByRole('button', { name, exact: true });
    if (width === 390) await button('Browse notes').click();
    const density = button('Compact rows');
    await density.press('Space');
    await expect(density).toHaveAttribute('aria-pressed', 'true');
    const exportButton = button('Export');
    await expect(exportButton).toBeEnabled();
    await exportButton.press('ArrowDown');
    const exportItem = page.getByRole('menuitem', { name: /Export matching notes as Markdown/ });
    await expect(exportItem).toBeFocused();
    if (width === 390) {
      await expect(page.getByRole('dialog', { name: 'Notes list' }).getByRole('menu')).toBeVisible();
    }
    await page.keyboard.press('Escape');
    await expect(exportButton).toBeFocused();
    await button('Open note Workbench note').press('Enter');
    const title = page.getByRole('textbox', { name: 'Note title' });
    await expect(title).toHaveValue('Workbench note');
    await expect(page.getByRole('textbox', { name: 'Note content' })).toBeFocused();
    await page.getByRole('heading', { name: 'Workbench note' }).getByRole('button').press('Enter');
    await expect(title).toBeFocused();

    const trigger = button('New…');
    const menu = page.getByRole('menu', { name: 'New…' });
    for (const first of ['New note', 'New Chat']) {
      if (width === 390) await button('Expand sidebar').click();
      await trigger.press('ArrowDown');
      const items = menu.getByRole('menuitem');
      if (width === 390) await expect(page.getByRole('dialog').getByRole('menu', { name: 'New…' })).toBeVisible();
      await expect(items.first()).toHaveAccessibleName(first);
      await expect(items.first()).toBeFocused();
      await page.keyboard.press('Escape');
      await expect(trigger).toBeFocused();
      await trigger.press('ArrowDown');
      await expect(items.first()).toBeFocused();
      await page.keyboard.press('ArrowDown');
      await expect(items.nth(1)).toBeFocused();
      await page.keyboard.press('Enter');
      if (first === 'New note') {
        await expect(page.getByRole('heading', { name: 'New Chat', exact: true })).toBeVisible();
        await expect(page.getByTestId('chat-input')).toBeVisible({ timeout: 60_000 });
        const status = button('History on');
        await status.press('Enter');
        await expect(status).toHaveAttribute('aria-expanded', 'true');
        await status.press('Escape');
        await expect(status).toHaveAttribute('aria-expanded', 'false');
        await expect(status).toBeFocused();
      } else {
        await expect(title).toHaveValue('');
      }
    }
    await page.evaluate(flags => {
      for (const flag of flags) localStorage.removeItem('ff_workspace' + flag);
    }, trials);
    await page.reload({ waitUntil: 'domcontentloaded' });
    await expect(title).toBeVisible();
    if (width === 390) await button('Browse notes').click();
    await expect(button('Open note Workbench note')).toBeVisible();
    await expect(density).toHaveCount(0);
    await expect(trigger).toHaveCount(0);
    expect(errors).toEqual([]);
  });
}

async function checkWorkspace(page: Page, state: string) {
  const violations = blockingViolations(await scanA11y(page, {
    tags: UX_RATCHET_AXE_TAGS,
    exclude: ['nextjs-portal'],
  }));
  expect.soft(violations.length, formatAxeViolations(state, violations)).toBe(0);
}

test('Notes keeps the current page selected after matching selection is rate limited', async ({ page }) => {
  await setup(page);
  await page.route('**/api/v1/notes/?**', route => {
    const params = new URL(route.request().url()).searchParams;
    if (params.get('limit') === '100') {
      return route.fulfill({ status: 429, json: { detail: 'private_selection_diagnostic' } });
    }
    return route.fulfill({ json: {
      items: [{ id: 'a', title: 'First match', content: 'First', version: 1 }],
      pagination: { total_items: 21 },
    } });
  });
  await page.goto('/notes', { waitUntil: 'domcontentloaded' });
  await page.getByTestId('notes-select-all-page').press('Space');
  const selectMatching = page.getByTestId('notes-bulk-select-all-matching');
  await selectMatching.press('Enter');
  await expect(page.getByText('Could not select all matching notes. Wait a moment and try again.', { exact: true }).first()).toBeVisible();
  await expect(page.getByTestId('notes-select-checkbox-a')).toBeChecked();
  await expect(selectMatching).toBeEnabled();
  await expect(page.locator('body')).not.toContainText('private_selection_diagnostic');
});

for (const theme of ['light', 'dark']) {
  test(`Notes load failure and keyboard recovery in ${theme} mode`, async ({ page }) => {
    test.slow(); // Initial workspace load, request retries and two full-page axe scans.
    await setup(page);
    await page.addInitScript(value => localStorage.setItem('theme', value), theme);
    let unavailable = true;
    await page.route(/\/api\/v1\/notes(?:\/search)?\/?(?:\?.*)?$/, route =>
      unavailable ? route.fulfill({ status: 503, json: { detail: 'Unavailable' } }) : route.fallback());
    await page.goto('/notes', { waitUntil: 'domcontentloaded' });
    const error = page.getByTestId('notes-list-error-state');
    await expect(error).toBeVisible({ timeout: 60_000 });
    await expect(page.locator('html')).toHaveClass(new RegExp(`\\b${theme}\\b`));
    await checkWorkspace(page, 'Notes load failure');
    unavailable = false;
    await error.getByRole('button', { name: /retry/i }).press('Enter');
    const note = page.getByRole('button', { name: 'Open note Workbench note' });
    await expect(note).toBeVisible();
    await expect(error).toHaveCount(0);
    await checkWorkspace(page, 'Notes recovered');
    await expect(page.getByRole('textbox', { name: 'Search notes', exact: true })).toBeFocused();
    await page.keyboard.press('ArrowDown');
    await expect(note).toBeFocused();
  });

  test(`Chat saved reply and generation failure in ${theme} mode`, async ({ page }) => {
    test.slow(); // Initial workspace load and two full-page axe scans.
    await setup(page);
    await page.addInitScript(value => localStorage.setItem('theme', value), theme);
    await page.goto('/chat', { waitUntil: 'domcontentloaded' });
    await expect(page.getByTestId('chat-input')).toBeEditable({ timeout: 60_000 });
    await expect(page.locator('html')).toHaveClass(new RegExp(`\\b${theme}\\b`));
    for (const failed of [false, true]) {
      await page.evaluate(failure => {
        const store = (window as unknown as { __tldw_useStoreMessageOption: typeof useStoreMessageOption }).__tldw_useStoreMessageOption;
        store.getState().setMessages([
          { id: 'question', role: 'user', isBot: false, name: 'You', message: 'Where is the evidence?', sources: [] },
          {
            id: failure ? 'failed' : 'answer', role: 'assistant', isBot: true, name: 'Assistant',
            message: '# Evidence\n\nReview the **original** study.', sources: [],
            generationInfo: { model: 'requested', routing: { resolved_model: 'tldw:routed' } },
            metadataExtra: failure ? { generation_status: 'error', model_id: 'tldw:recorded' } : undefined,
          },
        ]);
      }, failed);
      const reply = page.getByRole('article', { name: 'Assistant message 2 of 2, model ' + (failed ? 'recorded' : 'routed'), exact: true });
      await expect(reply.getByRole('heading', { level: 3, name: 'Evidence' })).toBeVisible();
      if (failed) await expect(reply.getByText('Generation failed', { exact: true })).toBeVisible();
      await checkWorkspace(page, failed ? 'Chat generation failure' : 'Chat saved reply');
    }
  });

  for (const workspace of ['Notes', 'Chat']) {
    test(`${workspace} workspace landmarks and horizontal fit in ${theme} mode`, async ({ page }) => {
      const notes = workspace === 'Notes';
      await setup(page);
      await page.addInitScript(value => localStorage.setItem('theme', value), theme);
      await page.goto('/' + workspace.toLowerCase(), { waitUntil: 'domcontentloaded' });
      const panel = page.getByTestId(notes ? 'notes-sidebar-results' : 'composer-toolbar');
      await expect(panel).toBeVisible();
      await expect.poll(() => page.locator('html').evaluate(el => el.classList.contains('dark'))).toBe(theme === 'dark');
      await page.evaluate(async () => { await document.fonts.ready; });
      await expect(page.getByRole('main')).toHaveCount(1);
      await expect(page.getByRole('heading', { level: 1 })).toHaveCount(1);

      for (const width of [1920, 1440, 1024, 768, 390, 320]) {
        await page.setViewportSize({ width, height: 900 });
        if (notes && width === 390) await page.getByRole('button', { name: 'Browse notes' }).click();
        await expect(panel).toBeVisible();
        await page.evaluate(() => new Promise<void>(done => requestAnimationFrame(() => requestAnimationFrame(() => done()))));
        await expect.poll(() => panel.evaluate(el => ({
          page: document.documentElement.scrollWidth - window.innerWidth,
          panel: el.scrollWidth - el.clientWidth,
        })), { message: `Horizontal overflow at ${width}px`, timeout: 4000 }).toEqual({ page: 0, panel: 0 });
      }

      if (notes) await page.keyboard.press('Escape');
      for (const name of notes ? ['Skip to main content', 'Skip to editor', 'Skip to notes list'] : ['Skip to main content', 'Skip to chat']) {
        const link = page.getByRole('link', { name, exact: true });
        const id = (await link.getAttribute('href'))?.slice(1);
        await link.press('Enter');
        await expect.poll(() => page.evaluate(target =>
          Boolean(target && document.getElementById(target)?.contains(document.activeElement)), id
        )).toBe(true);
      }
    });
  }
}
