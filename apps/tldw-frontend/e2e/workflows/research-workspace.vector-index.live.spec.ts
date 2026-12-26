import { chromium, expect, test, type Page } from '@playwright/test';
import { lstatSync, readFileSync, writeFileSync } from 'node:fs';
import { isAbsolute, join } from 'node:path';

// The coordinator owns Chrome, worker state and the synthetic fixture across runs.
test.describe.configure({ retries: 0, timeout: 180_000 });
test.use({ trace: 'off', video: 'off', screenshot: 'off' });

type Fixture = {
  recipient: { id: number; username: string; password: string; token: string };
  workspace_id: string;
  source_id: string;
  sibling_source_id: string;
  media_id: number;
  sibling_id: number;
  query: string;
  marker: string;
};

function localOrigin(key: string) {
  const value = process.env[key] ?? '';
  if (!/^http:\/\/127\.0\.0\.1:\d+$/.test(value) || new URL(value).origin !== value)
    throw new Error('Expected a loopback origin for ' + key);
  return value;
}

function loadFixture(dir: string): Fixture {
  const file = join(dir, 'fixture.json');
  if (
    !isAbsolute(dir) ||
    !lstatSync(dir).isDirectory() ||
    (lstatSync(dir).mode & 0o777) !== 0o700 ||
    !lstatSync(join(dir, '.vector-uat')).isFile() ||
    !lstatSync(file).isFile() ||
    (lstatSync(file).mode & 0o777) !== 0o600
  )
    throw new Error('Expected a private vector acceptance fixture');
  try {
    return JSON.parse(readFileSync(file, 'utf8'));
  } catch {
    throw new Error('Unreadable vector acceptance fixture');
  }
}

function calls(dir: string) {
  return readFileSync(join(dir, 'calls'), 'utf8').split('\n').filter(Boolean).length;
}

const model = 'sentence-transformers/all-MiniLM-L6-v2';
const labels = {
  initial: 'Index for vector search',
  retry: 'Retry',
  rebuild: 'Rebuild',
  recheck: 'Check index',
};

async function login(page: Page, api: string, web: string, recipient: Fixture['recipient']) {
  // Same connection bootstrap as shared-research-workspace-cdp-uat.mjs.
  await page.addInitScript(
    ({ api, web }) => {
      if (location.origin !== web) return;
      const config = JSON.parse(localStorage.getItem('tldwConfig') || '{}');
      localStorage.setItem(
        'tldwConfig',
        JSON.stringify({
          ...config,
          apiKey: '',
          authMode: 'multi-user',
          serverUrl: api,
        })
      );
      for (const key of ['serverUrl', 'tldwServerUrl', 'tldw-api-host'])
        localStorage.setItem(key, api);
      localStorage.setItem('authMode', 'multi-user');
      localStorage.setItem('isMigrated', 'true');
      localStorage.setItem('__tldw_first_run_complete', 'true');
    },
    { api, web }
  );
  await page.goto(web + '/settings/tldw', { waitUntil: 'domcontentloaded' });
  const server = page.getByLabel(/server url/i);
  await server.waitFor({ timeout: 60_000 });
  await server.fill(api);
  const multiUser = page.getByText('Multi User (Login)', { exact: true });
  if (await multiUser.isVisible()) await multiUser.click();
  if (!(await page.locator('input#password').isVisible()))
    await page.getByRole('radio', { name: 'Password', exact: true }).click();
  // Playwright fill errors may include their arguments.
  try {
    if (new URL(page.url()).origin !== web) throw new Error();
    await page.getByLabel(/^username$/i).fill(recipient.username);
    await page.locator('input#password').fill(recipient.password);
  } catch {
    throw new Error('Could not enter synthetic recipient credentials');
  }
  const [session] = await Promise.all([
    page.waitForResponse(
      (r) => r.url() === api + '/api/v1/auth/login' && r.request().method() === 'POST'
    ),
    page.getByRole('button', { name: /^login$/i }).click(),
  ]);
  if (!session.ok()) throw new Error('Recipient login failed');
  const { access_token } = await session.json();
  if (!access_token) throw new Error('Missing recipient session');
  recipient.token = access_token;
  await page.getByText('Logged In', { exact: true }).waitFor({ timeout: 30_000 });
}

const details = (page: Page) => page.getByTestId('source-status-details-dialog');
const action = (page: Page, key: keyof typeof labels) =>
  details(page).getByRole('button', { name: labels[key], exact: true });

async function openDetails(page: Page, fixture: Fixture) {
  const trigger = page.getByTestId('source-status-details-' + fixture.source_id);
  await expect(trigger).toBeVisible({ timeout: 45_000 });
  await expect(trigger).toHaveAccessibleName(/View source status details for .+/);
  await trigger.press('Enter');
  await expect(details(page)).toBeVisible();
  // It takes focus just after it appears. A dialog opened before that would lose its own focus to it.
  const dialog = page.getByRole('dialog').filter({ has: details(page) });
  await expect
    .poll(() => dialog.evaluate((node) => node.contains(document.activeElement)))
    .toBe(true);
}

async function expectReady(page: Page) {
  // The live region is screen-reader-only when there is no pending notice.
  await expect(details(page).locator('[role="status"][aria-live="polite"]')).toContainText(
    'Vector search: Ready',
    { timeout: 90_000 }
  );
  await expect(action(page, 'recheck')).toBeEnabled();
  await expect(action(page, 'rebuild')).toHaveCount(0);
}

async function runCommand(page: Page, step: string, fixture: Fixture, api: string, dir: string) {
  const free = step === 'lost' || step === 'restored';
  const key = free ? 'recheck' : step === 'retry' || step === 'rebuild' ? step : 'initial';
  const trigger = action(page, key);
  await expect(trigger).toBeEnabled();
  let submit = trigger;
  if (free) {
    await expect(trigger).toHaveAccessibleDescription(/No provider call.*free/);
  } else {
    await trigger.press('Enter');
    const dialog = page.getByRole('dialog', { name: new RegExp('^' + labels[key] + ': ') });
    await expect(dialog).toHaveAccessibleDescription(/Provider: local_api/);
    await expect(dialog).toContainText('Model: ' + model);
    await expect(dialog).toContainText('Destination: Local');
    await expect(dialog).toContainText('Charges may apply');
    const cancel = dialog.getByRole('button', { name: 'Cancel', exact: true });
    await expect(cancel).toBeFocused();
    if (step === 'cancel' || step === 'fail') expect(calls(dir)).toBe(0);
    if (step === 'cancel') {
      await cancel.press('Enter');
      await expect(dialog).toBeHidden();
      await expect(trigger).toBeFocused();
      return;
    }
    submit = dialog.getByRole('button', { name: labels[key], exact: true });
  }

  const url =
    api +
    '/api/v1/workspaces/' +
    encodeURIComponent(fixture.workspace_id) +
    '/sources/' +
    encodeURIComponent(fixture.source_id) +
    '/vector-index';
  const [response] = await Promise.all([
    page.waitForResponse((r) => r.url() === url && r.request().method() === 'POST'),
    submit.press('Enter'),
  ]);
  expect(response.status()).toBe(free ? 200 : 202);
  expect(await response.request().headerValue('x-tldw-expected-user-id')).toBe(
    String(fixture.recipient.id)
  );
  const command = response.request().postDataJSON();
  expect(command.action).toBe(key);
  const result = await response.json();
  expect(result.source.id).toBe(fixture.source_id);
  expect(result.source.media_id).toBe(fixture.media_id);
  expect(result.source.workspace_id).toBe(fixture.workspace_id);
  if (free) {
    expect(result.outcome).toBe('checked');
    expect(result.source.vector_index.availability).toBe(
      step === 'lost' ? 'repair_required' : 'ready'
    );
    if (step === 'restored') expect(result.source.vector_index.generation).toBe(command.generation);
    else
      writeFileSync(join(dir, 'damaged-generation'), String(command.generation), { mode: 0o600 });
  } else {
    if (key === 'rebuild') {
      const damaged = Number(readFileSync(join(dir, 'damaged-generation'), 'ascii'));
      expect(command.generation).toBe(damaged);
    }
    const job = result.job_uuid;
    expect(job).toMatch(/^[a-f0-9]{8}-(?:[a-f0-9]{4}-){3}[a-f0-9]{12}$/i);
    const file = join(dir, 'job.txt');
    if (key !== 'initial') {
      const previous = readFileSync(file, 'utf8').trim();
      expect(command.predecessor_uuid).toBe(previous);
      expect(job).not.toBe(previous);
    }
    writeFileSync(file, job + '\n', { mode: 0o600 });
  }
  if (step === 'fail') {
    await expect(action(page, 'retry')).toBeEnabled({ timeout: 90_000 });
    await expect(details(page)).toContainText('Failed');
  } else if (step === 'lost') {
    await expect(details(page)).toContainText('Repair required');
    await expect(action(page, 'rebuild')).toBeEnabled();
  } else {
    await expectReady(page);
  }
}

type SearchResult = {
  documents: Array<{
    content: string;
    metadata: {
      media_id: string;
      embedding_provider: string;
      embedding_model: string;
      kind: string;
    };
  }>;
  chunk_citations: Array<{ source_document_id: string }>;
  metadata: { fallbacks?: { media_db_fts?: boolean; media_db_fts_on_error?: boolean } };
  errors: string[];
  cache_hit: boolean;
};

// Workspace chat requires a configured chat model. Exercise the retrieval-only
// endpoint from the authenticated browser, not a simulated chat answer.
async function searchSelected(
  page: Page,
  fixture: Fixture,
  api: string,
  web: string,
  ids: number[]
): Promise<SearchResult> {
  const url = api + '/api/v1/rag/search';
  const [response] = await Promise.all([
    page.waitForResponse((r) => r.url() === url && r.request().method() === 'POST', {
      timeout: 60_000,
    }),
    page.evaluate(
      async ({ url, web, query, token, ids }) => {
        if (location.origin !== web) throw new Error('Unexpected workspace origin');
        await fetch(url, {
          method: 'POST',
          redirect: 'error',
          headers: { Authorization: 'Bearer ' + token, 'Content-Type': 'application/json' },
          body: JSON.stringify({
            query,
            sources: ['media_db'],
            include_media_ids: ids,
            search_mode: 'hybrid',
            hybrid_alpha: 1,
            min_score: 0,
            enable_cache: false,
            enable_web_fallback: false,
            enable_reranking: false,
            enable_generation: false,
            enable_citations: true,
            enable_chunk_citations: true,
          }),
        });
      },
      { url, web, query: fixture.query, token: fixture.recipient.token, ids }
    ),
  ]);
  expect(response.status()).toBe(200);
  const request = response.request().postDataJSON();
  expect(request.include_media_ids).toEqual([fixture.media_id]);
  expect(request.search_mode).toBe('hybrid');
  expect(request.hybrid_alpha).toBe(1);
  expect(request.enable_cache).toBe(false);
  const result: SearchResult = await response.json();
  expect(result.cache_hit).toBe(false);
  expect(result.metadata.fallbacks?.media_db_fts).not.toBe(true);
  expect(result.metadata.fallbacks?.media_db_fts_on_error).not.toBe(true);
  // A crashed retrieval also answers 200 with no documents.
  expect(result.errors).not.toContain('document_retrieval_failed');
  return result;
}

function expectRecipientVectors(result: SearchResult, fixture: Fixture) {
  expect(
    result.documents.some((doc) => doc.content.includes(fixture.marker)),
    'Copied passage'
  ).toBe(true);
  for (const doc of result.documents) {
    expect(Number(doc.metadata.media_id)).toBe(fixture.media_id);
    expect(doc.metadata.kind).toBe('chunk');
    expect(doc.metadata.embedding_provider).toBe('local_api');
    expect(doc.metadata.embedding_model).toBe(model);
  }
  expect(result.chunk_citations.length).toBeGreaterThan(0);
  for (const citation of result.chunk_citations)
    expect(Number(citation.source_document_id)).toBe(fixture.media_id);
}

// The coordinator hides the rows before 'negative' and proves separately that FTS
// still finds the passage. The endpoint must report a miss, not substitute text hits.
function expectVectorMiss(result: SearchResult) {
  expect(result.documents.length, 'Documents without vectors').toBe(0);
  expect(result.chunk_citations.length, 'Citations without vectors').toBe(0);
}

// Receipts live in the browser that started the copy, so make this one here. The copy
// made by the fixture carries the vector steps; this one must cost nothing.
async function cloneAndOpen(page: Page, fixture: Fixture, web: string) {
  await page.goto(web + '/shared', { waitUntil: 'domcontentloaded' });
  await page.getByRole('button', { name: /^Clone / }).press('Enter');
  const row = page.getByTestId(/^shared-workspace-row-/);
  await expect(row).toContainText('Copy ready', { timeout: 120_000 });
  await expect(row).toContainText('Vector search at copy time: not indexed.');
  await expect(row).toContainText('Open the copy for current status.');
  await row.getByRole('button', { name: /^Open copy of / }).press('Enter');
  await page.waitForURL((url) => url.pathname === '/research-workspace');
  const copy = new URL(page.url()).searchParams.get('workspace');
  expect(copy).toBeTruthy();
  expect(copy).not.toBe(fixture.workspace_id);
  await expect(page.getByTestId(/^source-status-details-/)).toHaveCount(2, { timeout: 45_000 });
}

async function checkSelection(
  page: Page,
  step: 'ready' | 'negative',
  fixture: Fixture,
  dir: string,
  api: string,
  web: string
) {
  const url = api + '/api/v1/workspaces/' + encodeURIComponent(fixture.workspace_id) + '/context';
  const [response] = await Promise.all([
    page.waitForResponse((r) => r.url() === url && r.request().method() === 'GET' && r.ok()),
    page.reload({ waitUntil: 'domcontentloaded' }),
  ]);
  const rows: Array<{ id: string; media_id: number }> = (await response.json()).sources.items;
  expect(rows.find((row) => row.id === fixture.source_id)?.media_id).toBe(fixture.media_id);
  expect(rows.find((row) => row.id === fixture.sibling_source_id)?.media_id).toBe(
    fixture.sibling_id
  );
  await openDetails(page, fixture);
  // Status reports the last verified receipt and the collection identity. It never
  // reads rows, so hidden vectors stay Ready until 'lost' runs Check index.
  await expectReady(page);
  await action(page, 'recheck').press('Escape');
  await expect(details(page)).toBeHidden();

  const checkbox = (id: string) =>
    page.getByTestId('source-checkbox-hitarea-' + id).getByRole('checkbox');
  const target = checkbox(fixture.source_id);
  const sibling = checkbox(fixture.sibling_source_id);
  const coverage = page
    .getByRole('status')
    .filter({ hasText: 'Vector search for selected sources' });
  await expect(target).toBeEnabled();
  await expect(sibling).toBeEnabled();
  if (!(await target.isChecked())) await target.press('Space');
  if (!(await sibling.isChecked())) await sibling.press('Space');
  await expect(coverage).toContainText('1 of 2 verified');
  await sibling.press('Space');
  await expect(coverage).toContainText('1 of 1 verified');
  await expect(coverage).toContainText('Ready');
  await expect(target).toBeChecked();
  await expect(sibling).not.toBeChecked();
  await page.screenshot({ path: join(dir, step + '-desktop.png') });

  const ids: number[] = [];
  for (const row of rows) if (await checkbox(row.id).isChecked()) ids.push(row.media_id);
  expect(ids).toEqual([fixture.media_id]);
  await test.step('Browser retrieval: ' + step, async () => {
    const result = await searchSelected(page, fixture, api, web, ids);
    if (step === 'ready') expectRecipientVectors(result, fixture);
    else expectVectorMiss(result);
  });
  await page.setViewportSize({ width: 390, height: 844 });
  await page.locator('#workspace-mobile-tab-sources').click();
  await openDetails(page, fixture);
  await expectReady(page);
  await action(page, 'recheck').scrollIntoViewIfNeeded();
  await expect(action(page, 'recheck')).toBeInViewport();
  await page.screenshot({ path: join(dir, step + '-narrow.png') });
}

test('live recipient vector indexing and recovery', async () => {
  const step = process.env.TLDW_VECTOR_UAT_STEP;
  test.skip(step === undefined, 'Requires the isolated vector acceptance coordinator');
  if (
    !step ||
    !['cancel', 'fail', 'retry', 'ready', 'restored', 'negative', 'lost', 'rebuild'].includes(step)
  )
    throw new Error('Invalid vector acceptance step');
  const dir = process.env.TLDW_VECTOR_UAT_DIR ?? '';
  const fixture = loadFixture(dir);
  const api = localOrigin('TLDW_VECTOR_UAT_API');
  const web = localOrigin('TLDW_VECTOR_UAT_WEB');
  const before = calls(dir);
  if (step === 'cancel') expect(before).toBe(0);
  const browser = await chromium.connectOverCDP(localOrigin('TLDW_VECTOR_UAT_CDP'));
  let submissions = 0;
  try {
    const context = await browser.newContext({
      viewport: { width: 1440, height: 1000 },
      locale: 'en-US',
    });
    try {
      const page = await context.newPage();
      page.setDefaultTimeout(30_000);
      page.on('request', (request) => {
        if (
          request.method() === 'POST' &&
          new URL(request.url()).pathname.endsWith('/vector-index')
        )
          submissions++;
      });
      await test.step('Log in through the WebUI', () => login(page, api, web, fixture.recipient));
      if (step === 'cancel') {
        test.setTimeout(360_000); // Copying may wait up to 195 s before the usual cancel flow.
        await test.step('Copy and open from Shared With Me', () =>
          cloneAndOpen(page, fixture, web));
        expect(calls(dir)).toBe(0);
      }
      const workspace = encodeURIComponent(fixture.workspace_id);
      await page.goto(web + '/research-workspace?workspace=' + workspace, {
        waitUntil: 'domcontentloaded',
      });
      await openDetails(page, fixture);
      if (step === 'ready' || step === 'negative') {
        await expectReady(page);
        await checkSelection(page, step, fixture, dir, api, web);
      } else {
        await test.step(step, () => runCommand(page, step, fixture, api, dir));
      }
    } finally {
      await context.close();
    }
  } finally {
    await browser.close();
  }
  expect(submissions).toBe(['cancel', 'ready', 'negative'].includes(step) ? 0 : 1);
  if (step === 'cancel' || step === 'lost' || step === 'restored') expect(calls(dir)).toBe(before);
  writeFileSync(join(dir, 'passed-' + step), 'ok', { flag: 'wx', mode: 0o600 });
});
