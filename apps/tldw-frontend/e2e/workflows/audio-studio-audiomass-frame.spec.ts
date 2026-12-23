import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { expect, test, type Page, type TestInfo } from '@playwright/test';

const assets = '/audiomass/v1/';
const fixture = '/__audiomass-fixture/audiomass-frame-parent';
const fixtureSource = resolve('e2e/workflows/fixtures/audiomass-frame-parent');
const vendor = resolve('vendor/audiomass');

async function openFixture(page: Page, testInfo: TestInfo, existingPolicy?: string) {
  const origin = new URL(String(testInfo.project.use.baseURL)).origin;
  const parentPolicy = existingPolicy ??
    (await page.request.get('/audio-studio')).headers()['content-security-policy'];
  const script = execFileSync('bun', [
    'build', fixtureSource + '.ts',
    '--target=browser', '--format=iife',
  ], { encoding: 'utf8' });
  await page.route(origin + fixture + '.html', (route) => route.fulfill({
    body: readFileSync(fixtureSource + '.html', 'utf8'),
    contentType: 'text/html',
    headers: { 'Content-Security-Policy': parentPolicy },
  }));
  await page.route(origin + fixture + '.js', (route) => route.fulfill({
    body: script,
    contentType: 'application/javascript',
  }));
  await page.goto(fixture + '.html');
  await expect(page.locator('#status')).toHaveText('Fixture loaded');
}

test('plays and mixes fixture audio in the packaged sandbox', async ({ page, request, browserName }, testInfo) => {
  const origin = new URL(String(testInfo.project.use.baseURL)).origin;
  const response = await request.get(assets + 'index.html');
  expect(response.ok()).toBe(true);
  expect(new URL(response.url()).pathname).toBe(assets + 'index.html');
  expect(response.headers()['content-type']).toContain('text/html');
  expect(response.headers()['x-frame-options']).toBe('SAMEORIGIN');
  const policy = response.headers()['content-security-policy'].split('; ');
  expect(policy).toContain('sandbox allow-scripts');
  const scripts = [...(await response.text()).matchAll(/<script>([\s\S]*?)<\/script>/g)];
  expect(scripts).toHaveLength(1);
  const scriptHash = createHash('sha256').update(scripts[0][1]).digest('base64');
  expect(policy.find((directive) => directive.startsWith('script-src '))).toBe("script-src 'sha256-" + scriptHash + "'");
  expect(response.headers()['referrer-policy']).toBe('no-referrer');
  expect(response.headers()['permissions-policy']).toContain('microphone=()');

  const { notices }: { notices: string[] } = JSON.parse(readFileSync(resolve(vendor, 'runtime-assets.json'), 'utf8'));
  await Promise.all(notices.map(async (asset) => {
    const file = await request.get(assets + asset);
    expect(file.ok(), asset).toBe(true);
    expect(new URL(file.url()).pathname).toBe(assets + asset);
    expect(await file.text(), asset).toBe(readFileSync(resolve(vendor, asset), 'utf8'));
  }));

  const shell = await request.get('/audio-studio');
  expect(shell.headers()['x-frame-options']).toBe('DENY');
  const parentPolicy = shell.headers()['content-security-policy'];
  const childRequests: string[] = [];
  const errors: string[] = [];
  page.on('request', (request) => {
    if (request.frame().parentFrame()) childRequests.push(request.url());
  });
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text());
  });
  await openFixture(page, testInfo, parentPolicy);
  const frame = page.frameLocator('iframe');
  await expect(frame.getByRole('textbox', { name: 'Channel name' })).toHaveValue('Fixture tone');

  const before = page.getByRole('button', { name: 'Before' });
  // WebKit's default Mac tab order uses Option-Tab to include buttons.
  const tab = browserName === 'webkit' ? 'Alt+Tab' : 'Tab';
  await before.focus();
  await page.keyboard.press(tab);
  const play = frame.getByRole('button', { name: 'Play', exact: true });
  await expect(play).toBeFocused();
  await page.keyboard.press('Shift+' + tab);
  await expect(before).toBeFocused();
  await page.keyboard.press(tab);
  await page.keyboard.press('Enter');
  await expect(frame.getByRole('status')).toHaveText('Playing');
  await expect(frame.getByRole('status')).toHaveAttribute('data-audible', 'true');
  await frame.getByRole('button', { name: 'Stop' }).click();
  await expect(frame.getByRole('status')).toHaveText('Stopped');

  await page.getByRole('button', { name: 'Mix fixture' }).click();
  await expect(page.locator('#status')).toHaveText(
    '{"frames":48000,"channels":2,"tone":true,"gap":true,"last":true}',
  );
  expect(childRequests).toEqual([origin + assets + 'index.html']);
  expect(errors).toEqual([]);
});

test('round-trips integer placements, fades, panning, mute, solo and a final frame', async ({ page }, testInfo) => {
  await openFixture(page, testInfo);
  const result = await page.evaluate(() => window.testAudioMass.shortMix());
  expect(result.arrangement).toEqual(result.expectedArrangement);
  expect(result.frames).toBe(27);
  const front = result.front as number[];
  expect(front[0]).toBeCloseTo(0);
  expect(front[1]).toBeCloseTo(0.1875);
  expect(result.gap).toEqual(Array(22).fill(0));
  const fade = result.fade as number[];
  expect(fade[0]).toBeCloseTo(0);
  expect(fade[1]).toBeCloseTo(0.0078125);
  expect(fade[2]).toBeCloseTo(0.03125);
  expect(result.last).toEqual([0.0625, 0]);
});

test('applies clip settings and round-trips a split through undo and redo in the sandbox', async ({ page }, testInfo) => {
  await openFixture(page, testInfo);
  const frame = page.frameLocator('iframe');
  const clips = () => page.evaluate(async () => (await window.testAudioMass.snapshot()).arrangement.clips);
  const fields = {
    'Position (s)': '0.125', 'Source in (s)': '0.125', 'Source out (s)': '0.875',
    'Fade in (s)': '0.0625', 'Fade out (s)': '0.125',
  };
  for (const [name, value] of Object.entries(fields)) {
    await frame.getByRole('spinbutton', { name, exact: true }).fill(value);
  }
  const apply = frame.getByRole('button', { name: 'Apply clip settings', exact: true });
  await apply.press('Enter');
  const trimmed = await clips();
  expect(trimmed).toMatchObject([{
    start_frame: 6_000, source_in_frame: 6_000, source_out_frame: 42_000,
    fade_in_frames: 3_000, fade_out_frames: 6_000,
  }]);

  const playhead = frame.getByRole('spinbutton', { name: 'Playhead (s)', exact: true });
  await playhead.fill('0.5');
  await playhead.press('Tab');
  await frame.getByRole('button', { name: 'Split at playhead', exact: true }).click();
  const split = await clips();
  expect(split).toMatchObject([
    { start_frame: 6_000, source_in_frame: 6_000, source_out_frame: 24_000 },
    { start_frame: 24_000, source_in_frame: 24_000, source_out_frame: 42_000 },
  ]);
  await frame.getByRole('button', { name: 'Undo', exact: true }).click();
  expect(await clips()).toEqual(trimmed);
  await frame.getByRole('button', { name: 'Redo', exact: true }).click();
  expect(await clips()).toEqual(split);
});

test('keeps crossfade pair IDs across a move and resamples an older take to its exact trim bound', async ({ page }, testInfo) => {
  await openFixture(page, testInfo);
  expect(await page.evaluate(() => window.testAudioMass.resample())).toEqual({ frames: 29 });
  const result = await page.evaluate(() => window.testAudioMass.crossfadeMix());
  expect(result.retainedPair).toEqual(result.expectedPair);
  const active = result.activeEdges as number[];
  expect(active[0]).toBeCloseTo(0.5);
  expect(active[1]).toBeCloseTo(0.5);
  expect(active[2]).toBeCloseTo(0.75 * Math.SQRT1_2);
  expect(active[3]).toBeCloseTo(0.25);
  expect(result.inactiveEdges).toEqual([0.5, 0.75, 0.75, 0.25]);
});

test('holds user edits during save and preserves the source on rejected replacement', async ({ page }, testInfo) => {
  await openFixture(page, testInfo);
  const frame = page.frameLocator('iframe');
  const mute = frame.getByRole('button', { name: 'Mute clip', exact: true });
  const gain = frame.getByRole('spinbutton', { name: 'Clip gain' });
  const initial = await page.evaluate(() => window.testAudioMass.snapshot());
  expect(initial.selectedTrackId).toBe('track');
  await page.evaluate(() => window.testAudioMass.port.request({ type: 'setEditLocked', locked: true }));
  await expect(mute).toBeDisabled();
  await expect(gain).toBeDisabled();
  expect(await page.evaluate(() => window.testAudioMass.port.request({
    type: 'reserveRecording', workingOverheadBytes: 1024,
  }))).toEqual({ frames: 14_352_000 });
  const budgetRefusal = await page.evaluate(async () => {
    try {
      await window.testAudioMass.port.request({ type: 'reserveRecording', workingOverheadBytes: 512 * 1024 * 1024 });
      return 'Accepted';
    } catch (error) {
      return String(error);
    }
  });
  expect(budgetRefusal).toContain('audio working memory limit');
  await page.keyboard.press('Delete');
  expect(await page.evaluate(() => window.testAudioMass.snapshot())).toEqual(initial);
  await page.evaluate(() => window.testAudioMass.port.request({ type: 'setEditLocked', locked: false }));
  const rejected = await page.evaluate(() => window.testAudioMass.prepareInvalidReplacement());
  expect(rejected).toMatch(/shorter than the selected trim/);
  expect(await page.evaluate(() => window.testAudioMass.snapshot())).toEqual(initial);

  await mute.click();
  await expect.poll(() => page.evaluate(() => window.testAudioMass.dirtyCount())).toBe(1);
  expect((await page.evaluate(() => window.testAudioMass.snapshot())).arrangement.clips[0].muted).toBe(true);
  await frame.getByRole('button', { name: 'Undo', exact: true }).click();
  await expect.poll(() => page.evaluate(() => window.testAudioMass.dirtyCount())).toBe(2);
  expect(await page.evaluate(() => window.testAudioMass.snapshot())).toEqual(initial);
  await frame.getByRole('button', { name: 'Redo', exact: true }).click();
  await expect.poll(() => page.evaluate(() => window.testAudioMass.dirtyCount())).toBe(3);
  expect((await page.evaluate(() => window.testAudioMass.snapshot())).arrangement.clips[0].muted).toBe(true);
});

test('refuses a recording at the clip limit even when the track has time left', async ({ page }, testInfo) => {
  await openFixture(page, testInfo);
  const result = await page.evaluate(async () => {
    const { port, snapshot } = window.testAudioMass;
    const { arrangement } = await snapshot();
    await port.request({ type: 'restore', arrangement: {
      ...arrangement, clips: Array.from({ length: 64 }, (_, index) => ({
        ...arrangement.clips[0], clip_id: `clip-${index}`,
      })),
    } });
    await port.request({ type: 'setEditLocked', locked: true });
    try {
      await port.request({ type: 'reserveRecording', workingOverheadBytes: 1024 });
      return 'Accepted';
    } catch (error) {
      return String(error);
    }
  });
  expect(result).toMatch(/64 clips/);
});

test('compresses only the selected source range and keeps original and undo samples', async ({ page }, testInfo) => {
  await openFixture(page, testInfo);
  await page.evaluate(() => window.testAudioMass.prepareEffects());
  const frame = page.frameLocator('iframe');
  const initial = await page.evaluate(() => window.testAudioMass.snapshot());
  await frame.getByRole('button', { name: 'Compress', exact: true }).click();
  await expect(frame.getByRole('status')).toHaveText('Compression applied');
  await expect.poll(() => page.evaluate(() => window.testAudioMass.effectStates())).toEqual([true, false]);
  const result = await page.evaluate(() => window.testAudioMass.confirmDerived());
  expect(result.derivedSource).toEqual({ sourceId: result.derivedSourceId, derivedFromSourceId: 'recording' });
  expect(result.derivedFrames).toBe(8_192);
  expect(result.derivedChannels).toBe(1);
  expect(result.exactPcm).toBe(true);
  expect(result.exactOnReopen).toBe(true);
  expect(result.original).toEqual([0.125, 0.5, -0.5, 0.125]);
  const endpoints = result.endpoints as number[];
  expect(endpoints[0]).toBe(0.125);
  expect(endpoints[1]).toBeGreaterThan(0);
  expect(endpoints[2]).toBeLessThan(0);
  expect(endpoints[3]).toBe(0.125);
  await frame.getByRole('button', { name: 'Undo', exact: true }).click();
  const undone = await page.evaluate(() => window.testAudioMass.snapshot());
  expect(undone.arrangement).toEqual(initial.arrangement);
  expect(undone.derivedSources).toEqual([]);
  await frame.getByRole('button', { name: 'Normalize peak' }).click();
  await expect(frame.getByRole('status')).toHaveText('Peak normalized');
  const normalized = await page.evaluate(() => window.testAudioMass.confirmDerived());
  expect(normalized.endpoints).toEqual([0.125, 32767 / 32768, -1, 0.125]);
});

test('rejects an oversized decode and transfers a full five-minute stereo mix', async ({ page }, testInfo) => {
  await openFixture(page, testInfo);
  const initial = await page.evaluate(() => window.testAudioMass.snapshot());
  expect(await page.evaluate(() => window.testAudioMass.loadRejected())).toMatch(/256 MiB decoded audio limit/);
  expect(await page.evaluate(() => window.testAudioMass.snapshot())).toEqual(initial);
  expect(await page.evaluate(() => window.testAudioMass.longMix())).toEqual({
    frames: 14_400_000, bytes: 115_200_000, wavBytes: 57_600_044, silence: [0, 0], last: [0.5, 0.5],
  });
});
