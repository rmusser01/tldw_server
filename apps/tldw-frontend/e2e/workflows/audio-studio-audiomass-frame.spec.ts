import { execFileSync } from 'node:child_process';
import { createHash } from 'node:crypto';
import { readFileSync } from 'node:fs';
import { resolve } from 'node:path';
import { expect, test } from '@playwright/test';

const assets = '/audiomass/v1/';
const fixture = '/__audiomass-fixture/audiomass-frame-parent';
const fixtureSource = resolve('e2e/workflows/fixtures/audiomass-frame-parent');
const vendor = resolve('vendor/audiomass');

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
  const script = execFileSync('bun', [
    'build', fixtureSource + '.ts',
    '--target=browser', '--format=iife',
  ], { encoding: 'utf8' });
  const childRequests: string[] = [];
  const errors: string[] = [];
  page.on('request', (request) => {
    if (request.frame().parentFrame()) childRequests.push(request.url());
  });
  page.on('pageerror', (error) => errors.push(error.message));
  page.on('console', (message) => {
    if (message.type() === 'error') errors.push(message.text());
  });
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
  const frame = page.frameLocator('iframe');
  await expect(frame.getByText('Fixture tone')).toBeVisible();

  const before = page.getByRole('button', { name: 'Before' });
  // WebKit's default Mac tab order uses Option-Tab to include buttons.
  const tab = browserName === 'webkit' ? 'Alt+Tab' : 'Tab';
  await before.focus();
  await page.keyboard.press(tab);
  const play = frame.getByRole('button', { name: 'Play' });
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
