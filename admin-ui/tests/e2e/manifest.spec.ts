import { expect, test } from '@playwright/test';

test('each admin manifest icon is served at its declared image size', async ({ page, request }) => {
  const manifest = await request.get('/manifest.webmanifest');
  expect(manifest.status()).toBe(200);
  const { icons } = await manifest.json();
  expect(icons.length).toBeGreaterThan(0);
  await page.goto('/login');
  for (const icon of icons) {
    const url = new URL(icon.src, manifest.url());
    expect(url.origin).toBe(new URL(manifest.url()).origin);
    const response = await request.get(url.href);
    expect(response.status()).toBe(200);
    expect(response.headers()['content-type']).toContain(icon.type);
    const size = await page.evaluate(async (src) => {
      const image = new Image();
      image.src = src;
      await image.decode();
      return `${image.naturalWidth}x${image.naturalHeight}`;
    }, url.href);
    expect(size).toBe(icon.sizes);
  }
});
