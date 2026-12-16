import { expect, test } from '@playwright/test';
import { seedAuth } from '../smoke/smoke.setup';

test('create and resume a campaign with a keyboard at phone width', async ({ page }) => {
  test.setTimeout(120_000);
  await page.setViewportSize({ width: 390, height: 844 });
  await seedAuth(page);
  const campaign = {
    id: 1,
    title: 'Salt Road',
    status: 'active',
    default_adapter_key: 'fate',
    version: 1,
  };
  const session = {
    id: 2,
    campaign_id: 1,
    title: 'The coast',
    status: 'active',
    adapter_key: 'fate',
    adapter_version: '1.0.0',
    version: 1,
    current_snapshot_version: 0,
    last_event_sequence: 0,
    pending_proposal_count: 0,
    linked_chat_id: null,
  };
  let created = false;
  let playing = false;
  const events: object[] = [];
  const list = (items: object[]) => ({ items, total_count: items.length, limit: 50, offset: 0 });
  await page.route('**/api/v1/rpg/**', async (route) => {
    const request = route.request();
    const path = new URL(request.url()).pathname.split('/rpg/')[1];
    const post = request.method() === 'POST';
    const send = (json: unknown) =>
      route.fulfill({ json, headers: { 'access-control-allow-origin': '*' } });
    if (request.method() === 'OPTIONS')
      return route.fulfill({
        status: 204,
        headers: {
          'access-control-allow-origin': '*',
          'access-control-allow-headers': '*',
          'access-control-allow-methods': 'GET,POST',
        },
      });
    if (post) expect(request.headers()['idempotency-key']).toBeTruthy();
    switch (path) {
      case 'rules/adapters':
        return send({ adapters: [{ adapter_key: 'fate', display_name: 'Fate Core' }] });
      case 'campaigns':
        if (!post) return send(list(created ? [campaign] : []));
        expect(request.postDataJSON()).toMatchObject({
          title: campaign.title,
          default_adapter_key: 'fate',
        });
        created = true;
        return send(campaign);
      case 'campaigns/1/sessions':
        if (!post) return send(list(playing ? [session] : []));
        expect(request.postDataJSON()).toMatchObject({ title: session.title, adapter_key: 'fate' });
        playing = true;
        return send(session);
      case 'sessions/2':
        return send(session);
      case 'sessions/2/snapshot':
        return send({
          snapshot_version: events.length,
          last_event_sequence: events.length,
          snapshot: { actors: { a: { name: 'Mira' } } },
        });
      case 'sessions/2/proposals':
        return send(list([]));
      case 'sessions/2/events':
        if (!post) return send({ items: events });
        expect(request.postDataJSON().expected_last_event_sequence).toBe(events.length);
        events.push({
          ...request.postDataJSON().events[0],
          sequence_number: 1,
          source_type: 'user',
        });
        session.current_snapshot_version++;
        session.last_event_sequence++;
        return send({ committed_events: events, proposal: null });
      default:
        return route.fulfill({ status: 404 });
    }
  });
  await page.goto('/rpg', { waitUntil: 'domcontentloaded' });
  const title = page.getByLabel('Campaign title');
  await expect(title).toBeVisible({ timeout: 45000 });
  await title.fill(campaign.title);
  await page.getByLabel('Rules system').selectOption('fate');
  await page.keyboard.press('Tab');
  await page.keyboard.press('Enter');
  const sessionTitle = page.getByLabel('Session title');
  await sessionTitle.fill(session.title);
  await sessionTitle.press('Enter');
  await expect(page.locator('summary').getByText('Mira', { exact: true })).toBeVisible();
  await page.getByLabel('Session note').fill('Meet at the lighthouse');
  await page.getByRole('button', { name: 'Save note' }).press('Enter');
  await expect.poll(() => events.length).toBe(1);
  await page.reload({ waitUntil: 'domcontentloaded' });
  await expect(page.getByText('Meet at the lighthouse', { exact: true })).toBeVisible();
  await expect
    .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
    .toBeLessThanOrEqual(390);
});
