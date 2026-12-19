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
  let board: unknown;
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
          snapshot: { board, actors: { a: { name: 'Mira' } } },
        });
      case 'sessions/2/proposals':
        return send(list([]));
      case 'sessions/2/events': {
        if (!post) return send({ items: events });
        expect(request.postDataJSON().expected_last_event_sequence).toBe(events.length);
        const event = request.postDataJSON().events[0];
        if (event.event_type === 'board.set') board = event.event_payload;
        events.push({
          ...event,
          sequence_number: events.length + 1,
          source_type: 'user',
        });
        session.current_snapshot_version++;
        session.last_event_sequence++;
        return send({ committed_events: events, proposal: null });
      }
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
  await expect(page.getByText(/Snapshot 1 · 1 event/)).toBeVisible();
  const createMap = page.getByRole('button', { name: 'Create map' });
  await expect(createMap).toBeEnabled();
  await createMap.press('Enter');
  await page.getByLabel('Map name').fill('Lighthouse reef');
  await page.getByLabel('Place token').selectOption('a');
  await page.getByRole('gridcell', { name: /^C2/ }).press('Enter');
  await expect(page.getByRole('gridcell', { name: /^C2.*Mira/ })).toBeVisible();
  await page.getByRole('button', { name: 'Save map' }).press('Enter');
  await expect.poll(() => events.length).toBe(2);
  await page.reload({ waitUntil: 'domcontentloaded' });
  await expect(page.getByText('Meet at the lighthouse', { exact: true })).toBeVisible();
  await expect(page.getByRole('gridcell', { name: /^C2.*Mira/ })).toBeVisible();
  await expect
    .poll(() => page.evaluate(() => document.documentElement.scrollWidth))
    .toBeLessThanOrEqual(390);
});

test('DM and invited player exchange only public table messages in their workspaces', async ({
  page: dm,
  browser,
}, testInfo) => {
  test.setTimeout(120_000);
  const player = await browser.newPage({ baseURL: testInfo.project.use.baseURL });
  const messages: { actor_id: string; text: string; message_id: string }[] = [];
  const actors = { a: { name: 'Mira' } };
  const session = {
    id: 2,
    title: 'Harbor lights',
    campaign_id: 1,
    adapter_key: 'fate',
    status: 'active',
    version: 1,
    linked_chat_id: null,
    pending_proposal_count: 0,
  };
  const list = (items: unknown[]) => ({ items, total_count: items.length });
  try {
    for (const page of [dm, player]) {
      await seedAuth(page);
      await page.route('**/api/v1/rpg/**', async (route) => {
        const req = route.request();
        const path = new URL(req.url()).pathname.split('/rpg/')[1];
        const reply = (json: unknown) =>
          route.fulfill({
            json,
            headers: {
              'access-control-allow-origin': '*',
              'access-control-allow-headers': '*',
              'access-control-allow-methods': 'GET,POST,OPTIONS',
            },
          });
        if (req.method() === 'OPTIONS') return reply({});
        const version = messages.length;
        const cursor = { current_snapshot_version: version, last_event_sequence: version };
        if (req.method() === 'POST') {
          expect(req.headers()['idempotency-key']).toBeTruthy();
          const body = req.postDataJSON();
          expect(body.expected_last_event_sequence).toBe(version);
          if (page === dm) {
            expect(path).toBe('sessions/2/events');
            expect(body.events).toEqual([
              {
                event_type: 'table.message',
                event_payload: {
                  actor_id: 'GM',
                  text: 'What do you see?',
                  message_id: expect.any(String),
                },
              },
            ]);
            messages.push(body.events[0].event_payload);
          } else {
            expect(path).toBe('shared/7/sessions/2/actions');
            expect(body).toMatchObject({ actor_id: 'a', text: 'Two lanterns.' });
            messages.push({ actor_id: body.actor_id, text: body.text, message_id: 'm2' });
          }
          return reply({ sequence_number: messages.length });
        }
        if (page === player) {
          if (path === 'campaigns') return reply(list([]));
          if (path === 'rules/adapters') return reply({ adapters: [] });
          expect(path).toBe('shared/7/sessions/2');
          return reply({
            owner_id: 7,
            session_id: 2,
            role: 'player',
            actor_ids: ['a'],
            actors,
            messages,
            round: 1,
            current: 'a',
            last_event_sequence: version,
          });
        }
        switch (path) {
          case 'campaigns':
            return reply(
              list([
                {
                  id: 1,
                  title: 'The Forgotten Coast',
                  status: 'active',
                  default_adapter_key: 'fate',
                  version: 1,
                },
              ])
            );
          case 'campaigns/1/sessions':
            return reply(list([{ ...session, ...cursor }]));
          case 'sessions/2':
            return reply({ ...session, ...cursor });
          case 'sessions/2/party':
            return reply({
              owner_id: 7,
              session_id: 2,
              version: 1,
              members: [{ user_id: 9, role: 'player', actor_ids: ['a'] }],
            });
          case 'sessions/2/snapshot':
            return reply({
              snapshot_version: version,
              ...cursor,
              snapshot: { actors, scene: { title: 'Greywake Harbor' }, table_messages: messages },
            });
          case 'sessions/2/events':
            return reply({
              items: messages.map((event_payload, i) => ({
                sequence_number: i + 1,
                event_type: 'table.message',
                source_type: 'user',
                event_payload,
              })),
            });
          default:
            return route.fulfill({ status: 404 });
        }
      });
    }
    await dm.setViewportSize({ width: 1600, height: 960 });
    await dm.goto('/rpg', { waitUntil: 'domcontentloaded' });
    await expect(dm.getByRole('button', { name: 'Play Solo' })).toHaveAttribute(
      'aria-pressed',
      'true',
      { timeout: 45000 }
    );
    await expect(dm.getByRole('button', { name: 'Link chat' })).toBeVisible();
    await expect(dm.getByRole('heading', { name: 'Greywake Harbor' })).toBeVisible();
    await testInfo.attach('solo', { body: await dm.screenshot(), contentType: 'image/png' });
    await dm.getByRole('button', { name: 'Host a Game' }).click();
    await dm.getByText('Manage party', { exact: true }).click();
    await expect(dm.getByText('7/2', { exact: true })).toBeVisible();
    await dm.getByLabel('Session note').fill('Private clue behind the lantern');
    await dm.getByLabel('Public message').fill('What do you see?');
    await dm.getByRole('button', { name: 'Send message' }).click();
    const hostLog = dm.getByRole('list', { name: 'Table messages' });
    await expect(hostLog).toContainText('What do you see?');
    await player.goto('/rpg', { waitUntil: 'domcontentloaded' });
    await player.getByRole('button', { name: 'Join a Game' }).click();
    await player.getByLabel('Join code').fill('7/2');
    await player.getByRole('button', { name: 'Join', exact: true }).click();
    await expect(player.getByRole('list', { name: 'Table messages' })).toContainText(
      'What do you see?'
    );
    await expect(player.getByText('Private clue behind the lantern')).toHaveCount(0);
    await expect(player.getByLabel('Session note')).toHaveCount(0);
    await player.getByLabel('Public action').fill('Two lanterns.');
    await player.getByRole('button', { name: 'Send action' }).click();
    await expect(hostLog).toContainText('Two lanterns.');
    await expect(dm.getByLabel('Session note')).toHaveValue('Private clue behind the lantern');
    await testInfo.attach('host', { body: await dm.screenshot(), contentType: 'image/png' });
    await testInfo.attach('player', { body: await player.screenshot(), contentType: 'image/png' });
    await player.getByRole('button', { name: 'Leave', exact: true }).click();
    await expect(player.getByRole('list', { name: 'Table messages' })).toHaveCount(0);
  } finally {
    await player.close();
  }
});
