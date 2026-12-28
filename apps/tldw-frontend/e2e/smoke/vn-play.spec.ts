import type { Route } from '@playwright/test';
import { test, expect, seedAuth, SMOKE_LOAD_TIMEOUT } from './smoke.setup';
import { waitForAppShell } from '../utils/helpers';

const fulfillJson = async (route: Route, status: number, data: unknown) => {
  await route.fulfill({
    status,
    contentType: 'application/json',
    body: JSON.stringify(data),
  });
};

test.describe('VN play smoke', () => {
  test.use({ viewport: { width: 390, height: 844 } });

  test('creates a story session and fits the stage at phone width', async ({ page }) => {
    await seedAuth(page);
    await page.addInitScript(() => {
      localStorage.setItem('assistant_setup_dismissed', 'true');
    });

    const lead = { member_key: 'lead', stage_position: 'left', content_url: '/icon/32.png' };
    const guest = { member_key: 'guest', stage_position: 'right', content_url: '/icon/64.png' };
    const events: Array<Record<string, unknown>> = [];
    let session: Record<string, unknown> | null = null;

    await page.route(/\/api\/v1\/health(?:\/.*)?$/, async (route) => {
      await fulfillJson(route, 200, {
        status: 'ok',
        auth_mode: 'single_user',
        test_api_key: 'THIS-IS-A-SECURE-KEY-123-LOCAL-TEST',
      });
    });

    await page.route(/\/api\/v1\/persona\/profiles(?:\?.*)?$/, async (route) => {
      await fulfillJson(route, 200, [{ id: 'smoke-profile', name: 'Smoke profile' }]);
    });

    await page.route(/\/api\/v1\/vn\/vn-play(?:\/.*)?$/, async (route) => {
      const request = route.request();
      const url = new URL(request.url());
      const method = request.method().toUpperCase();
      const path = url.pathname.replace('/api/v1/vn/vn-play', '');

      if (method === 'GET' && path === '/setup-options') {
        await fulfillJson(route, 200, {
          characters: [
            {
              id: 7,
              name: 'Mira Vale',
              description_preview: 'Archive guide',
              tags: ['archive', 'story'],
              favorite: false,
              deleted: false,
              has_image: true,
            },
          ],
          selected_character: null,
          asset_packs: [
            {
              id: 12,
              title: 'Moonlit Archive Pack',
              primary_character_id: 7,
              content_rating: 'general',
              status: 'approved',
              trust_level: 'local',
              trust_source: 'local_pack',
              ready: true,
              readiness_status: 'ready',
              readiness_warnings: [],
              readiness_errors: [],
              compatibility: { status: 'compatible', reason_codes: [] },
              warning_summary: {
                highest_severity: 'info',
                requires_acknowledgement: false,
                warnings: [],
              },
              recommended: true,
            },
          ],
          defaults: {
            mode: 'story',
            character_id: 7,
            asset_pack_id: 12,
            content_rating: 'general',
          },
          pagination: {
            characters: { limit: 25, offset: 0, has_more: false, total: 1 },
            asset_packs: { limit: 25, offset: 0, has_more: false, total: 1 },
          },
          empty_states: [],
          generated_at: '2026-05-09T15:00:00Z',
        });
        return;
      }

      if (method === 'GET' && path === '/sessions') {
        await fulfillJson(route, 200, session ? [session] : []);
        return;
      }

      if (method === 'POST' && path === '/sessions') {
        const body = request.postDataJSON() as Record<string, unknown>;
        session = {
          id: 1,
          owner_user_id: 42,
          mode: body.mode,
          title: body.title,
          status: 'active',
          primary_character_id: body.primary_character_id,
          vn_asset_pack_id: body.vn_asset_pack_id,
          scene_version: 0,
          scene_state: {
            scene_version: 0,
            active_sprites: [lead, guest],
            visible_choices: [{ id: 'c1', text: 'Open the door' }],
          },
        };
        await fulfillJson(route, 201, session);
        return;
      }

      if (method === 'GET' && path === '/sessions/1') {
        await fulfillJson(route, 200, session);
        return;
      }

      if (method === 'GET' && path === '/sessions/1/events') {
        await fulfillJson(route, 200, events);
        return;
      }

      if (method === 'POST' && path === '/sessions/1/turn') {
        const modelTurn = {
          id: 2,
          session_id: 1,
          owner_user_id: 42,
          sequence_number: 2,
          event_type: 'model_turn',
          event_payload: {
            dialogue: [{ speaker: 'Mira', text: 'The door opens onto the archive.' }],
          },
          source: 'model',
        };
        events.push(modelTurn);
        session = {
          ...(session ?? {}),
          scene_version: 1,
          scene_state: {
            scene_version: 1,
            active_sprites: [guest, { ...lead, content_url: '/icon/48.png' }],
            location_key: 'archive',
            background: { item_id: 13, content_url: '/icon/128.png' },
            visible_choices: [{ id: 'c2', text: 'Step inside' }],
          },
        };
        await fulfillJson(route, 200, {
          turn_request_id: 4,
          status: 'completed',
          scene_version: 1,
          scene_state: session.scene_state,
          events: [modelTurn],
        });
        return;
      }

      await fulfillJson(route, 404, { detail: `unhandled vn-play mock route: ${method} ${path}` });
    });

    await page.goto('/vn-play');
    await waitForAppShell(page, SMOKE_LOAD_TIMEOUT);

    await expect(page.getByRole('heading', { name: 'VN play' })).toBeVisible();
    await page.getByRole('button', { name: 'New Story' }).click();
    await page.getByLabel('Title').fill('Smoke Story');
    await expect(page.getByLabel('Character', { exact: true })).toBeVisible();
    await page.getByLabel('Character', { exact: true }).selectOption('7');
    await page.getByLabel('VN asset pack', { exact: true }).selectOption('12');
    await page.getByRole('button', { name: 'Create session' }).click();

    await expect(page.getByText('Selected session: Smoke Story')).toBeVisible();
    const left = page.locator('[data-stage-position="left"]');
    const right = page.locator('[data-stage-position="right"]');
    await expect(right.locator('img[data-scene-asset-loaded]')).toBeVisible();
    const guestBefore = await right.boundingBox();
    await page.getByRole('button', { name: 'Open the door' }).click();
    await expect(left.locator('img[data-scene-asset-loaded]')).toHaveAttribute('src', '/icon/48.png');
    await expect(right.locator('img[data-scene-asset-loaded]')).toHaveAttribute('src', '/icon/64.png');
    const guestAfter = await right.boundingBox();
    expect(guestAfter!.x).toBeCloseTo(guestBefore!.x, 1);
    expect(guestAfter!.x + guestAfter!.width).toBeLessThanOrEqual(390);
    await expect(page.getByRole('button', { name: 'Step inside' })).toBeEnabled();

    await expect(page.getByText('The door opens onto the archive.')).toBeVisible();
    const background = page.getByAltText('Scene background');
    await expect(background).toBeVisible();
    await expect.poll(() => background.evaluate(
      (image) => image.getBoundingClientRect().right <= document.documentElement.clientWidth,
    )).toBe(true);
    await expect(page.getByText('Scene version')).toBeVisible();
    await expect(page.getByText('1').first()).toBeVisible();
  });
});

test('keeps generation history with the session in the address bar', async ({ page }) => {
  await seedAuth(page);
  const titles = ['First Door', 'Second Door'];
  const sessions = titles.map((title, index) => ({
    id: index + 1, title, mode: 'freeform', primary_character_id: 1, vn_asset_pack_id: 2,
    scene_version: 1, scene_state: { scene_version: 1 },
  }));
  const history: number[] = [];
  await page.route(/\/api\/v1\/vn\/vn-play\/sessions(?:[/?].*)?$/, async (route) => {
    const path = new URL(route.request().url()).pathname.split('/sessions')[1];
    if (!path) return fulfillJson(route, 200, sessions);
    const match = path.match(/^\/(\d+)\/script\/generations$/);
    if (match) {
      history.push(Number(match[1]));
      return fulfillJson(route, 200, { items: [], pagination: { limit: 25, offset: 0, total: 0, has_more: false } });
    }
    return fulfillJson(route, 200, []);
  });

  await page.goto('/vn-play/sessions/9999/generations', { waitUntil: 'domcontentloaded' });
  await expect(page.getByText('Session 9999 was not found.')).toBeVisible({ timeout: SMOKE_LOAD_TIMEOUT });
  expect(history).toEqual([]);

  await page.getByRole('button', { name: /Second Door/ }).focus();
  await page.keyboard.press('Enter');
  await expect(page).toHaveURL(/\/vn-play\/sessions\/2\/generations$/);
  await expect(page.getByText('Selected session: Second Door')).toBeVisible();
  await expect.poll(() => history.at(-1)).toBe(2);
  await page.reload({ waitUntil: 'domcontentloaded' });
  await expect(page.getByText('Selected session: Second Door')).toBeVisible({ timeout: SMOKE_LOAD_TIMEOUT });
  expect(history).not.toContain(1);

  await page.goBack();
  await expect(page.getByText('Session 9999 was not found.')).toBeVisible();
  await page.getByRole('link', { name: 'Back to sessions' }).click();
  await expect(page.getByText('Selected session: First Door')).toBeVisible();
  await expect.poll(() => history.at(-1)).toBe(1);

  await page.goto('/vn-play/sessions/bad/generations', { waitUntil: 'domcontentloaded' });
  await expect(page.getByText('Invalid session ID.')).toBeVisible();
  await expect(page.getByRole('link', { name: 'Back to sessions' })).toHaveAttribute('href', '/vn-play');
});
