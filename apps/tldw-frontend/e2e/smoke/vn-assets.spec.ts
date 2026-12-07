import type { Route } from '@playwright/test';
import { VN_COMMAND_STORAGE_KEY, type VNPendingCommand } from '../../lib/vnGenerationRecovery';
import { test, expect, seedAuth, SMOKE_LOAD_TIMEOUT } from './smoke.setup';
import { waitForAppShell, waitForVisualSettle } from '../utils/helpers';

const fulfillJson = async (route: Route, status: number, data: unknown) => {
  await route.fulfill({
    status,
    contentType: 'application/json',
    body: JSON.stringify(data),
  });
};

test.describe('VN asset packs smoke', () => {
  test('creates a pack, applies a matrix, and reviews mocked variants', async ({ page }) => {
    await seedAuth(page);
    await page.addInitScript(() => {
      localStorage.setItem('assistant_setup_dismissed', 'true');
    });

    let packs: Array<Record<string, unknown>> = [];
    let slots: Array<Record<string, unknown>> = [];
    let items: Array<Record<string, unknown>> = [];
    let lastExportBody: Record<string, unknown> | null = null;
    let lastMatrixBody: Record<string, unknown> | null = null;
    let lastReviewBody: Record<string, unknown> | null = null;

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
    await page.route(/\/api\/v1\/users\/me\/profile(?:\?.*)?$/, async (route) => {
      await fulfillJson(route, 200, { user: { id: 1, is_active: true } });
    });

    await page.route(/\/api\/v1\/vn\/vn-assets(?:\/.*)?$/, async (route) => {
      const request = route.request();
      const url = new URL(request.url());
      const method = request.method().toUpperCase();
      const path = url.pathname.replace('/api/v1/vn/vn-assets', '');

      if (method === 'GET' && path === '/starter-matrices') {
        await fulfillJson(route, 200, {
          matrices: [
            {
              key: 'starter',
              title: 'Starter',
              slot_count: 8,
              planned_output_count: 24,
              asset_types: ['background', 'sprite', 'cg'],
            },
          ],
        });
        return;
      }

      if (method === 'GET' && path === '/packs') {
        await fulfillJson(route, 200, packs);
        return;
      }

      if (method === 'POST' && path === '/packs') {
        const body = request.postDataJSON() as Record<string, unknown>;
        const created = {
          id: 1,
          owner_user_id: 1,
          title: body.title,
          primary_character_id: body.primary_character_id,
          planned_output_count: 0,
          status: 'draft',
        };
        packs = [created];
        items = [
          {
            id: 11,
            pack_id: 1,
            slot_id: 4,
            variant_index: 0,
            generated_file_id: 101,
            mime_type: 'image/png',
            width: 512,
            height: 768,
            review_status: 'draft',
            preferred: false,
            source: 'generated',
          },
        ];
        await fulfillJson(route, 201, created);
        return;
      }

      if (method === 'GET' && path === '/packs/1/slots') {
        await fulfillJson(route, 200, slots);
        return;
      }

      if (method === 'GET' && path === '/packs/1/items') {
        await fulfillJson(route, 200, items);
        return;
      }

      if (method === 'GET' && path === '/packs/1/generation') {
        await fulfillJson(route, 200, {
          status: 'idle',
          planned_count: slots.length,
          completed_count: 0,
          failed_count: 0,
        });
        return;
      }

      if (method === 'GET' && path === '/packs/1/generation/preflight') {
        await fulfillJson(route, 200, {
          scope: 'api_process_configuration', worker_health: 'unknown',
          local_workers_enabled: true, warnings: [], slots: [],
        });
        return;
      }

      if (method === 'GET' && path === '/packs/1/readiness') {
        await fulfillJson(route, 200, {
          ready: false,
          status: 'not_ready',
          warnings: [],
          errors: [],
        });
        return;
      }

      if (method === 'POST' && path === '/packs/1/matrix/apply') {
        lastMatrixBody = request.postDataJSON() as Record<string, unknown>;
        slots = [
          {
            id: 4,
            pack_id: 1,
            asset_type: 'sprite',
            slot_key: 'sprite_neutral',
            labels: { expression: 'neutral' },
            variant_count: 1,
            width: 512,
            height: 768,
            status: 'reviewing',
          },
        ];
        await fulfillJson(route, 200, slots);
        return;
      }

      if (method === 'POST' && path === '/packs/1/export') {
        lastExportBody = request.postDataJSON() as Record<string, unknown>;
        await fulfillJson(route, 202, {
          job_id: '700',
          portability_job_id: 8,
          operation: 'export',
          pack_id: 1,
          status: 'queued',
          stage: 'queued',
          download_url: null,
        });
        return;
      }

      if (method === 'POST' && path === '/packs/1/items/bulk-review') {
        lastReviewBody = request.postDataJSON() as Record<string, unknown>;
        items = items.map((item) =>
          item.id === 11 ? { ...item, review_status: 'approved' } : item
        );
        await fulfillJson(route, 200, items);
        return;
      }

      await fulfillJson(route, 404, { detail: `unhandled vn-assets mock route: ${method} ${path}` });
    });

    await page.goto('/vn-assets');
    await waitForAppShell(page, SMOKE_LOAD_TIMEOUT);

    await expect(page.getByRole('heading', { name: 'VN asset packs' })).toBeVisible();
    await expect(page.getByText('No asset packs yet.')).toBeVisible();

    await page.getByLabel('Pack title').fill('Orbital Library');
    await page.getByLabel('Primary character ID').fill('42');
    await page.getByRole('button', { name: 'Create pack' }).click();

    await expect(page.getByText('Selected pack: Orbital Library')).toBeVisible();
    await expect(page.getByText('Character 42').first()).toBeVisible();

    await page.getByRole('button', { name: 'Apply starter matrix' }).click();
    await expect.poll(() => lastMatrixBody).toMatchObject({
      matrix_key: 'starter',
      overrides: { variant_count: 1 },
    });

    await expect(page.getByLabel('Select item 11')).toBeVisible();
    await page.getByLabel('Select item 11').check();
    await page.getByRole('button', { name: 'Approve selected' }).click();

    await expect.poll(() => lastReviewBody).toMatchObject({
      item_ids: [11],
      review_status: 'approved',
    });
    await expect(page.getByText('approved').first()).toBeVisible();

    await page.getByLabel('Include character payload').check();
    await page.getByLabel('Include full provenance').check();
    await page.getByRole('button', { name: 'Export backup bundle' }).click();

    await expect.poll(() => lastExportBody).toMatchObject({
      include_character_payload: true,
      include_full_provenance: true,
      include_world_book_payloads: false,
      strict: false,
      warn_for_sharing: true,
    });
    await expect(page.getByText('Export job: 700')).toBeVisible();
  });

  test('replays an ambiguous generation request after a browser reload', async ({ page }) => {
    await seedAuth(page);
    await page.addInitScript(() => {
      localStorage.setItem('assistant_setup_dismissed', 'true');
    });
    const submittedRequests: Array<VNPendingCommand['request']> = [];
    let submittedServer: string | undefined;
    await page.route(/\/api\/v1\/health(?:\/.*)?$/, async (route) => {
      await fulfillJson(route, 200, {
        status: 'ok', auth_mode: 'single_user',
        test_api_key: 'THIS-IS-A-SECURE-KEY-123-LOCAL-TEST',
      });
    });
    await page.route(/\/api\/v1\/users\/me\/profile(?:\?.*)?$/, async (route) => {
      await fulfillJson(route, 200, { user: { id: 1, is_active: true } });
    });
    await page.route(/\/api\/v1\/persona\/profiles(?:\?.*)?$/, async (route) => {
      await fulfillJson(route, 200, [{ id: 'smoke-profile', name: 'Smoke profile' }]);
    });
    await page.route(/\/api\/v1\/vn\/vn-assets(?:\/.*)?$/, async (route) => {
      const request = route.request();
      const path = new URL(request.url()).pathname.replace('/api/v1/vn/vn-assets', '');
      if (request.method() === 'GET' && path === '/starter-matrices') {
        await fulfillJson(route, 200, { matrices: [] });
      } else if (request.method() === 'GET' && path === '/packs') {
        await fulfillJson(route, 200, [{
          id: 1, owner_user_id: 1, title: 'Reload Pack', primary_character_id: 42,
          status: 'draft',
        }]);
      } else if (request.method() === 'GET' && path === '/packs/1/slots') {
        await fulfillJson(route, 200, [{
          id: 4, pack_id: 1, asset_type: 'sprite', slot_key: 'neutral',
          variant_count: 1, status: 'failed', last_error: 'interrupted',
        }]);
      } else if (request.method() === 'GET' && path === '/packs/1/items') {
        await fulfillJson(route, 200, []);
      } else if (request.method() === 'GET' && path === '/packs/1/generation') {
        await fulfillJson(route, 200, {
          status: submittedRequests.length > 1 ? 'queued' : 'failed', batch_id: 51,
        });
      } else if (request.method() === 'GET' && path === '/packs/1/readiness') {
        await fulfillJson(route, 200, {
          ready: false, status: 'not_ready', warnings: [], errors: [],
        });
      } else if (request.method() === 'GET' && path === '/packs/1/generation/preflight') {
        await fulfillJson(route, 200, {
          scope: 'api_process_configuration', worker_health: 'unknown',
          local_workers_enabled: true, warnings: [], slots: [],
        });
      } else if (request.method() === 'POST' && path === '/packs/1/generate') {
        const body = request.postDataJSON() as VNPendingCommand['request'];
        const url = new URL(request.url());
        submittedServer = `${url.origin}${url.pathname.replace('/vn/vn-assets/packs/1/generate', '')}`;
        submittedRequests.push(body);
        await fulfillJson(route, submittedRequests.length === 1 ? 503 : 202, {
          status: 'queued', batch_id: 51,
        });
      } else {
        await fulfillJson(route, 404, { detail: `unhandled VN asset route: ${path}` });
      }
    });

    await page.goto('/vn-assets');
    await waitForAppShell(page, SMOKE_LOAD_TIMEOUT);
    await page.getByRole('button', { name: 'Start generation' }).click();
    await expect.poll(() => submittedRequests.length).toBe(1);
    expect(submittedRequests[0]).toEqual({ idempotency_key: expect.any(String) });
    await expect.poll(() => page.evaluate((key) => {
      const raw = sessionStorage.getItem(key);
      return raw === null ? null : JSON.parse(raw);
    }, VN_COMMAND_STORAGE_KEY)).toEqual({
      version: 1,
      scope: { server: submittedServer, principal: '1' },
      commands: [{ packId: 1, request: submittedRequests[0] }],
    });
    expect(await page.evaluate(
      () => Object.keys(sessionStorage).filter((key) => key.startsWith('vn-assets:pending-generation:'))
    )).toEqual([]);

    await page.reload();

    const recover = page.getByRole('button', { name: 'Recover pending request' });
    await expect(recover).toBeEnabled();
    expect(submittedRequests).toHaveLength(1);
    expect(await page.evaluate((key) => {
      const raw = sessionStorage.getItem(key);
      return raw === null ? null : JSON.parse(raw);
    }, VN_COMMAND_STORAGE_KEY)).toEqual({
      version: 1,
      scope: { server: submittedServer, principal: '1' },
      commands: [{ packId: 1, request: submittedRequests[0] }],
    });
    await recover.click();
    await expect.poll(() => submittedRequests.length).toBe(2);
    expect(submittedRequests[1]).toEqual(submittedRequests[0]);
    await expect(page.getByRole('status', { name: 'Generation status' })).toContainText('queued');
    await expect.poll(() => page.evaluate(
      (key) => sessionStorage.getItem(key), VN_COMMAND_STORAGE_KEY
    )).toBeNull();
    await page.reload();
    await waitForAppShell(page, SMOKE_LOAD_TIMEOUT);
    await expect(page.getByRole('status', { name: 'Generation status' })).toContainText('queued');
    expect(submittedRequests).toHaveLength(2);
    expect(await page.evaluate((key) => sessionStorage.getItem(key), VN_COMMAND_STORAGE_KEY)).toBeNull();
  });
});

for (const viewport of [{ width: 1440, height: 1000 }, { width: 390, height: 844 }]) {
  test(`VN generation retries a failed slot and refreshes progress at ${viewport.width}px`, async ({ page }, testInfo) => {
    await page.setViewportSize(viewport);
    await seedAuth(page);
    const requests: Array<VNPendingCommand['request']> = [];
    let retried = false;
    let failedSourceBatchId = 1;
    const slot = {
      id: 12, pack_id: 7, slot_key: 'sprite_neutral', asset_type: 'sprite',
      variant_count: 1, status: 'failed', last_error: 'image_backend_unavailable',
    };
    await page.route(/\/api\/v1\/users\/me\/profile(?:\?.*)?$/, async (route) => {
      await fulfillJson(route, 200, { user: { id: 1, is_active: true } });
    });
    await page.route(/\/api\/v1\/vn\/vn-assets(?:\/.*)?$/, async (route) => {
      const path = new URL(route.request().url()).pathname.replace('/api/v1/vn/vn-assets', '');
      if (path === '/starter-matrices') return fulfillJson(route, 200, { matrices: [] });
      if (path === '/packs') return fulfillJson(route, 200, [
        { id: 7, owner_user_id: 1, title: 'Recovery pack', primary_character_id: 42, status: 'draft' },
      ]);
      if (path === '/packs/7/slots') return fulfillJson(route, 200, [
        retried ? { ...slot, status: 'reviewing', last_error: null } : slot,
      ]);
      if (path === '/packs/7/items') return fulfillJson(route, 200, []);
      if (path === '/packs/7/readiness') return fulfillJson(route, 200, {
        ready: false, status: 'not_ready', warnings: [], errors: [],
      });
      if (path === '/packs/7/generation/preflight') return fulfillJson(route, 200, {
        scope: 'api_process_configuration', worker_health: 'unknown',
        local_workers_enabled: false,
        warnings: ['Local generation workers are not both enabled. Enable them or confirm that separate workers are running.'],
        slots: [{ slot_id: 12, backend: null, model: null, status: 'unavailable',
          message: 'Enable the selected image backend before retrying.' }],
        storage: {
          registered_bytes: 524288,
          approved_bytes: 0,
          estimated_output_bytes: 2097152,
          unknown_output_count: 0,
          estimate_fits_quota: false,
        },
      });
      if (path === '/packs/7/generation') return fulfillJson(route, 200, {
        status: retried ? 'completed' : 'failed',
        batch_id: retried ? 3 : failedSourceBatchId,
        failed_count: retried ? 0 : failedSourceBatchId, completed_count: retried ? 1 : 0,
        failed_slot_batch_ids: retried ? {} : { 12: failedSourceBatchId },
        failed_slot_recipe_available: retried ? {} : { 12: true },
      });
      if (path === '/packs/7/slots/12/retry') {
        requests.push(route.request().postDataJSON());
        if (requests.length === 1) return route.abort('failed');
        retried = true;
        return fulfillJson(route, 202, { status: 'queued', batch_id: 3 });
      }
      return fulfillJson(route, 404, { detail: 'Unexpected VN test request' });
    });
    await page.goto('/vn-assets');
    await waitForAppShell(page, SMOKE_LOAD_TIMEOUT);
    const retry = page.getByRole('button', { name: 'Retry sprite_neutral' });
    await expect(retry).toBeEnabled();
    await expect(page.getByText('Stored in this pack')).toBeVisible();
    const storageEstimate = page.getByText('2 MB', { exact: true });
    await storageEstimate.scrollIntoViewIfNeeded();
    await expect(storageEstimate).toBeInViewport();
    await expect(page.getByText('Generation may exceed your available storage.')).toBeVisible();
    await waitForVisualSettle(page, SMOKE_LOAD_TIMEOUT);
    await page.screenshot({ path: testInfo.outputPath('generation-failure.png'), fullPage: true });
    await retry.click();
    await expect.poll(() => requests.length).toBe(1);
    expect(requests[0]).toEqual({ idempotency_key: expect.any(String), source_batch_id: 1 });
    await expect(retry).toBeDisabled();
    const recover = page.getByRole('button', { name: 'Recover pending request' });
    await expect(recover).toBeEnabled();
    // Another batch for this slot can fail while the original request is unresolved.
    failedSourceBatchId = 2;
    await page.reload();
    await expect(recover).toBeEnabled();
    await expect(page.locator('dt').filter({ hasText: /^Failed$/ }).locator('..').locator('dd')).toHaveText('2');
    expect(requests).toHaveLength(1);
    await recover.click();
    await expect.poll(() => requests.length).toBe(2);
    expect(requests[1]).toEqual(requests[0]);
    await expect(page.getByRole('status', { name: 'Generation status' })).toHaveText('completed');
    await expect(retry).toHaveCount(0);
    const overflowingElements = await page.evaluate(() => Array.from(document.querySelectorAll('main *'))
      .filter((element) => element.getBoundingClientRect().right > window.innerWidth)
      .map((element) => ({ tag: element.tagName, className: element.className,
        width: element.getBoundingClientRect().width, text: element.textContent?.slice(0, 60) })));
    expect(overflowingElements).toEqual([]);
    await waitForVisualSettle(page, SMOKE_LOAD_TIMEOUT);
    await page.screenshot({ path: testInfo.outputPath('generation-recovered.png'), fullPage: true });
  });
}
