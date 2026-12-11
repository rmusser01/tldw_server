import { randomUUID } from 'node:crypto';
import { readFile } from 'node:fs/promises';
import { chromium, expect, test, type APIRequestContext, type APIResponse, type Page } from '@playwright/test';
import { seedAuth, TEST_CONFIG } from '../utils/helpers';

const rawApiOrigin = process.env.TLDW_AUDIOMASS_E2E_API_URL;
const disabledApiOrigin = process.env.TLDW_AUDIOMASS_E2E_DISABLED_API_URL;
const projectRoot = '/api/v1/audio-studio/projects';
const sectionId = 'opening';
const frameCount = 48_000;
const headers = { 'X-API-KEY': TEST_CONFIG.apiKey };

async function json<T>(response: APIResponse): Promise<T> {
  expect(response.ok(), `${response.status()} ${new URL(response.url()).pathname}`).toBe(true);
  return response.json();
}

function voiceFixture() {
  const wav = Buffer.alloc(44 + frameCount * 2);
  wav.write('RIFF', 0);
  wav.writeUInt32LE(wav.length - 8, 4);
  wav.write('WAVEfmt ', 8);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(1, 22);
  wav.writeUInt32LE(48_000, 24);
  wav.writeUInt32LE(96_000, 28);
  wav.writeUInt16LE(2, 32);
  wav.writeUInt16LE(16, 34);
  wav.write('data', 36);
  wav.writeUInt32LE(frameCount * 2, 40);
  for (let index = 0; index < frameCount - 1; index++) {
    wav.writeInt16LE(Math.round(4000 * Math.sin(index * 2 * Math.PI * 440 / 48_000)), 44 + index * 2);
  }
  wav.writeInt16LE(16_384, wav.length - 2);
  return wav;
}

function importVoiceFixture(page: Page) {
  return page.locator('input[type=file][aria-label="Import WAV file"]').setInputFiles({
    name: 'opening.wav', mimeType: 'audio/wav', buffer: voiceFixture(),
  });
}

async function createSection(request: APIRequestContext, apiOrigin: string) {
  const title = `Section audio ${randomUUID()}`;
  const created = await json<{ project_id: string; current_revision_id: string }>(
    await request.post(apiOrigin + projectRoot, { headers, data: { workflow: 'narration', title } }),
  );
  const projectPath = `${projectRoot}/${encodeURIComponent(created.project_id)}`;
  const sectionPath = `${projectPath}/sections/${sectionId}`;
  const cleanup = async () => {
    const response = await request.get(apiOrigin + projectPath, { headers });
    if (!response.ok()) return;
    const { current_revision_id } = await response.json();
    await request.delete(apiOrigin + projectPath, { headers, data: { base_revision_id: current_revision_id } });
  };
  try {
    const section = await json<{ current_revision_id: string }>(await request.put(apiOrigin + sectionPath, {
      headers,
      data: { title: 'Opening', body_text: 'An opening voiceover.', base_revision_id: created.current_revision_id },
    }));
    const url = `/audio-studio?workflow=narration&project=${encodeURIComponent(created.project_id)}`;
    return {
      title, projectPath, editorPath: sectionPath + '/editor',
      currentRevisionId: section.current_revision_id, url, cleanup,
    };
  } catch (error) {
    await cleanup();
    throw error;
  }
}

async function openStudio(
  page: Page, url: string, webOrigin: string,
  serverUrl = process.env.TLDW_AUDIOMASS_E2E_WEB_API_URL ?? webOrigin,
) {
  await seedAuth(page, {
    serverUrl,
    allowOffline: false,
  });
  await page.goto(webOrigin + url);
}

test('saves and reopens section audio, renders the saved frames, and downloads after archive', async ({
  page, request, baseURL,
}, info) => {
  test.skip(!rawApiOrigin, 'Set TLDW_AUDIOMASS_E2E_API_URL to a real Audio Studio API with section editing enabled.');
  const apiOrigin = new URL(rawApiOrigin!).origin;
  const { title, projectPath, editorPath, url, cleanup } = await createSection(request, apiOrigin);
  try {
    await openStudio(page, url, baseURL ?? apiOrigin);
    const edit = page.getByRole('button', { name: 'Edit audio', exact: true });
    await expect(edit).toBeEnabled();
    await edit.focus();
    await edit.press('Enter');
    await expect(page.getByRole('heading', { name: 'Opening' })).toBeFocused();
    const frame = page.frameLocator('iframe[title="AudioMass section editor"]');
    await expect(frame.getByRole('status')).toHaveText('No audio loaded');
    await expect(page.getByRole('button', { name: 'Import WAV', exact: true })).toBeEnabled();
    await importVoiceFixture(page);
    await expect(page.getByRole('status').filter({ hasText: 'Unsaved edits' })).toBeVisible();

    // Let the real API commit the save, then simulate a lost HTTP acknowledgement.
    let uploads = 0;
    let editWrites = 0;
    page.on('request', (req) => {
      const path = new URL(req.url()).pathname;
      if (req.method() === 'PUT' && path.startsWith(editorPath + '/stages/') && path.endsWith('/content')) uploads++;
      if (req.method() === 'PUT' && path === editorPath + '/edit') editWrites++;
    });
    await page.route('**' + editorPath + '/edit', async (route) => {
      const response = await route.fetch();
      expect(response.ok()).toBe(true);
      await route.abort('connectionreset');
    }, { times: 1 });
    await page.getByRole('button', { name: 'Save edits', exact: true }).click();
    await expect(page.getByText('Edits saved', { exact: true })).toBeVisible();
    expect(uploads).toBe(1);
    expect(editWrites).toBe(1);

    const readHead = () => request.get(apiOrigin + editorPath, { headers }).then(json<{
      edit_id: string;
      manifest: { master_gain: number; clips: { source_out_frame: number; source: { artifact_id: string } }[] };
    }>);
    const saved = await readHead();
    const clip = saved.manifest.clips[0];
    expect(clip.source_out_frame).toBe(frameCount);

    await page.getByRole('button', { name: 'Close editor', exact: true }).click();
    await expect(edit).toBeFocused();
    await page.reload();
    await edit.click();
    await expect(page.getByText('Saved arrangement loaded')).toBeVisible();
    await expect(frame.getByRole('button', { name: 'Audio clip on Track 1' })).toBeVisible();
    expect(await readHead()).toEqual(saved);
    await page.screenshot({ path: info.outputPath('section-editor.png') });

    await page.getByRole('button', { name: 'Render mix', exact: true }).click();
    await expect(page.getByText('Mix rendered', { exact: true })).toBeVisible();
    const { artifacts } = await json<{ artifacts: {
      artifact_id: string; artifact_type: string; source_revision_id: string; metadata: { wav_info: { frames: number } };
    }[] }>(await request.get(apiOrigin + projectPath + '/artifacts', { headers }));
    const mix = artifacts.find((item) => item.artifact_type === 'section_audio_mix');
    expect(mix?.source_revision_id).toBe(saved.edit_id);
    expect(mix?.metadata.wav_info.frames).toBe(frameCount);

    await page.getByRole('button', { name: 'Close editor', exact: true }).click();
    await page.getByRole('button', { name: 'Archive project', exact: true }).click();
    const dialog = page.getByRole('dialog', { name: `Archive ${title}?` });
    await expect(dialog.getByText(/count toward your storage quota/)).toBeVisible();
    await dialog.getByRole('button', { name: 'Archive project', exact: true }).click();
    await expect(page.getByRole('heading', { name: 'Archived projects' })).toBeVisible();
    const download = page.waitForEvent('download');
    await page.getByRole('button', { name: 'Download section mix', exact: true }).click();
    const file = await (await download).path();
    const wav = await readFile(file);
    expect(wav.subarray(0, 4).toString()).toBe('RIFF');
    expect(wav.readUInt16LE(22)).toBe(2);
    expect(wav.readUInt32LE(40) / 4).toBe(frameCount);
    expect(wav.readInt16LE(wav.length - 2)).toBeGreaterThan(10_000);
  } finally {
    await cleanup();
  }
});

test('saves a recorded take and reopens its server audio', async ({ request, baseURL, browserName }) => {
  test.skip(!rawApiOrigin || browserName !== 'chromium', 'Requires the section API and Chromium’s fake microphone.');
  const apiOrigin = new URL(rawApiOrigin!).origin;
  const webOrigin = baseURL ?? apiOrigin;
  const browser = await chromium.launch({
    args: ['--use-fake-device-for-media-stream', '--use-fake-ui-for-media-stream'],
  });
  const { editorPath, url, cleanup } = await createSection(request, apiOrigin).catch(async (error) => {
    await browser.close();
    throw error;
  });
  try {
    const page = await browser.newPage();
    await openStudio(page, url, webOrigin);
    const edit = page.getByRole('button', { name: 'Edit audio', exact: true });
    await edit.click();
    const frame = page.frameLocator('iframe[title="AudioMass section editor"]');
    await expect(frame.getByRole('status')).toHaveText('No audio loaded');
    await page.getByRole('button', { name: 'Record take', exact: true }).click();
    const stop = page.getByRole('button', { name: 'Stop recording', exact: true });
    await expect(stop).toBeVisible();
    await expect(page.locator('output[aria-label="Recording duration"]')).toHaveText(/[1-9]\d* s/);
    await stop.click();
    await expect(frame.getByRole('button', { name: 'Audio clip on Track 1' })).toBeVisible();
    await page.getByRole('button', { name: 'Save edits', exact: true }).click();
    await expect(page.getByText('Edits saved', { exact: true })).toBeVisible();
    const saved = await json<{ sources: Record<string, { frames: number; sample_rate_hz: number }> }>(
      await request.get(apiOrigin + editorPath, { headers }),
    );
    expect(Object.values(saved.sources)).toHaveLength(1);
    expect(Object.values(saved.sources)[0].sample_rate_hz).toBe(48_000);
    expect(Object.values(saved.sources)[0].frames).toBeGreaterThan(0);
    await page.getByRole('button', { name: 'Close editor', exact: true }).click();
    await edit.click();
    await expect(frame.getByRole('button', { name: 'Audio clip on Track 1' })).toBeVisible();
    await page.getByRole('button', { name: 'Close editor', exact: true }).click();
  } finally {
    await browser.close();
    await cleanup();
  }
});

test('exports only the reviewed Ready choices in saved section order', async ({
  page, browser, request, baseURL,
}) => {
  test.skip(!rawApiOrigin || process.env.TLDW_AUDIOMASS_E2E_READY !== '1',
    'Set TLDW_AUDIOMASS_E2E_READY=1 for a real section API with speech and Ready Jobs workers.');
  const apiOrigin = new URL(rawApiOrigin!).origin;
  const webOrigin = baseURL ?? apiOrigin;
  const { title, projectPath, editorPath, currentRevisionId, url, cleanup } = await createSection(request, apiOrigin);
  const projectApi = apiOrigin + projectPath;
  const readyExportPath = projectPath + '/ready-export';
  const readReady = (path: string) => request.get(apiOrigin + path, { headers })
    .then(json<{ ready_artifact_id: string | null; audio_state_version: number; edit_id: string | null }>);
  const completedArtifact = async (jobUrl: string) => {
    const readJob = () => request.get(jobUrl, { headers })
      .then(json<{ status: string; result?: { artifact_id?: string } }>);
    await expect.poll(readJob).toMatchObject({ status: 'completed', result: { artifact_id: expect.any(String) } });
    return (await readJob()).result!.artifact_id!;
  };
  const queueExport = async (studio: Page, jobApiOrigin = apiOrigin) => {
    const admission = studio.waitForResponse((response) =>
      new URL(response.url()).pathname === readyExportPath && response.request().method() === 'POST',
    );
    await studio.getByRole('button', { name: 'Queue export', exact: true }).click();
    const response = await admission;
    expect(response.status()).toBe(202);
    const { job_id } = await response.json();
    return completedArtifact(`${jobApiOrigin}${readyExportPath}/jobs/${job_id}`);
  };
  const downloadExport = async (studio: Page) => {
    const download = studio.waitForEvent('download');
    await studio.getByRole('button', { name: 'Download Ready export', exact: true }).first().click();
    return readFile(await (await download).path());
  };

  try {
    let revisionId = currentRevisionId;
    for (const section of [
      { id: 'closing', title: 'Closing', order: 2 },
      { id: 'scratch', title: 'Scratch', order: 1 },
    ]) {
      const saved = await json<{ current_revision_id: string }>(
        await request.put(`${projectApi}/sections/${section.id}`, {
          headers,
          data: {
            title: section.title, body_text: `${section.title} narration.`,
            order_index: section.order, base_revision_id: revisionId,
          },
        }),
      );
      revisionId = saved.current_revision_id;
    }
    const generation = await json<{ job_id: string }>(await request.post(projectApi + '/generations', {
      headers,
      data: {
        kind: 'speech', provider: 'tts', target_resource_kind: 'section',
        target_resource_id: 'closing', target_revision_id: revisionId,
        idempotency_key: randomUUID(), options: { format: 'wav' },
      },
    }));
    const generatedId = await completedArtifact(`${projectApi}/generations/${generation.job_id}`);

    await openStudio(page, url, webOrigin);
    const closingEditor = projectPath + '/sections/closing/editor';
    const closing = page.getByRole('region', { name: 'Closing', exact: true });
    const readyDetails = closing.getByText('Ready audio', { exact: true });
    await expect(readyDetails).toBeVisible();
    await readyDetails.click();
    const take = closing.getByRole('region', { name: 'Generated take for Ready' });
    await take.getByRole('button', { name: 'Load audio preview', exact: true }).click();
    expect((await readReady(closingEditor)).ready_artifact_id).toBeNull();
    await closing.getByRole('button', { name: 'Use generated take', exact: true }).click();
    await expect.poll(() => readReady(closingEditor)).toMatchObject({ ready_artifact_id: generatedId });
    const generatedReady = await readReady(closingEditor);
    await expect(page.locator('iframe[title="AudioMass section editor"]')).toHaveCount(0);

    const opening = page.getByRole('region', { name: 'Opening', exact: true });
    await opening.getByRole('button', { name: 'Edit audio', exact: true }).click();
    const frame = page.frameLocator('iframe[title="AudioMass section editor"]');
    await expect(frame.getByRole('status')).toHaveText('No audio loaded');
    await expect(page.getByRole('button', { name: 'Import WAV', exact: true })).toBeEnabled();
    await importVoiceFixture(page);
    await expect(frame.getByRole('button', { name: 'Audio clip on Track 1' })).toBeVisible();
    await page.getByRole('button', { name: 'Save edits', exact: true }).click();
    await expect(page.getByText('Edits saved', { exact: true })).toBeVisible();
    await page.getByRole('button', { name: 'Render mix', exact: true }).click();
    await expect(page.getByText('Mix rendered', { exact: true })).toBeVisible();
    const latest = page.getByRole('region', { name: 'Latest render', exact: true });
    await latest.getByRole('button', { name: 'Load audio preview', exact: true }).click();
    expect((await readReady(editorPath)).ready_artifact_id).toBeNull();
    await latest.getByRole('button', { name: 'Mark Ready', exact: true }).click();
    await expect.poll(() => readReady(editorPath)).toMatchObject({
      ready_artifact_id: expect.any(String), edit_id: expect.any(String),
    });
    const mixReady = await readReady(editorPath);
    const mixId = mixReady.ready_artifact_id!;
    await page.getByRole('button', { name: 'Close editor', exact: true }).click();

    await page.getByRole('button', { name: 'Export Ready audio', exact: true }).click();
    const sections = page.getByRole('checkbox', { name: /^Include / });
    await expect(sections).toHaveCount(3);
    for (const [index, title] of ['Opening', 'Scratch', 'Closing'].entries()) {
      await expect(sections.nth(index)).toHaveAccessibleName(`Include ${title}`);
      await expect(sections.nth(index)).toBeChecked();
    }
    await expect(page.getByRole('button', { name: 'Queue export', exact: true })).toBeDisabled();
    await page.getByRole('checkbox', { name: 'Include Scratch', exact: true }).uncheck();
    const exportId = await queueExport(page);

    const { artifacts } = await json<{ artifacts: {
      artifact_id: string; artifact_type: string; metadata: unknown;
    }[] }>(
      await request.get(projectApi + '/artifacts', { headers }),
    );
    expect(artifacts.find(({ artifact_id }) => artifact_id === exportId)).toMatchObject({
      artifact_type: 'ready_export_wav',
      metadata: {
        sections: [
          {
            section_id: 'opening', artifact_id: mixId, audio_state_version: mixReady.audio_state_version,
            edit_id: mixReady.edit_id, provenance: 'current_mix',
          },
          {
            section_id: 'closing', artifact_id: generatedId, audio_state_version: generatedReady.audio_state_version,
            edit_id: null, provenance: 'unverified_take',
          },
        ],
      },
    });
    const wav = await downloadExport(page);
    const mix = await request.get(`${projectApi}/artifacts/${mixId}/media`, { headers });
    expect(mix.ok()).toBe(true);
    expect(wav.subarray(0, 4).toString()).toBe('RIFF');
    expect(wav.readUInt16LE(22)).toBe(2);
    expect(wav.readUInt32LE(24)).toBe(48_000);
    expect(wav.readUInt32LE(40)).toBeGreaterThan(frameCount * 4);
    expect(wav.subarray(44, 44 + frameCount * 4).equals((await mix.body()).subarray(44))).toBe(true);

    await page.reload();
    await expect(page.getByRole('button', { name: 'Download Ready export', exact: true })).toBeVisible();
    await page.getByRole('button', { name: 'Export Ready audio', exact: true }).click();
    await expect(page.getByRole('checkbox', { name: 'Include Scratch', exact: true })).toBeChecked();
    await test.step('reopens Ready audio after disabling editing', async (step) => {
      if (!disabledApiOrigin)
        return step.skip(true, 'Set TLDW_AUDIOMASS_E2E_DISABLED_API_URL to a shared-state API with editing disabled.');
      const restored = await browser.newPage();
      try {
        const disabledOrigin = new URL(disabledApiOrigin).origin;
        await openStudio(restored, url, webOrigin, disabledOrigin);
        const savedMix = restored.getByRole('region', { name: 'Opening', exact: true });
        await savedMix.getByText('Ready audio', { exact: true }).click();
        await expect(restored.getByRole('button', { name: 'Edit audio', exact: true })).toHaveCount(0);
        expect((await downloadExport(restored)).equals(wav)).toBe(true);

        const clear = savedMix.getByRole('button', { name: 'Clear Ready', exact: true });
        await clear.click();
        const retainedMix = savedMix.getByRole('region', { name: 'Latest render', exact: true });
        const mark = retainedMix.getByRole('button', { name: 'Mark Ready', exact: true });
        await expect(mark).toBeVisible();
        await retainedMix.getByRole('button', { name: 'Load audio preview', exact: true }).click();
        await mark.click();
        await expect(clear).toBeVisible();
        await restored.getByRole('button', { name: 'Export Ready audio', exact: true }).click();
        const scratch = restored.getByRole('checkbox', { name: 'Include Scratch', exact: true });
        await expect(scratch).toBeChecked();
        await scratch.uncheck();
        expect(await queueExport(restored, disabledOrigin)).not.toBe(exportId);
      } finally {
        await restored.close();
      }
    });
    await page.getByRole('button', { name: 'Archive project', exact: true }).click();
    const archive = page.getByRole('dialog', { name: `Archive ${title}?` });
    await archive.getByRole('button', { name: 'Archive project', exact: true }).click();
    await expect(page.getByRole('heading', { name: 'Archived projects' })).toBeVisible();
    expect((await downloadExport(page)).equals(wav)).toBe(true);
  } finally {
    await cleanup();
  }
});
