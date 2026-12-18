import { execFileSync } from 'node:child_process';
import { randomUUID } from 'node:crypto';
import { readFile, truncate, writeFile } from 'node:fs/promises';
import { chromium, expect, test, type APIRequestContext, type APIResponse, type Page } from '@playwright/test';
import { seedAuth, TEST_CONFIG } from '../utils/helpers';

const rawApiOrigin = process.env.TLDW_AUDIOMASS_E2E_API_URL;
const disabledApiOrigin = process.env.TLDW_AUDIOMASS_E2E_DISABLED_API_URL;
const disabledWebOrigin = process.env.TLDW_AUDIOMASS_E2E_DISABLED_WEB_URL;
const projectRoot = '/api/v1/audio-studio/projects';
const sectionId = 'opening';
const frameCount = 48_000;
const headers = { 'X-API-KEY': TEST_CONFIG.apiKey };
const spokenWorkflows = ['narration', 'podcast', 'briefing'] as const;

async function json<T>(response: APIResponse): Promise<T> {
  expect(response.ok(), `${response.status()} ${new URL(response.url()).pathname}`).toBe(true);
  return response.json();
}

async function completedArtifact(request: APIRequestContext, jobUrl: string, resultField = 'artifact_id') {
  const readJob = () => request.get(jobUrl, { headers })
    .then(json<{ status: string; result?: Record<string, string> }>);
  await expect.poll(readJob, { timeout: 45_000 })
    .toMatchObject({ status: 'completed', result: { [resultField]: expect.any(String) } });
  return (await readJob()).result![resultField];
}

function voiceFixture(frames = frameCount, channels = 1) {
  const frameSize = channels * 2;
  const wav = Buffer.alloc(44 + frames * frameSize);
  wav.write('RIFF', 0);
  wav.writeUInt32LE(wav.length - 8, 4);
  wav.write('WAVEfmt ', 8);
  wav.writeUInt32LE(16, 16);
  wav.writeUInt16LE(1, 20);
  wav.writeUInt16LE(channels, 22);
  wav.writeUInt32LE(48_000, 24);
  wav.writeUInt32LE(48_000 * frameSize, 28);
  wav.writeUInt16LE(frameSize, 32);
  wav.writeUInt16LE(16, 34);
  wav.write('data', 36);
  wav.writeUInt32LE(frames * frameSize, 40);
  for (let index = 0; index < Math.min(frames - 1, frameCount); index++) {
    const sample = Math.round(4000 * Math.sin(index * 2 * Math.PI * 440 / 48_000));
    wav.writeInt16LE(sample, 44 + index * frameSize);
    if (channels === 2) wav.writeInt16LE(-sample, 46 + index * frameSize);
  }
  if (channels === 2) wav.writeInt16LE(-8_192, wav.length - 4);
  wav.writeInt16LE(16_384, wav.length - 2);
  return wav;
}

async function importVoiceFixture(page: Page) {
  await expect(page.getByRole('button', { name: 'Import WAV', exact: true })).toBeEnabled();
  return page.locator('input[type=file][aria-label="Import WAV file"]').setInputFiles({
    name: 'opening.wav', mimeType: 'audio/wav', buffer: voiceFixture(),
  });
}

async function createSection(
  request: APIRequestContext, apiOrigin: string, workflow: typeof spokenWorkflows[number] = 'narration',
) {
  const title = `Section audio ${randomUUID()}`;
  const created = await json<{ project_id: string; current_revision_id: string }>(
    await request.post(apiOrigin + projectRoot, { headers, data: { workflow, title } }),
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
    const url = `/audio-studio?workflow=${workflow}&project=${encodeURIComponent(created.project_id)}`;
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

async function changeCredential(page: Page) {
  await page.evaluate(() => {
    const key = 'tldwConfig';
    const oldValue = localStorage.getItem(key);
    const newValue = JSON.stringify({ ...JSON.parse(oldValue ?? '{}'), apiKey: 'other-pilot-session' });
    localStorage.setItem(key, newValue);
    // The cookie-backed WebUI signals credential changes independently of manual key storage.
    window.dispatchEvent(new Event('tldw:auth-credentials-changed'));
  });
  await expect(page.locator('iframe[title="AudioMass section editor"]')).toHaveCount(0);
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

    // Commit both HTTP writes on the API and drop their acknowledgements.
    let uploads = 0;
    let editWrites = 0;
    page.on('request', (req) => {
      const path = new URL(req.url()).pathname;
      if (req.method() === 'PUT' && path.startsWith(editorPath + '/stages/') && path.endsWith('/content')) uploads++;
      if (req.method() === 'PUT' && path === editorPath + '/edit') editWrites++;
    });
    await page.route('**' + editorPath + '/stages/*/content', async (route) => {
      const response = await route.fetch();
      expect(response.ok()).toBe(true);
      await route.abort('connectionreset');
    }, { times: 1 });
    await page.route('**' + editorPath + '/edit', async (route) => {
      const response = await route.fetch();
      expect(response.ok()).toBe(true);
      await route.abort('connectionreset');
    }, { times: 1 });
    await page.getByRole('button', { name: 'Save edits', exact: true }).click();
    await expect(page.getByText(/Unsaved edits/, { exact: true })).toBeVisible();
    await expect(page.getByRole('button', { name: 'Save edits', exact: true })).toBeEnabled();
    expect(uploads).toBe(1);
    expect(editWrites).toBe(0);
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
    const download = page.waitForEvent('download', { timeout: 30_000 });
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
    await page.getByRole('button', { name: 'Record take', exact: true }).click();
    await expect(stop).toBeVisible();
    await changeCredential(page);
    await page.reload(); // The init script restores the original fixture credential.
    await edit.click();
    await expect(frame.getByRole('button', { name: 'Audio clip on Track 1' })).toHaveCount(1);
    expect(await request.get(apiOrigin + editorPath, { headers }).then(json)).toEqual(saved);
    await page.getByRole('button', { name: 'Close editor', exact: true }).click();
  } finally {
    await browser.close();
    await cleanup();
  }
});

test('revokes the editor when credentials change during a staged upload', async ({ page, request, baseURL }) => {
  test.skip(!rawApiOrigin, 'Set TLDW_AUDIOMASS_E2E_API_URL to a real API with section editing enabled.');
  const apiOrigin = new URL(rawApiOrigin!).origin;
  const { editorPath, url, cleanup } = await createSection(request, apiOrigin);
  try {
    await openStudio(page, url, baseURL ?? apiOrigin);
    const edit = page.getByRole('button', { name: 'Edit audio', exact: true });
    await edit.click();
    const frame = page.frameLocator('iframe[title="AudioMass section editor"]');
    await expect(frame.getByRole('status')).toHaveText('No audio loaded');
    await importVoiceFixture(page);
    await expect(frame.getByRole('button', { name: 'Audio clip on Track 1' })).toBeVisible();
    const readHead = () => request.get(apiOrigin + editorPath, { headers }).then(json<{ edit_id: string | null }>);
    expect((await readHead()).edit_id).toBeNull();
    await page.route('**' + editorPath + '/stages/*/content', async (route) => {
      expect((await route.fetch()).ok()).toBe(true);
      await changeCredential(page);
      await route.abort().catch(() => {}); // Revocation can already have cancelled this request.
    }, { times: 1 });
    await page.getByRole('button', { name: 'Save edits', exact: true }).click();
    await expect(page.locator('iframe[title="AudioMass section editor"]')).toHaveCount(0);
    expect((await readHead()).edit_id).toBeNull();
    await page.reload();
    await edit.click();
    await expect(frame.getByRole('status')).toHaveText('No audio loaded');
  } finally {
    await cleanup();
  }
});

test('transfers the five-minute stereo limit twice at 10 Mbps and reopens it twice', async ({
  page, browser, browserName, request, baseURL,
}, info) => {
  test.skip(!rawApiOrigin || process.env.TLDW_AUDIOMASS_E2E_LIMITS !== '1' || browserName !== 'chromium',
    'Set TLDW_AUDIOMASS_E2E_LIMITS=1 with a real section API and Chromium for network and RSS measurements.');
  test.setTimeout(9 * 60_000);
  const apiOrigin = new URL(rawApiOrigin!).origin;
  const { projectPath, editorPath, url, cleanup } = await createSection(request, apiOrigin);
  const audioFrames = frameCount * 300;
  const wav = voiceFixture(audioFrames, 2);
  const wavPath = info.outputPath('five-minute-stereo.wav');
  const oversized = info.outputPath('too-large.wav');
  const bytesPerSecond = 10_000_000 / 8;
  const transferBudgetMs = 120_000;
  const transferMinimumMs = wav.length / bytesPerSecond * 1_000 * 0.9;
  const cdp = await page.context().newCDPSession(page);
  const browserCdp = await browser.newBrowserCDPSession();
  const measurements: { operation: string; estimatedAudioBytes: number; peakRssKiB: number; milliseconds: number }[] = [];

  const measure = async (operation: string, estimatedAudioBytes: number, run: () => Promise<void>) => {
    const started = performance.now();
    let peakRssKiB = 0;
    const recordRss = async () => {
      const { processInfo } = await browserCdp.send('SystemInfo.getProcessInfo');
      const processIds = processInfo.map(({ id }) => id).join(',');
      const rssKiB = execFileSync('ps', ['-o', 'rss=', '-p', processIds], { encoding: 'utf8' })
        .trim().split(/\s+/).reduce((total, value) => total + Number(value), 0);
      peakRssKiB = Math.max(peakRssKiB, rssKiB);
    };
    await recordRss();
    const timer = setInterval(() => { void recordRss().catch(() => {}); }, 1_000);
    try {
      await run();
      await recordRss();
    } finally {
      clearInterval(timer);
      measurements.push({ operation, estimatedAudioBytes, peakRssKiB, milliseconds: Math.round(performance.now() - started) });
    }
  };

  try {
    await writeFile(wavPath, wav);
    await writeFile(oversized, '');
    await truncate(oversized, 64 * 1024 * 1024 + 1);
    await openStudio(page, url, baseURL ?? apiOrigin);
    const edit = page.getByRole('button', { name: 'Edit audio', exact: true });
    await edit.click();
    const frame = page.frameLocator('iframe[title="AudioMass section editor"]');
    await expect(frame.getByRole('status')).toHaveText('No audio loaded');
    const input = page.getByLabel('Import WAV file', { exact: true });
    await expect(page.getByRole('button', { name: 'Import WAV', exact: true })).toBeEnabled();
    const clip = frame.getByRole('button', { name: 'Audio clip on Track 1' });
    const floatBytes = audioFrames * 2 * Float32Array.BYTES_PER_ELEMENT;
    await measure('import and decode', floatBytes + wav.length, async () => {
      await input.setInputFiles(wavPath);
      await expect(clip).toBeVisible();
    });
    await input.setInputFiles(oversized);
    await expect(page.getByRole('alert').filter({ hasText: '64 MiB or smaller' })).toBeVisible();
    await expect(clip).toHaveCount(1);
    await clip.click();
    const position = frame.getByRole('spinbutton', { name: 'Position (s)' });
    await position.fill('1');
    await frame.getByRole('button', { name: 'Apply clip settings' }).click();
    await expect(frame.getByRole('status')).toContainText(/five-minute|section limit/);
    await cdp.send('Network.emulateNetworkConditions', {
      offline: false, latency: 0, downloadThroughput: bytesPerSecond, uploadThroughput: bytesPerSecond,
    });
    const upload = async (name: string, completed: string) => {
      const staged = page.waitForResponse((response) =>
        response.request().method() === 'PUT' &&
        new URL(response.url()).pathname.startsWith(editorPath + '/stages/') &&
        new URL(response.url()).pathname.endsWith('/content'),
      { timeout: transferBudgetMs });
      const started = performance.now();
      await page.getByRole('button', { name, exact: true }).click();
      const response = await staged;
      expect(response.ok(), `WAV upload HTTP ${response.status()}`).toBe(true);
      expect(performance.now() - started).toBeGreaterThanOrEqual(transferMinimumMs);
      await expect(page.getByText(completed, { exact: true })).toBeVisible({ timeout: transferBudgetMs });
    };
    await measure('save and upload source', floatBytes + wav.length, () => upload('Save edits', 'Edits saved'));
    await measure('render and upload mix', floatBytes * 3 + wav.length, () => upload('Render mix', 'Mix rendered'));

    const readSaved = () => request.get(apiOrigin + editorPath, { headers }).then(json<{
      edit_id: string; manifest: { clips: { start_frame: number; source_out_frame: number }[] };
    }>);
    const saved = await readSaved();
    expect(saved.manifest.clips).toMatchObject([{ start_frame: 0, source_out_frame: audioFrames }]);
    const close = page.getByRole('button', { name: 'Close editor', exact: true });
    for (let cycle = 1; cycle <= 2; cycle++) {
      await measure(`close ${cycle}`, 0, async () => {
        await close.click();
        await expect(page.locator('iframe[title="AudioMass section editor"]')).toHaveCount(0);
      });
      await measure(`reopen and download source ${cycle}`, floatBytes + wav.length, async () => {
        const started = performance.now();
        await edit.click();
        await expect(page.getByText('Saved arrangement loaded')).toBeVisible({ timeout: transferBudgetMs });
        expect(performance.now() - started).toBeGreaterThanOrEqual(transferMinimumMs);
        await expect(clip).toHaveCount(1);
      });
    }
    await close.click();
    expect(await readSaved()).toEqual(saved);

    const { artifacts } = await json<{ artifacts: { artifact_id: string; artifact_type: string }[] }>(
      await request.get(apiOrigin + projectPath + '/artifacts', { headers }),
    );
    const mix = artifacts.find(({ artifact_type }) => artifact_type === 'section_audio_mix');
    expect(mix).toBeDefined();
    const mixed = await request.get(`${apiOrigin}${projectPath}/artifacts/${mix!.artifact_id}/media`, {
      headers: { ...headers, Range: `bytes=${wav.length - 4}-` },
    });
    expect(mixed.status()).toBe(206);
    expect(await mixed.body()).toEqual(wav.subarray(-4));
  } finally {
    console.log('AudioMass 10 Mbps pilot (Chromium %s): %j', browser.version(), measurements);
    await info.attach('transfer-and-memory', {
      body: JSON.stringify(measurements, null, 2), contentType: 'application/json',
    });
    await browserCdp.detach();
    await cdp.detach();
    await cleanup();
  }
});

spokenWorkflows.forEach((workflow) => test(`exports generated ${workflow} audio and an edited mix in saved order`, async ({
  page, browser, request, baseURL,
}) => {
  test.skip(!rawApiOrigin || process.env.TLDW_AUDIOMASS_E2E_READY !== '1',
    'Set TLDW_AUDIOMASS_E2E_READY=1 for a real section API with speech and Ready Jobs workers.');
  test.slow();
  const apiOrigin = new URL(rawApiOrigin!).origin;
  const webOrigin = baseURL ?? apiOrigin;
  const { title, projectPath, editorPath, currentRevisionId, url, cleanup } = await createSection(request, apiOrigin, workflow);
  const projectApi = apiOrigin + projectPath;
  const readyExportPath = projectPath + '/ready-export';
  const generateClosing = async (revision: string) => {
    const { job_id } = await json<{ job_id: string }>(await request.post(projectApi + '/generations', {
      headers,
      data: {
        kind: 'speech', provider: 'tts', target_resource_kind: 'section',
        target_resource_id: 'closing', target_revision_id: revision,
        idempotency_key: randomUUID(), options: { format: 'wav' },
      },
    }));
    return completedArtifact(request, `${projectApi}/generations/${job_id}`);
  };
  const readReady = (path: string) => request.get(apiOrigin + path, { headers })
    .then(json<{ ready_artifact_id: string | null; audio_state_version: number; edit_id: string | null }>);
  const queueExport = async (studio: Page, jobApiOrigin = apiOrigin) => {
    const admission = studio.waitForResponse((response) =>
      new URL(response.url()).pathname === readyExportPath && response.request().method() === 'POST',
    );
    await studio.getByRole('button', { name: 'Queue export', exact: true }).click();
    const response = await admission;
    expect(response.status()).toBe(202);
    const { job_id } = await response.json();
    return {
      body: response.request().postDataJSON(),
      jobId: job_id,
      artifactId: await completedArtifact(request, `${jobApiOrigin}${readyExportPath}/jobs/${job_id}`),
    };
  };
  const downloadExport = async (studio: Page) => {
    const download = studio.waitForEvent('download', { timeout: 30_000 });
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
    const generatedId = await generateClosing(revisionId);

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
    const queued = await queueExport(page);
    const exportId = queued.artifactId;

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
    const mixWav = await mix.body();
    expect(wav.subarray(0, 4).toString()).toBe('RIFF');
    expect(wav.readUInt16LE(22)).toBe(2);
    expect(wav.readUInt32LE(24)).toBe(48_000);
    expect(wav.readUInt32LE(40)).toBeGreaterThan(frameCount * 4);
    expect(wav.subarray(44, 44 + frameCount * 4).equals(mixWav.subarray(44))).toBe(true);

    await page.reload();
    await expect(page.getByRole('button', { name: 'Download Ready export', exact: true })).toBeVisible();
    await page.getByRole('button', { name: 'Export Ready audio', exact: true }).click();
    await expect(page.getByRole('checkbox', { name: 'Include Scratch', exact: true })).toBeChecked();
    if (workflow === 'narration') {
      await page.route('**/audiomass/v1/index.html*', (route) => route.abort());
      await opening.getByRole('button', { name: 'Edit audio', exact: true }).click();
      await expect(page.getByRole('button', { name: 'Reload editor', exact: true })).toBeVisible();
      const savedMix = page.getByRole('region', { name: 'Latest render', exact: true });
      await savedMix.getByRole('button', { name: 'Load audio preview', exact: true }).click();
      await page.getByRole('button', { name: 'Close editor', exact: true }).click();
      expect((await downloadExport(page)).equals(wav)).toBe(true);
    }
    await test.step('reopens Ready audio after disabling editing', async (step) => {
      if (!disabledApiOrigin)
        return step.skip(true, 'Set TLDW_AUDIOMASS_E2E_DISABLED_API_URL to a shared-state API with editing disabled.');
      const restored = await browser.newPage();
      try {
        const disabledOrigin = new URL(disabledApiOrigin).origin;
        const disabledWeb = disabledWebOrigin ? new URL(disabledWebOrigin).origin : webOrigin;
        await openStudio(restored, url, disabledWeb, disabledWebOrigin ? disabledWeb : disabledOrigin);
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
        expect((await queueExport(restored, disabledOrigin)).artifactId).not.toBe(exportId);
      } finally {
        await restored.close();
      }
    });

    const currentProject = await json<{ current_revision_id: string }>(await request.get(projectApi, { headers }));
    const reorderedProject = await json<{ current_revision_id: string }>(await request.put(`${projectApi}/sections/opening`, {
      headers, data: {
        title: 'Opening', body_text: 'An opening voiceover.', order_index: 3,
        base_revision_id: currentProject.current_revision_id,
      },
    }));
    const alternateTake = await generateClosing(reorderedProject.current_revision_id);
    expect(alternateTake).not.toBe(generatedId);
    await page.reload();
    await closing.getByText('Ready audio', { exact: true }).click();
    await closing.getByRole('button', { name: 'Clear Ready', exact: true }).click();
    await expect.poll(() => readReady(closingEditor)).toMatchObject({ ready_artifact_id: null });
    await closing.getByLabel('Take for Ready audio').selectOption(alternateTake);
    await closing.getByRole('region', { name: 'Generated take for Ready' })
      .getByRole('button', { name: 'Load audio preview', exact: true }).click();
    await closing.getByRole('button', { name: 'Use generated take', exact: true }).click();
    await expect.poll(() => readReady(closingEditor)).toMatchObject({ ready_artifact_id: alternateTake });
    expect((await readReady(closingEditor)).audio_state_version).toBeGreaterThan(generatedReady.audio_state_version);
    await page.getByRole('button', { name: 'Export Ready audio', exact: true }).click();
    await expect(page.getByRole('checkbox', { name: /^Include / }).nth(2)).toHaveAccessibleName('Include Opening');
    await page.getByRole('checkbox', { name: 'Include Scratch', exact: true }).uncheck();
    const reordered = await queueExport(page);
    expect(reordered.artifactId).not.toBe(exportId);
    await page.reload();
    const newWav = await downloadExport(page);
    expect(newWav.subarray(-frameCount * 4).equals(mixWav.subarray(44))).toBe(true);
    const replay = await json<{ job_id: string }>(await request.post(apiOrigin + readyExportPath, {
      headers, data: queued.body,
    }));
    expect(replay.job_id).toBe(queued.jobId);
    expect(await completedArtifact(request, `${apiOrigin}${readyExportPath}/jobs/${replay.job_id}`)).toBe(exportId);

    await page.reload();
    await page.getByRole('button', { name: 'Archive project', exact: true }).click();
    const archive = page.getByRole('dialog', { name: `Archive ${title}?` });
    const archiveResponse = page.waitForResponse((response) =>
      response.request().method() === 'DELETE' && new URL(response.url()).pathname === projectPath,
    );
    await archive.getByRole('button', { name: 'Archive project', exact: true }).click();
    const archived = await archiveResponse;
    expect(archived.ok(), await archived.text()).toBe(true);
    await expect(page.getByRole('heading', { name: 'Archived projects' })).toBeVisible();
    expect((await downloadExport(page)).equals(newWav)).toBe(true);
  } finally {
    await cleanup();
  }
}));

test('keeps the legacy timeline, speech export, Music and Audiobook routes usable', async ({
  page, request, baseURL,
}) => {
  test.skip(!rawApiOrigin || process.env.TLDW_AUDIOMASS_E2E_READY !== '1',
    'Set TLDW_AUDIOMASS_E2E_READY=1 for a real section API with Audio Studio Jobs workers.');
  test.slow();
  const apiOrigin = new URL(rawApiOrigin!).origin;
  const webOrigin = baseURL ?? apiOrigin;
  const { projectPath, currentRevisionId, url, cleanup } = await createSection(request, apiOrigin);
  const projectApi = apiOrigin + projectPath;
  const queue = async (path: string, data: Record<string, unknown>, resultField?: string) => {
    const { job_id } = await json<{ job_id: string }>(await request.post(projectApi + path, {
      headers, data: { ...data, idempotency_key: randomUUID() },
    }));
    return completedArtifact(request, `${projectApi}${path}/${job_id}`, resultField);
  };
  try {
    const track = await json<{ current_revision_id: string }>(await request.put(projectApi + '/tracks/speech', {
      headers, data: { base_revision_id: currentRevisionId, name: 'Legacy voice track', kind: 'speech' },
    }));
    const { current_revision_id: revision } = await json<{ current_revision_id: string }>(
      await request.put(projectApi + '/clips/opening', {
        headers, data: {
          base_revision_id: track.current_revision_id, track_id: 'speech', section_id: sectionId,
          clip_type: 'speech', start_ms: 0, duration_ms: 250,
        },
      }),
    );
    const take = await queue('/generations', {
      kind: 'speech', provider: 'tts', target_resource_kind: 'section',
      target_resource_id: sectionId, target_revision_id: revision, options: { format: 'wav' },
    });
    const render = await queue('/renders', {
      render_type: 'preview_mix', target_resource_kind: 'render', target_resource_id: 'legacy-preview',
      target_revision_id: revision,
      options: { output_format: 'wav', artifact_refs: [{ artifact_id: take, source_revision_id: revision }] },
    }, 'mix_artifact_id');
    const exported = await queue('/exports', {
      export_type: 'single_audio', target_resource_kind: 'export', target_resource_id: 'legacy-export',
      source_render_id: 'legacy-preview', target_revision_id: revision,
      options: { artifact_refs: [{ artifact_id: render, source_revision_id: revision }] },
    }, 'package_artifact_id');
    const media = await request.get(`${projectApi}/artifacts/${exported}/media`, { headers });
    expect(media.ok()).toBe(true);
    expect((await media.body()).subarray(0, 4).toString()).toBe('RIFF');

    await openStudio(page, url, webOrigin);
    await page.getByRole('link', { name: 'Open legacy timeline', exact: true }).click();
    await expect(page.getByText('Legacy voice track', { exact: true })).toBeVisible();
    await expect(page.getByText(new RegExp(exported))).toBeVisible();
    await page.getByRole('tab', { name: /^Music/ }).click();
    await expect(page.getByRole('button', { name: 'Generate music', exact: true })).toBeVisible();
    await expect(page.getByRole('button', { name: 'Edit audio', exact: true })).toHaveCount(0);
    await expect(page.getByRole('button', { name: 'Export Ready audio', exact: true })).toHaveCount(0);
    await page.goto(webOrigin + '/audiobook-studio');
    await expect(page).toHaveURL(/\/audio-studio\?workflow=narration/);
  } finally {
    await cleanup();
  }
});
