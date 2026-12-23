import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { mkdir, mkdtemp, readFile, readdir, rm, symlink, writeFile } from 'node:fs/promises';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { test } from 'node:test';

async function fixture(t, scripts = ['dist/editor.js']) {
  const appRoot = await mkdtemp(join(tmpdir(), 'audiomass-package-'));
  t.after(() => rm(appRoot, { recursive: true, force: true }));
  const root = join(appRoot, 'vendor', 'audiomass');
  await mkdir(join(root, 'dist'), { recursive: true });
  await writeFile(join(root, 'runtime-assets.json'), JSON.stringify({
    scripts, styles: ['editor.css'], notices: ['LICENSE', 'THIRD_PARTY_NOTICES.md'],
  }));
  await writeFile(join(root, 'index.html'), '<title>Audio editor</title><!-- AudioMass styles --><!-- AudioMass scripts -->');
  await writeFile(join(root, 'dist', 'editor.js'), 'void 0\r\n');
  await writeFile(join(root, 'editor.css'), 'body { color: #fff; }');
  await writeFile(join(root, 'test.mp3'), 'demo');
  await writeFile(join(root, 'LICENSE'), 'license');
  await writeFile(join(root, 'THIRD_PARTY_NOTICES.md'), 'notices');
  return { appRoot, root, output: join(appRoot, 'public', 'audiomass', 'v1') };
}

test('publishes the reviewed code inside the frame and removes stale assets', async (t) => {
  const { appRoot, output } = await fixture(t);
  await mkdir(output, { recursive: true });
  await writeFile(join(output, 'stale.js'), 'stale');
  const { prepareAudioMass } = await import('../prepare-audiomass.mjs');
  await prepareAudioMass(appRoot);
  assert.deepEqual((await readdir(output)).sort(), ['LICENSE', 'THIRD_PARTY_NOTICES.md', 'index.html']);
  const html = await readFile(join(output, 'index.html'), 'utf8');
  assert.match(html, /<script>\nvoid 0\n\s*<\/script>/);
  assert.match(html, /<style>\nbody \{ color: #fff; \}\n<\/style>/);
  assert.equal(await readFile(join(output, 'LICENSE'), 'utf8'), 'license');
});

test('reports a missing listed asset before replacing the current package', async (t) => {
  const { appRoot, output } = await fixture(t, ['dist/editor.js', 'missing.js']);
  await mkdir(output, { recursive: true });
  await writeFile(join(output, 'index.html'), '<title>Previous package</title>');
  const { prepareAudioMass } = await import('../prepare-audiomass.mjs');
  await assert.rejects(prepareAudioMass(appRoot), /missing\.js/);
  assert.equal(await readFile(join(output, 'index.html'), 'utf8'), '<title>Previous package</title>');
});

test('rejects assets outside the source directory', async (t) => {
  const { appRoot } = await fixture(t, ['../outside.js']);
  const { prepareAudioMass } = await import('../prepare-audiomass.mjs');
  await assert.rejects(prepareAudioMass(appRoot), /invalid AudioMass asset path/i);
});

test('rejects a listed asset symlink that leaves the vendor directory', async (t) => {
  const { appRoot, root } = await fixture(t, ['escape.js']);
  await writeFile(join(appRoot, 'outside.js'), 'outside');
  await symlink(join(appRoot, 'outside.js'), join(root, 'escape.js'));
  const { prepareAudioMass } = await import('../prepare-audiomass.mjs');
  await assert.rejects(prepareAudioMass(appRoot), /invalid AudioMass asset path/i);
});

test('rejects JavaScript that cannot safely be embedded as script text', async (t) => {
  const { appRoot, root } = await fixture(t);
  await writeFile(join(root, 'dist', 'editor.js'), 'void "</script>"');
  const { prepareAudioMass } = await import('../prepare-audiomass.mjs');
  await assert.rejects(prepareAudioMass(appRoot), /cannot embed AudioMass runtime/i);
});

test('gives the editor document its own policy and keeps the application policy', async (t) => {
  const oldMode = process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE;
  const oldApiUrl = process.env.NEXT_PUBLIC_API_URL;
  process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE = 'advanced';
  process.env.NEXT_PUBLIC_API_URL = 'http://127.0.0.1:8000';
  t.after(() => {
    if (oldMode === undefined) delete process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE;
    else process.env.NEXT_PUBLIC_TLDW_DEPLOYMENT_MODE = oldMode;
    if (oldApiUrl === undefined) delete process.env.NEXT_PUBLIC_API_URL;
    else process.env.NEXT_PUBLIC_API_URL = oldApiUrl;
  });
  const { default: config } = await import('../../next.config.mjs');
  const rules = await config.headers();
  const effectiveHeaders = (pathname) => Object.fromEntries(rules
    .filter((rule) => rule.source === '/:path*' || rule.source === pathname)
    .flatMap((rule) => rule.headers.map(({ key, value }) => [key, value])));
  const editor = effectiveHeaders('/audiomass/v1/index.html');
  assert.equal(editor['X-Frame-Options'], 'SAMEORIGIN');
  for (const directive of [
    'sandbox allow-scripts', "frame-ancestors 'self'", "connect-src 'none'",
    "worker-src 'none'", "form-action 'none'", "frame-src 'none'",
  ]) {
    assert.ok(editor['Content-Security-Policy'].split('; ').includes(directive), directive);
  }
  const { readAudioMassRuntime } = await import('../prepare-audiomass.mjs');
  const { html } = await readAudioMassRuntime();
  const script = html.match(/<script>([\s\S]*?)<\/script>/)[1];
  const hash = createHash('sha256').update(script).digest('base64');
  const scriptPolicy = editor['Content-Security-Policy'].split('; ').find((value) => value.startsWith('script-src '));
  assert.equal(scriptPolicy, "script-src 'sha256-" + hash + "'");
  assert.equal(effectiveHeaders('/audio-studio')['X-Frame-Options'], 'DENY');
});
