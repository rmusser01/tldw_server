import { createHash } from 'node:crypto';
import { copyFile, mkdir, readFile, realpath, rm, stat, writeFile } from 'node:fs/promises';
import { basename, isAbsolute, join, relative, sep } from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const defaultAppRoot = () => fileURLToPath(new URL('../', import.meta.url));

export async function readAudioMassRuntime(appRoot = defaultAppRoot()) {
  const root = await realpath(join(appRoot, 'vendor', 'audiomass'));
  const { scripts, styles, notices } = JSON.parse(await readFile(join(root, 'runtime-assets.json'), 'utf8'));
  if (!Array.isArray(scripts) || !scripts.length || !Array.isArray(styles) ||
    !styles.length || !Array.isArray(notices) || !notices.length ||
    notices.some((name) => typeof name !== 'string' || name !== basename(name))) {
    throw new Error('Invalid AudioMass runtime asset list');
  }
  const assets = ['index.html', ...scripts, ...styles, ...notices];
  if (new Set(assets).size !== assets.length) throw new Error('Duplicate AudioMass runtime asset');

  const files = new Map(await Promise.all(assets.map(async (asset) => {
    if (typeof asset !== 'string' || !asset.split('/').every(
      (part) => /^[A-Za-z0-9_-][A-Za-z0-9_.-]*$/.test(part),
    )) {
      throw new Error(`Invalid AudioMass asset path: ${asset}`);
    }
    const source = await realpath(join(root, asset));
    const pathFromRoot = relative(root, source);
    if (isAbsolute(pathFromRoot) || pathFromRoot === '..' ||
      pathFromRoot.startsWith(`..${sep}`) || !(await stat(source)).isFile()) {
      throw new Error(`Invalid AudioMass asset path: ${asset}`);
    }
    return [asset, source];
  })));

  const readText = async (name) => (await readFile(files.get(name), 'utf8')).replace(/\r\n?/g, '\n');
  const [template, js, css] = await Promise.all([
    readText('index.html'), Promise.all(scripts.map(readText)), Promise.all(styles.map(readText)),
  ]);
  const scriptText = '\n' + js.join('\n;\n') + '\n';
  const styleText = '\n' + css.join('\n') + '\n';
  if (/<\/script|<!--|\0/i.test(scriptText) || /<\/style|\0/i.test(styleText)) {
    throw new Error('Cannot embed AudioMass runtime in HTML');
  }
  const scriptMarker = '<!-- AudioMass scripts -->';
  const styleMarker = '<!-- AudioMass styles -->';
  if (template.split(scriptMarker).length !== 2 || template.split(styleMarker).length !== 2) {
    throw new Error('Invalid AudioMass frame template');
  }
  const html = template
    .replace(styleMarker, () => '<style>' + styleText + '</style>')
    .replace(scriptMarker, () => '<script>' + scriptText + '</script>');
  const scriptHash = createHash('sha256').update(scriptText).digest('base64');
  return { html, scriptHash, noticeFiles: notices.map((name) => ({ name, source: files.get(name) })) };
}

export async function prepareAudioMass(appRoot = defaultAppRoot()) {
  const { html, noticeFiles } = await readAudioMassRuntime(appRoot);
  const output = join(appRoot, 'public', 'audiomass', 'v1');
  await rm(output, { recursive: true, force: true });
  await mkdir(output, { recursive: true });
  await Promise.all([
    writeFile(join(output, 'index.html'), html),
    ...noticeFiles.map(({ name, source }) => copyFile(source, join(output, name))),
  ]);
}

if (process.argv[1] && pathToFileURL(process.argv[1]).href === import.meta.url) {
  await prepareAudioMass();
}
