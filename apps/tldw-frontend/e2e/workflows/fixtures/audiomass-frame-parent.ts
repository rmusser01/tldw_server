import { connectSectionEditor } from '../../../../packages/ui/src/components/Option/AudioStudio/sectionEditorBridge';

const frame = document.createElement('iframe');
frame.title = 'AudioMass section editor';
frame.style.width = '900px';
frame.style.height = '420px';
const controller = new AbortController();
const connection = connectSectionEditor(frame, '/audiomass/v1/index.html', controller.signal);
document.querySelector('#editor')?.append(frame);
const status = document.querySelector('#status')!;
const mixButton = document.querySelector<HTMLButtonElement>('#mix')!;

function fixtureWav(): ArrayBuffer {
  const frames = 48_000;
  const wav = new ArrayBuffer(44 + frames * 2);
  const view = new DataView(wav);
  const writeText = (offset: number, value: string) => {
    for (let i = 0; i < value.length; i++) view.setUint8(offset + i, value.charCodeAt(i));
  };
  writeText(0, 'RIFF');
  view.setUint32(4, wav.byteLength - 8, true);
  writeText(8, 'WAVEfmt ');
  view.setUint32(16, 16, true);
  view.setUint16(20, 1, true);
  view.setUint16(22, 1, true);
  view.setUint32(24, frames, true);
  view.setUint32(28, frames * 2, true);
  view.setUint16(32, 2, true);
  view.setUint16(34, 16, true);
  writeText(36, 'data');
  view.setUint32(40, frames * 2, true);
  for (let frame = 0; frame < 24_000; frame++) {
    view.setInt16(44 + frame * 2, Math.round(6_000 * Math.sin(frame * 2 * Math.PI * 440 / frames)), true);
  }
  view.setInt16(44 + (frames - 1) * 2, 16_384, true);
  return wav;
}

window.addEventListener('pagehide', () => controller.abort(), { once: true });
void connection.then(async (port) => {
  await port.request({ type: 'loadSource', sourceId: 'tone', wav: fixtureWav() });
  await port.request({ type: 'restore', sourceId: 'tone', label: 'Fixture tone' });
  status.textContent = 'Fixture loaded';
  mixButton.disabled = false;
  mixButton.onclick = async () => {
    mixButton.disabled = true;
    try {
      const mix = await port.request({ type: 'mixdown' });
      const [left, right] = mix.channels;
      status.textContent = JSON.stringify({
        frames: mix.frames,
        channels: mix.channels.length,
        tone: left[100] !== 0 && right[100] !== 0,
        gap: left[36_000] === 0 && right[36_000] === 0,
        last: left[mix.frames - 1] > 0.3 && right[mix.frames - 1] > 0.3,
      });
    } catch (error) {
      status.textContent = String(error);
    } finally {
      mixButton.disabled = false;
    }
  };
}).catch((error: unknown) => { status.textContent = String(error); });
