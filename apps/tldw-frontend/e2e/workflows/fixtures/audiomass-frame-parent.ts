import {
  connectSectionEditor,
  type SectionArrangement,
  type SectionEditorPort,
} from '../../../../packages/ui/src/components/Option/AudioStudio/sectionEditorBridge';
import { encodePcm16Wav } from '../../../../packages/ui/src/utils/encode-pcm-wav';

const frame = document.createElement('iframe');
frame.title = 'AudioMass section editor';
frame.style.width = '900px';
frame.style.height = '450px';
const controller = new AbortController();
const connection = connectSectionEditor(frame, '/audiomass/v1/index.html', controller.signal);
document.querySelector('#editor')?.append(frame);
const status = document.querySelector('#status')!;
const mixButton = document.querySelector<HTMLButtonElement>('#mix')!;
const rate = 48_000;
const track = { track_id: 'track', label: 'Fixture tone', gain: 1, pan: 0, muted: false, solo: false };
const clip = { clip_id: 'clip', track_id: 'track', sourceId: 'tone', source_in_frame: 0,
  source_out_frame: rate, start_frame: 0, gain: 1, muted: false, fade_in_frames: 0, fade_out_frames: 0 };

function wav(channels: Float32Array[], sampleRate = rate) {
  return encodePcm16Wav(channels, sampleRate);
}

function arrangement(overrides: Partial<SectionArrangement> = {}): SectionArrangement {
  return { schema_version: 1, sample_rate_hz: rate, master_gain: 1,
    tracks: [track], clips: [clip], markers: [], crossfades: [], ...overrides };
}

async function mix(port: SectionEditorPort) {
  await port.request({ type: 'setEditLocked', locked: true });
  try {
    return await port.request({ type: 'mixdown' });
  } finally {
    await port.request({ type: 'setEditLocked', locked: false });
  }
}

declare global {
  interface Window {
    testAudioMass: {
      port: SectionEditorPort;
      snapshot: () => ReturnType<typeof portSnapshot>;
      dirtyCount: () => number;
      effectStates: () => boolean[];
      shortMix: () => Promise<Record<string, unknown>>;
      longMix: () => Promise<Record<string, unknown>>;
      crossfadeMix: () => Promise<Record<string, unknown>>;
      resample: () => Promise<{ frames: number }>;
      prepareEffects: () => Promise<void>;
      loadRejected: () => Promise<string>;
      prepareInvalidReplacement: () => Promise<string>;
      confirmDerived: () => Promise<Record<string, unknown>>;
    };
  }
}

function portSnapshot(port: SectionEditorPort) {
  return port.request({ type: 'readArrangement' });
}

window.addEventListener('pagehide', () => controller.abort(), { once: true });
void connection.then(async (port) => {
  let dirty = 0;
  const effects: boolean[] = [];
  port.onDirty(() => dirty++);
  port.onEffectPending((pending) => effects.push(pending));
  const tone = new Float32Array(rate);
  for (let i = 0; i < rate / 2; i++) tone[i] = 6_000 / 32_768 * Math.sin(i * 2 * Math.PI * 440 / rate);
  tone[rate - 1] = 0.5;
  await port.request({ type: 'loadSource', sourceId: 'tone', wav: wav([tone]) });
  await port.request({ type: 'restore', arrangement: arrangement() });
  window.testAudioMass = {
    port,
    snapshot: () => portSnapshot(port),
    dirtyCount: () => dirty,
    effectStates: () => effects,
    async shortMix() {
      const first = Float32Array.from({ length: 18 }, (_, i) => i === 17 ? 0.5 : 0.25);
      const left = Float32Array.from({ length: 2 }, () => 0.125);
      const right = Float32Array.from({ length: 2 }, () => 0.25);
      await port.request({ type: 'loadSource', sourceId: 'short', wav: wav([first]) });
      await port.request({ type: 'loadSource', sourceId: 'stereo', wav: wav([left, right]) });
      const snapshot = arrangement({
        master_gain: 0.5,
        tracks: [{ ...track, pan: -1, solo: true, gain: 0.5 },
          { ...track, track_id: 'stereo-lane', pan: 1, solo: true },
          { ...track, track_id: 'mute', muted: true, solo: true },
          { ...track, track_id: 'other' }],
        clips: [
          { ...clip, clip_id: 'first:a', sourceId: 'short', source_in_frame: 4, source_out_frame: 18,
            start_frame: 13, gain: 0.5, fade_in_frames: 2 },
          { ...clip, clip_id: 'second', sourceId: 'stereo', track_id: 'stereo-lane', source_out_frame: 2 },
          { ...clip, clip_id: 'muted-track', sourceId: 'short', track_id: 'mute', source_out_frame: 1, start_frame: 3 },
          { ...clip, clip_id: 'muted-clip', sourceId: 'short', source_out_frame: 1, start_frame: 4, muted: true },
          { ...clip, clip_id: 'unsoloed', sourceId: 'short', track_id: 'other', source_out_frame: 1, start_frame: 5 },
        ],
        crossfades: [{ first_clip_id: 'first:a', second_clip_id: 'second' }],
        markers: [{ marker_id: 'marker', frame: 17, label: '<img src="/unwanted">' }],
      });
      await port.request({ type: 'restore', arrangement: snapshot });
      const result = await mix(port);
      const [l, r] = result.channels;
      return { frames: result.frames, front: [l[0], r[0]], gap: [...l.slice(2, 13), ...r.slice(2, 13)],
        fade: [l[13], l[14], l[15]], last: [l[26], r[26]],
        arrangement: (await portSnapshot(port)).arrangement, expectedArrangement: snapshot };
    },
    async resample() {
      const source = wav([Float32Array.from({ length: 27 }, () => 0.125)], 44_100);
      return port.request({ type: 'loadSource', sourceId: '44k', wav: source,
        media: { sample_rate_hz: 44_100, frames: 27, channels: 1, sample_width_bytes: 2, byte_length: source.byteLength } });
    },
    async crossfadeMix() {
      const first = Float32Array.from({ length: 600 }, () => 0.5);
      const second = Float32Array.from({ length: 600 }, () => 0.25);
      await port.request({ type: 'loadSource', sourceId: 'first-overlap', wav: wav([first]) });
      await port.request({ type: 'loadSource', sourceId: 'second-overlap', wav: wav([second]) });
      const pair = { first_clip_id: 'clip', second_clip_id: 'second' };
      const parts = [
        { ...clip, sourceId: 'first-overlap', source_out_frame: 600 },
        { ...clip, clip_id: 'second', sourceId: 'second-overlap', source_out_frame: 600, start_frame: 358 },
      ];
      const snapshot = arrangement({ tracks: [{ ...track, pan: -1 }], clips: parts, crossfades: [pair] });
      await port.request({ type: 'restore', arrangement: snapshot });
      const before = (await mix(port)).channels[0];
      await port.request({ type: 'restore', arrangement: {
        ...snapshot, clips: [parts[0], { ...parts[1], start_frame: 360 }],
      } });
      const moved = await portSnapshot(port);
      const after = (await mix(port)).channels[0];
      return {
        activeEdges: [before[357], before[358], before[479], before[600]],
        inactiveEdges: [after[359], after[360], after[599], after[600]],
        retainedPair: moved.arrangement.crossfades[0], expectedPair: pair,
      };
    },
    async longMix() {
      const samples = Float32Array.of(0.5);
      await port.request({ type: 'loadSource', sourceId: 'long-last', wav: wav([samples, samples]) });
      await port.request({ type: 'restore', arrangement: arrangement({ clips: [{
        ...clip, sourceId: 'long-last', source_out_frame: 1, start_frame: 14_399_999,
      }] }) });
      const result = await mix(port);
      return { wavBytes: wav(result.channels).byteLength, frames: result.frames, bytes: result.channels.reduce((sum, samples) => sum + samples.byteLength, 0),
        silence: result.channels.map((samples) => samples[14_399_998]),
        last: result.channels.map((samples) => samples[14_399_999]) };
    },
    async prepareEffects() {
      const original = Float32Array.from({ length: 8_192 }, (_, i) => i > 1_023 && i < 7_168 ? 0.5 : 0.125);
      original[7_167] = -0.5;
      await port.request({ type: 'loadSource', sourceId: 'recording', wav: wav([original]), retainForDerivation: true });
      await port.request({ type: 'restore', arrangement: arrangement({ clips: [
        { ...clip, sourceId: 'recording', source_in_frame: 1_024, source_out_frame: 7_168 },
        { ...clip, clip_id: 'sibling', sourceId: 'recording', source_out_frame: 8_192, start_frame: 9_000 },
      ] }) });
    },
    async loadRejected() {
      const source = wav([new Float32Array((64 * 1024 * 1024 - 44) / 2)], 8_000);
      try {
        await port.request({ type: 'loadSource', sourceId: 'too-big', wav: source });
      } catch (error) {
        return String(error);
      }
      return 'Accepted';
    },
    async prepareInvalidReplacement() {
      const smaller = wav([Float32Array.of(0.125)]);
      await port.request({ type: 'loadSource', sourceId: 'replacement', wav: smaller });
      try {
        await port.request({ type: 'addSource', sourceId: 'replacement', replace: true });
      } catch (error) {
        await port.request({ type: 'discardSource', sourceId: 'replacement' });
        return String(error);
      }
      return 'Accepted';
    },
    async confirmDerived() {
      const snapshot = await portSnapshot(port);
      const derivedSourceId = snapshot.arrangement.clips[0].sourceId;
      const derived = await port.request({ type: 'readDerivedSource', sourceId: derivedSourceId });
      const sibling = await port.request({ type: 'readDerivedSource', sourceId: 'recording' });
      const derivedSamples = derived.channels[0];
      const originalSamples = sibling.channels[0];
      await port.request({ type: 'loadSource', sourceId: 'reopened-effect', wav: wav(derived.channels) });
      const reopened = await port.request({ type: 'readDerivedSource', sourceId: 'reopened-effect' });
      await port.request({ type: 'discardSource', sourceId: 'reopened-effect' });
      return {
        exactOnReopen: reopened.channels[0].every((sample, index) => sample === derivedSamples[index]),
        derivedSourceId,
        derivedFrames: derived.frames,
        derivedChannels: derived.channels.length,
        derivedSource: snapshot.derivedSources[0],
        endpoints: [derivedSamples[1_023], derivedSamples[1_024], derivedSamples[7_167], derivedSamples[7_168]],
        original: [originalSamples[1_023], originalSamples[1_024], originalSamples[7_167], originalSamples[7_168]],
        exactPcm: derivedSamples.every((sample) => Number.isInteger(sample * 32_768)),
      };
    },
  };
  status.textContent = 'Fixture loaded';
  mixButton.disabled = false;
  mixButton.onclick = async () => {
    mixButton.disabled = true;
    try {
      const mixed = await mix(port);
      const [left, right] = mixed.channels;
      status.textContent = JSON.stringify({
        frames: mixed.frames,
        channels: mixed.channels.length,
        tone: left[100] !== 0 && right[100] !== 0,
        gap: left[36_000] === 0 && right[36_000] === 0,
        last: left[mixed.frames - 1] > 0.3 && right[mixed.frames - 1] > 0.3,
      });
    } catch (error) {
      status.textContent = String(error);
    } finally {
      mixButton.disabled = false;
    }
  };
}).catch((error: unknown) => { status.textContent = String(error); });
