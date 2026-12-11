import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { runInNewContext } from 'node:vm';

const memory = { window: {}, ArrayBuffer, DataView, Float32Array };
const runtime = new URL('../../vendor/audiomass/tldw-pcm.js', import.meta.url);
runInNewContext(readFileSync(runtime, 'utf8'), memory);
const pcm = memory.window.TldwAudioPcm;

function wav(frames, { rate = 48_000, channels = 1, width = 2, extra = false } = {}) {
  const bytes = frames * channels * width;
  const fmtOffset = extra ? 24 : 12;
  const dataOffset = fmtOffset + 24;
  const data = new DataView(new ArrayBuffer(dataOffset + 8 + bytes + bytes % 2));
  data.setUint32(0, 0x52494646);
  data.setUint32(4, data.byteLength - 8, true);
  data.setUint32(8, 0x57415645);
  if (extra) {
    data.setUint32(12, 0x4a554e4b);
    data.setUint32(16, 3, true);
  }
  data.setUint32(fmtOffset, 0x666d7420);
  data.setUint32(fmtOffset + 4, 16, true);
  data.setUint16(fmtOffset + 8, 1, true);
  data.setUint16(fmtOffset + 10, channels, true);
  data.setUint32(fmtOffset + 12, rate, true);
  data.setUint32(fmtOffset + 16, rate * channels * width, true);
  data.setUint16(fmtOffset + 20, channels * width, true);
  data.setUint16(fmtOffset + 22, width * 8, true);
  data.setUint32(dataOffset, 0x64617461);
  data.setUint32(dataOffset + 4, bytes, true);
  return data.buffer;
}

const clip = (fields) => ({
  id: 'clip', track: 'voice', start: 0, in: 0, out: 30 / 48_000, fi: 0, fo: 0,
  ...fields,
});

test('clip intervals use exclusive integer frames, including the 27-frame regression', () => {
  assert.equal(pcm.secondsToEditorFrame(27 / 48_000), 27);
  const tail = clip({ start: 13 / 48_000, in: 4 / 48_000, out: 18 / 48_000 });
  assert.equal(pcm.renderLengthFrames([tail]), 27);
  assert.equal(pcm.clipWindow(tail, 25, 27).length, 2);
  assert.equal(pcm.clipWindow(tail, 25, 27).offset, 16);
  assert.equal(pcm.clipWindow(tail, 0, 27).start, 13);
  assert.equal(pcm.clipWindow(tail, 27, 30), null);
});

test('RIFF reads PCM shape through padded metadata and accepts complete 24-bit mono', () => {
  const buffer = wav(27, { rate: 44_100, width: 3, extra: true });
  const info = pcm.inspectWav(buffer);
  assert.equal(info.frames, 27);
  assert.equal(info.sample_rate_hz, 44_100);
  assert.equal(info.channels, 1);
  assert.equal(info.sample_width_bytes, 3);
  assert.equal(info.byte_length, buffer.byteLength);
  assert.equal(info.framesAt48k, 29);
  assert.equal(info.decodedBytes, 30 * 4);
  assert.throws(() => pcm.inspectWav(buffer, { ...info, frames: 26 }), /metadata/i);
  assert.throws(() => pcm.inspectWav(buffer.slice(0, -1)), /WAV/i);

  const malformed = wav(27);
  new DataView(malformed).setUint32(28, 1, true);
  assert.throws(() => pcm.inspectWav(malformed), /WAV/i);
});

test('extensible stereo PCM uses the PCM subformat GUID and valid-bit bounds', () => {
  const standard = wav(27, { channels: 2, width: 3 });
  const buffer = new ArrayBuffer(standard.byteLength + 24);
  const data = new DataView(buffer);
  const bytes = new Uint8Array(buffer);
  bytes.set(new Uint8Array(standard, 0, 36));
  bytes.set(Uint8Array.of(1, 0, 0, 0, 0, 0, 16, 0, 128, 0, 0, 170, 0, 56, 155, 113), 44);
  bytes.set(new Uint8Array(standard, 36), 60);
  data.setUint32(4, data.byteLength - 8, true);
  data.setUint32(16, 40, true);
  data.setUint16(20, 0xfffe, true);
  data.setUint16(36, 22, true);
  data.setUint16(38, 20, true);
  assert.equal(pcm.inspectWav(buffer).channels, 2);
  bytes[59] = 0;
  assert.throws(() => pcm.inspectWav(buffer), /WAV/i);
});

test('a 64 MiB low-rate WAV is refused before invoking a decoder', async () => {
  const buffer = wav((64 * 1024 * 1024 - 44) / 2, { rate: 8_000 });
  memory.window.OfflineAudioContext = class {
    constructor() { assert.fail('Decoder was invoked'); }
  };
  await assert.rejects(pcm.decodeWav(buffer, undefined, () => {}), /decoded audio limit/i);
});

test('the float transfer budget allows a full-length stereo mix and counts its copies', () => {
  const frames = pcm.MAX_FRAMES;
  const floatBytes = frames * 2 * Float32Array.BYTES_PER_ELEMENT;
  assert.equal(frames, 14_400_000);
  assert.ok(floatBytes > pcm.MAX_WAV_BYTES);
  assert.ok(pcm.mixWorkingBytes(frames) < pcm.MAX_OPERATION_BYTES);
  assert.equal(pcm.mixWorkingBytes(frames), floatBytes * 2 + frames * 4 + 44);
  assert.throws(() => pcm.mixWorkingBytes(frames + 1), /five-minute/i);
});

test('caps recording by remaining live stereo PCM capacity', () => {
  const liveBytes = 256 * 1024 * 1024 - 8 * 960;
  const result = pcm.recordingCapacity(48_000, liveBytes, 34 * 1024 * 1024);
  assert.equal(result.frames, 960);
  assert.equal(result.decodedBytes, 7_680);
  assert.equal(result.workingBytes, 34 * 1024 * 1024 + 11_520);
  assert.throws(() => pcm.recordingCapacity(48_000, 256 * 1024 * 1024, 34 * 1024 * 1024), /decoded audio limit/i);
});

test('reserves room for audio already decoded and for capture and WAV copies', () => {
  const liveBytes = 128 * 1024 * 1024;
  const overhead = 512 * 1024 * 1024 - liveBytes - 12 * 480;
  assert.equal(pcm.recordingCapacity(48_000, liveBytes, overhead).frames, 480);
  assert.throws(() => pcm.recordingCapacity(48_000, liveBytes, overhead + 12 * 480), /working memory limit/i);
});

test('crossfades need a configured same-track overlap longer than 240 frames', () => {
  const first = clip({ id: 'first', out: 600 / 48_000 });
  const second = clip({ id: 'second', start: 360 / 48_000, out: 600 / 48_000 });
  assert.equal(pcm.overlapFrames(first, second), null);
  second.start = 358 / 48_000;
  assert.deepEqual(Array.from(pcm.overlapFrames(first, second)), [358, 600]);
  assert.equal(pcm.overlapFrames(first, { ...second, track: 'music' }), null);
  const a = pcm.envelopePoints(first, [], 0, 600);
  assert.ok(a.every((point) => point.gain === 1));
  const points = pcm.envelopePoints(first, [second], 0, 600);
  assert.equal(points.find((point) => point.frame === 358).gain, 1);
  assert.ok(Math.abs(points.find((point) => point.frame === 479).gain - Math.SQRT1_2) < 1e-6);
  assert.ok(points.at(-1).gain < 1e-6);
});

test('fade boundaries as short as a frame, clip gain, mute and solo are retained', () => {
  const item = clip({ fi: 2 / 48_000, fo: 3 / 48_000 });
  const byFrame = new Map(pcm.envelopePoints(item, [], 0, 30).map(({ frame, gain }) => [frame, gain]));
  assert.equal(byFrame.get(0), 0);
  assert.equal(byFrame.get(1), 0.25);
  assert.equal(byFrame.get(2), 1);
  assert.equal(byFrame.get(27), 1);
  assert.equal(byFrame.get(30), 0);
  assert.equal(pcm.mixGain({ vol: 0.25 }, { vol: 0.5 }, false), 0.125);
  assert.equal(pcm.mixGain({ vol: 0.25 }, { mute: true }, false), 0);
  assert.equal(pcm.mixGain({ mute: true, solo: true }, {}, true), 0);
  assert.equal(pcm.mixGain({ solo: false }, {}, true), 0);
  assert.equal(pcm.mixGain({ solo: true }, {}, true), 1);
});

test('quantization round trips signed PCM and rejects clipped or nonfinite samples', () => {
  const q = pcm.quantizeSample;
  assert.equal(q(1), 32767 / 32768);
  assert.equal(q(-1), -1);
  assert.equal(q(0.5), 0.5);
  assert.equal(q(-1 / 32768), -1 / 32768);
  assert.throws(() => q(1.01), /gain/i);
  assert.throws(() => q(Infinity), /gain/i);
});

function audioBuffer(channels, length, sampleRate) {
  const data = Array.from({ length: channels }, () => new Float32Array(length));
  return { numberOfChannels: channels, length, sampleRate, getChannelData: (index) => data[index] };
}

class EffectContext {
  constructor(channels, frames, rate) {
    this.output = audioBuffer(channels, frames, rate);
    this.destination = {};
  }

  createBuffer(channels, frames, rate) { return audioBuffer(channels, frames, rate); }

  createBufferSource() {
    const source = {
      connect() {},
      start: (when, offset, duration) => {
        assert.equal(when, 0);
        this.input = source.buffer;
        this.offset = pcm.secondsToEditorFrame(offset);
        this.length = pcm.secondsToEditorFrame(duration);
      },
    };
    return source;
  }

  createDynamicsCompressor() { return { connect() {} }; }
  createConstantSource() {
    return {
      offset: { value: 1 },
      connect() {},
      start: () => { this.silentTail = true; },
    };
  }

  async startRendering() {
    for (let channel = 0; channel < this.output.numberOfChannels; channel++) {
      const input = this.input.getChannelData(channel);
      const output = this.output.getChannelData(channel);
      const limit = this.silentTail ? this.length : Math.max(0, this.length - 288);
      for (let i = 0; i < limit; i++) output[288 + i] = input[this.offset + i] * 0.5;
    }
    return this.output;
  }
}

test('compression flushes the lookahead and replaces just the selected range', async () => {
  memory.window.OfflineAudioContext = EffectContext;
  const original = audioBuffer(2, 7, 48_000);
  original.getChannelData(0).set([0.125, 0.25, 0.5, -0.75, 0.25, -0.125, 0.5]);
  original.getChannelData(1).set([0.125, 0.5, -0.5, 0.25, 0.25, -0.125, -0.5]);
  const result = await pcm.processEffect(original, 2, 4, 'compress', () => {});
  assert.equal(result.length, original.length);
  assert.equal(result.numberOfChannels, 2);
  assert.deepEqual(Array.from(result.getChannelData(0)), [0.125, 0.25, 0.25, -0.375, 0.25, -0.125, 0.5]);
  assert.deepEqual(Array.from(result.getChannelData(1)), [0.125, 0.5, -0.25, 0.125, 0.25, -0.125, -0.5]);
  assert.deepEqual(Array.from(original.getChannelData(0)), [0.125, 0.25, 0.5, -0.75, 0.25, -0.125, 0.5]);
});

test('peak normalization ignores silent selections and shares one gain across channels', async () => {
  memory.window.OfflineAudioContext = EffectContext;
  const original = audioBuffer(2, 5, 48_000);
  original.getChannelData(0).set([0.125, 0, 0.5, -0.125, 0.25]);
  original.getChannelData(1).set([0.25, 0, -0.25, 0.125, 0.5]);
  assert.equal(await pcm.processEffect(original, 1, 2, 'normalize', () => {}), original);
  const normalized = await pcm.processEffect(original, 2, 4, 'normalize', () => {});
  assert.deepEqual(Array.from(normalized.getChannelData(0)), [0.125, 0, 32767 / 32768, -0.25, 0.25]);
  assert.deepEqual(Array.from(normalized.getChannelData(1)), [0.25, 0, -0.5, 0.25, 0.5]);
});

test('history counts unique buffers and prunes the oldest snapshots first', () => {
  const sandbox = { PKAudioEditor: { _deps: {} } };
  const stateRuntime = new URL('../../vendor/audiomass/state.js', import.meta.url);
  runInNewContext(readFileSync(stateRuntime, 'utf8'), sandbox);
  const app = { fireEvent() {}, listenFor() {} };
  const state = new sandbox.PKAudioEditor._deps.state(5, app);
  const first = audioBuffer(1, 8, 48_000);
  const second = audioBuffer(1, 8, 48_000);
  const live = audioBuffer(1, 8, 48_000);
  const snapshot = (buffer) => ({ type: 'mult', mt: { clips: [{ buffer }, { buffer: live }, { buffer }] } });
  state.pushUndoState(snapshot(first));
  state.pushUndoState(snapshot(second));
  const retained = state.trimAudioHistory(new Set([live]), 32);
  assert.deepEqual([...retained], [live, second]);
  assert.equal(state.popUndoState().mt.clips[0].buffer, second);
  assert.equal(state.getLastUndoState(), undefined);
});

test('seeking into a fade preserves the automation used for full-section playback', () => {
  const item = clip({ out: 600 / 48_000, fi: 600 / 48_000 });
  const offline = pcm.envelopePoints(item, [], 0, 600);
  const seekFrame = 123;
  const next = offline.findIndex((point) => point.frame > seekFrame);
  const from = offline[next - 1];
  const to = offline[next];
  const expected = from.gain + (to.gain - from.gain) * (seekFrame - from.frame) / (to.frame - from.frame);
  const playback = pcm.envelopePoints(item, [], seekFrame, 600);
  assert.equal(playback[0].gain, expected);
  assert.deepEqual(playback.slice(1), offline.slice(next));
});

test('history cannot retain an effect while dropping its required recording ancestor', () => {
  const sandbox = { PKAudioEditor: { _deps: {} } };
  const stateRuntime = new URL('../../vendor/audiomass/state.js', import.meta.url);
  runInNewContext(readFileSync(stateRuntime, 'utf8'), sandbox);
  const state = new sandbox.PKAudioEditor._deps.state(5, { fireEvent() {}, listenFor() {} });
  const original = audioBuffer(1, 8, 48_000);
  const derived = audioBuffer(1, 8, 48_000);
  const snapshot = { type: 'mult', mt: { clips: [{ buffer: derived }, { buffer: original }] } };
  state.pushUndoState(snapshot);
  // Deduplicate the recording when the same undo snapshot already references it.
  assert.equal(state.trimAudioHistory(new Set(), 64, (buffer) => buffer === derived && original).size, 2);
  assert.equal(state.trimAudioHistory(new Set(), 32, (buffer) => buffer === derived && original).size, 0);
});

test('decode preserves exact signed PCM16 with a one-frame stereo WAV', async () => {
  const input = wav(1, { channels: 2 });
  const data = new DataView(input);
  data.setInt16(44, 32_767, true);
  data.setInt16(46, -32_768, true);
  memory.window.OfflineAudioContext = EffectContext;
  const { buffer } = await pcm.decodeWav(input, undefined, () => {});
  assert.equal(buffer.length, 1);
  assert.equal(buffer.numberOfChannels, 2);
  assert.equal(buffer.getChannelData(0)[0], 32_767 / 32_768);
  assert.equal(buffer.getChannelData(1)[0], -1);
});

test('decode sign-extends 24-bit data and reads it after RIFF padding', async () => {
  const input = wav(3, { width: 3, extra: true });
  new Uint8Array(input).set([0xff, 0xff, 0x7f, 0, 0, 0x80, 0xff, 0xff, 0xff], 56);
  memory.window.OfflineAudioContext = EffectContext;
  const { buffer } = await pcm.decodeWav(input, undefined, () => {});
  assert.deepEqual([...buffer.getChannelData(0)], [8_388_607 / 8_388_608, -1, -1 / 8_388_608]);
});
