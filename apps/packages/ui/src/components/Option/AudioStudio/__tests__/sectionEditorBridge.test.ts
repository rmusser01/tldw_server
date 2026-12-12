import { afterEach, describe, expect, test, vi } from 'vitest';
import { connectSectionEditor } from '../sectionEditorBridge';

const editorPath = '/audiomass/v1/index.html';
const resources: (() => void)[] = [];

function mount() {
  const frame = document.createElement('iframe');
  const controller = new AbortController();
  const connection = connectSectionEditor(frame, editorPath, controller.signal);
  document.body.appendChild(frame);
  const channel = new MessageChannel();
  const nonce = new URLSearchParams(new URL(frame.src).hash.slice(1)).get('nonce');
  const loaded = () => frame.dispatchEvent(new Event('load'));
  const sendHello = (overrides: MessageEventInit = {}) => window.dispatchEvent(new MessageEvent('message', {
    source: frame.contentWindow,
    origin: 'null',
    data: { type: 'audiomass-ready', nonce },
    ports: [channel.port2],
    ...overrides,
  }));
  resources.push(() => {
    controller.abort();
    channel.port1.close();
    channel.port2.close();
    frame.remove();
  });
  return { frame, controller, connection, sendHello, loaded, channel };
}

async function replyWith(value: unknown) {
  const fixture = mount();
  fixture.loaded();
  fixture.sendHello();
  const port = await fixture.connection;
  fixture.channel.port1.onmessage = ({ data }) => fixture.channel.port1.postMessage({
    type: 'result', requestId: data.requestId, command: data.command.type, ok: true, value,
  });
  return port;
}

afterEach(() => {
  for (const clear of resources.splice(0)) clear();
  vi.useRealTimers();
});

describe('AudioMass editor connection', () => {
  test.each(['hello first', 'load first'])('connects after both signals (%s)', async (order) => {
    const fixture = mount();
    let connected = false;
    void fixture.connection.then(() => { connected = true; });
    const [first, second] = order === 'hello first'
      ? [fixture.sendHello, fixture.loaded]
      : [fixture.loaded, fixture.sendHello];
    first();
    await Promise.resolve();
    expect(connected).toBe(false);
    second();
    const port = await fixture.connection;
    expect(fixture.frame.getAttribute('sandbox')).toBe('allow-scripts');
    port.close();
  });

  test('ignores foreign, duplicate, and mismatched hellos', async () => {
    const fixture = mount();
    fixture.loaded();
    const duplicate = new MessageChannel();
    resources.push(() => { duplicate.port1.close(); duplicate.port2.close(); });
    const ports = [duplicate.port2];
    fixture.sendHello({ origin: window.location.origin, ports });
    fixture.sendHello({ source: window, ports });
    fixture.sendHello({ data: { type: 'audiomass-ready', nonce: 'retired' }, ports });
    fixture.sendHello({ ports: [] });
    fixture.sendHello();
    const port = await fixture.connection;
    fixture.sendHello({ ports: [duplicate.port2] });
    fixture.channel.port1.onmessage = ({ data }) => fixture.channel.port1.postMessage({
      type: 'result', requestId: data.requestId, command: 'stop', ok: true, value: null,
    });
    await expect(port.request({ type: 'stop' })).resolves.toBeNull();
  });

  test('rejects oversized WAVs before transferring their buffers', async () => {
    const fixture = mount();
    fixture.loaded();
    fixture.sendHello();
    const port = await fixture.connection;
    const wav = new ArrayBuffer(64 * 1024 * 1024 + 1);
    await expect(port.request({ type: 'loadSource', sourceId: 'test', wav })).rejects.toThrow(/limit/i);
    expect(wav.byteLength).toBe(64 * 1024 * 1024 + 1);
  });

  test('invalidates a pending request after a later frame navigation', async () => {
    const fixture = mount();
    fixture.loaded();
    fixture.sendHello();
    const port = await fixture.connection;
    const request = port.request({ type: 'mixdown' });
    fixture.loaded();
    await expect(request).rejects.toThrow(/closed/i);
    await expect(port.request({ type: 'stop' })).rejects.toThrow(/closed/i);
    expect(fixture.frame.src).toBe('about:blank');
  });

  test('unloads the editor document if a connected request times out', async () => {
    vi.useFakeTimers();
    const fixture = mount();
    fixture.loaded();
    fixture.sendHello();
    const port = await fixture.connection;
    const expected = expect(port.request({ type: 'mixdown' })).rejects.toThrow(/timed out/i);
    await vi.runAllTimersAsync();
    await expected;
    expect(fixture.frame.src).toBe('about:blank');
  });

  test('rejects a mismatched response to the current request', async () => {
    const fixture = mount();
    fixture.loaded();
    fixture.sendHello();
    const port = await fixture.connection;
    fixture.channel.port1.onmessage = ({ data }) => fixture.channel.port1.postMessage({
      type: 'result', requestId: data.requestId, command: 'mixdown', ok: true, value: null,
    });
    await expect(port.request({ type: 'stop' })).rejects.toThrow(/response/i);
  });

  test('rejects a response that does not declare success or failure', async () => {
    const fixture = mount();
    fixture.loaded();
    fixture.sendHello();
    const port = await fixture.connection;
    fixture.channel.port1.onmessage = ({ data }) => fixture.channel.port1.postMessage({
      type: 'result', requestId: data.requestId, command: 'stop', value: null,
    });
    await expect(port.request({ type: 'stop' })).rejects.toThrow(/invalid AudioMass editor response/i);
  });

  test('rejects a mix with truncated channel data', async () => {
    const fixture = mount();
    fixture.loaded();
    fixture.sendHello();
    const port = await fixture.connection;
    fixture.channel.port1.onmessage = ({ data }) => fixture.channel.port1.postMessage({
      type: 'result', requestId: data.requestId, command: 'mixdown', ok: true,
      value: { frames: 2, channels: [new Float32Array(2), new Float32Array(1)] },
    });
    await expect(port.request({ type: 'mixdown' })).rejects.toThrow(/invalid AudioMass editor response/i);
  });

  test('allows a source longer than the editable timeline', async () => {
    const port = await replyWith({ frames: 14_400_001 });
    await expect(port.request({
      type: 'loadSource', sourceId: 'source', wav: new ArrayBuffer(44),
    })).resolves.toEqual({ frames: 14_400_001 });
  });

  test('accepts one mono channel for effect-derived audio', async () => {
    const port = await replyWith({ frames: 2, channels: [new Float32Array(2)] });
    await expect(port.request({ type: 'readDerivedSource', sourceId: 'effect' }))
      .resolves.toMatchObject({ frames: 2 });
  });

  test('rejects arrangement data with invalid source references before persistence', async () => {
    const port = await replyWith({
      arrangement: {
        schema_version: 1, sample_rate_hz: 48_000, master_gain: 1,
        tracks: [{ track_id: 'track', label: 'Track', gain: 1, pan: 0, muted: false, solo: false }],
        clips: [{ track_id: 'track', clip_id: 'clip', sourceId: [], start_frame: 0,
          source_in_frame: 0, source_out_frame: 2, fade_in_frames: 0, fade_out_frames: 0,
          gain: 1, muted: false }],
        markers: [], crossfades: [],
      },
      derivedSources: [],
      retainedSourceIds: ['source'],
      selectedTrackId: 'track',
    });
    await expect(port.request({ type: 'readArrangement' })).rejects.toThrow(/response/i);
  });

  test('ends an unanswered connection on timeout', async () => {
    vi.useFakeTimers();
    const fixture = mount();
    const expected = expect(fixture.connection).rejects.toThrow(/did not initialize/i);
    await vi.runAllTimersAsync();
    await expected;
  });

  test('ends an unanswered connection on abort', async () => {
    const fixture = mount();
    fixture.controller.abort();
    await expect(fixture.connection).rejects.toThrow(/closed/i);
    expect(fixture.frame.src).toBe('about:blank');
  });
});
