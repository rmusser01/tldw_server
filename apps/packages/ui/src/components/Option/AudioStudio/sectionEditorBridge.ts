import type { SectionEditManifest, SectionWavInfo } from '@/services/audio-studio';

const maxWavBytes = 64 * 1024 * 1024;
const maxSourceFrames = (256 * 1024 * 1024) / Float32Array.BYTES_PER_ELEMENT;
const timeoutMs = 10_000;

export const sectionSampleRate = 48_000;
export const maxSectionFrames = 5 * 60 * sectionSampleRate;

export type SectionArrangement = Omit<SectionEditManifest, 'clips'> & {
  clips: Array<Omit<SectionEditManifest['clips'][number], 'source'> & { sourceId: string }>;
};

type ArrangementSnapshot = {
  arrangement: SectionArrangement;
  derivedSources: { sourceId: string; derivedFromSourceId: string }[];
  retainedSourceIds: string[];
  selectedTrackId: string | null;
};

export type SectionEditorCommand =
  | { type: 'loadSource'; sourceId: string; wav: ArrayBuffer; media?: Omit<SectionWavInfo, 'sha256'>; retainForDerivation?: boolean }
  | { type: 'restore'; arrangement: SectionArrangement }
  | { type: 'addSource'; sourceId: string; replace?: boolean }
  | { type: 'discardSource'; sourceId: string }
  | { type: 'readArrangement' }
  | { type: 'readDerivedSource'; sourceId: string }
  | { type: 'setEditLocked'; locked: boolean }
  | { type: 'reserveRecording'; workingOverheadBytes: number }
  | { type: 'mixdown' }
  | { type: 'stop' };

export type SectionMix = {
  frames: number;
  channels: [Float32Array, Float32Array];
};

type SectionEditorResults = {
  loadSource: { frames: number };
  restore: null;
  addSource: null;
  discardSource: null;
  readArrangement: ArrangementSnapshot;
  readDerivedSource: { frames: number; channels: Float32Array[] };
  setEditLocked: null;
  reserveRecording: { frames: number };
  mixdown: SectionMix;
  stop: null;
};

export type SectionEditorPort = {
  request<C extends SectionEditorCommand>(command: C): Promise<SectionEditorResults[C['type']]>;
  onDirty(listener: (dirty: boolean) => void): () => void;
  onEffectPending(listener: (pending: boolean) => void): () => void;
  close(): void;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

const identifier = (value: unknown) => typeof value === 'string' && value.length > 0 && Array.from(value).length <= 120;
const label = (value: unknown) => typeof value === 'string' && Array.from(value).length <= 160;
const gain = (value: unknown) => typeof value === 'number' && Number.isFinite(value) && value >= 0;
function isFrameCount(value: unknown, max = maxSectionFrames): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value >= 0 && value <= max;
}

function records(
  value: unknown,
  maxItems: number,
  valid: (item: Record<string, unknown>) => boolean,
): boolean {
  return Array.isArray(value) && value.length <= maxItems &&
    value.every((item) => isRecord(item) && valid(item));
}

function isArrangementSnapshot(value: Record<string, unknown>) {
  const { arrangement, derivedSources, retainedSourceIds, selectedTrackId } = value;
  return isRecord(arrangement) &&
    arrangement.schema_version === 1 && arrangement.sample_rate_hz === sectionSampleRate &&
    gain(arrangement.master_gain) &&
    records(arrangement.tracks, 8, (track) =>
      identifier(track.track_id) && label(track.label) && gain(track.gain) &&
      typeof track.pan === 'number' && Math.abs(track.pan) <= 1 &&
      typeof track.muted === 'boolean' && typeof track.solo === 'boolean') &&
    records(arrangement.clips, 64, (clip) =>
      identifier(clip.clip_id) && identifier(clip.track_id) && identifier(clip.sourceId) &&
      isFrameCount(clip.source_in_frame, maxSourceFrames) && isFrameCount(clip.source_out_frame, maxSourceFrames) &&
      isFrameCount(clip.start_frame) && isFrameCount(clip.fade_in_frames) && isFrameCount(clip.fade_out_frames) &&
      gain(clip.gain) && typeof clip.muted === 'boolean') &&
    records(arrangement.crossfades, 2016, (pair) => identifier(pair.first_clip_id) && identifier(pair.second_clip_id)) &&
    records(arrangement.markers, 64, (marker) =>
      identifier(marker.marker_id) && label(marker.label) && isFrameCount(marker.frame)) &&
    records(derivedSources, 64, (source) => identifier(source.sourceId) && identifier(source.derivedFromSourceId)) &&
    Array.isArray(retainedSourceIds) && retainedSourceIds.every(identifier) &&
    (selectedTrackId === null || identifier(selectedTrackId));
}

function matchesResult(command: SectionEditorCommand['type'], value: unknown): boolean {
  if (command === 'restore' || command === 'stop' || command === 'setEditLocked' ||
    command === 'addSource' || command === 'discardSource')
    return value === null;
  if (!isRecord(value)) return false;
  if (command === 'readArrangement') return isArrangementSnapshot(value);
  if (command === 'reserveRecording') return isFrameCount(value.frames) && value.frames >= sectionSampleRate / 1_000;
  if (!isFrameCount(value.frames, command === 'mixdown' ? maxSectionFrames : maxSourceFrames) || value.frames === 0)
    return false;
  if (command === 'loadSource') return true;
  const { frames, channels } = value;
  return Array.isArray(channels) &&
    (command === 'mixdown' ? channels.length === 2
      : channels.length >= 1 && channels.length <= 2 && 44 + frames * channels.length * 2 <= maxWavBytes) &&
    channels.every((channel: unknown) =>
      ArrayBuffer.isView(channel) && Object.prototype.toString.call(channel) === '[object Float32Array]' &&
      (channel as Float32Array).length === frames);
}

/** Bind a fresh, dedicated iframe and unload its editor document on close. */
export function connectSectionEditor(
  frame: HTMLIFrameElement,
  src: string,
  signal: AbortSignal,
  onDisconnect?: (reason: Error) => void,
): Promise<SectionEditorPort> {
  const url = new URL(src, window.location.href);
  if (url.origin !== window.location.origin) {
    return Promise.reject(new Error('AudioMass editor must use the WebUI origin.'));
  }
  const nonce = Array.from(crypto.getRandomValues(new Uint8Array(16)),
    (byte) => byte.toString(16).padStart(2, '0')).join('');
  url.hash = new URLSearchParams({ nonce, parentOrigin: window.location.origin }).toString();

  return new Promise((resolve, reject) => {
    let port: MessagePort | undefined;
    let loaded = false;
    let closed = false;
    let nextRequestId = 0;
    let pending: {
      requestId: number;
      command: SectionEditorCommand['type'];
      finish: (value?: unknown, error?: Error) => void;
    } | undefined;
    const dirtyListeners = new Set<(dirty: boolean) => void>();
    const effectListeners = new Set<(pending: boolean) => void>();
    const connectTimeout = window.setTimeout(
      () => close(new Error('AudioMass editor did not initialize.')),
      timeoutMs,
    );

    function close(reason = new Error('AudioMass editor connection closed.')) {
      if (closed) return;
      closed = true;
      window.clearTimeout(connectTimeout);
      window.removeEventListener('message', onHello);
      frame.removeEventListener('load', onLoad);
      signal.removeEventListener('abort', onAbort);
      if (port) {
        port.postMessage({ type: 'close' });
        port.close();
      }
      frame.src = 'about:blank';
      pending?.finish(undefined, reason);
      dirtyListeners.clear();
      effectListeners.clear();
      if (loaded && !signal.aborted) onDisconnect?.(reason);
      reject(reason);
    }

    function onAbort() { close(); }

    function onLoad() {
      if (loaded) close();
      else {
        loaded = true;
        connect();
      }
    }

    function onHello(event: MessageEvent<unknown>) {
      if (closed || port || !frame.contentWindow || event.source !== frame.contentWindow ||
        event.origin !== 'null' || !isRecord(event.data) ||
        event.data.type !== 'audiomass-ready' || event.data.nonce !== nonce ||
        event.ports.length !== 1) return;
      port = event.ports[0];
      connect();
    }

    function connect() {
      if (!loaded || !port || closed) return;
      const channel = port;
      window.clearTimeout(connectTimeout);
      window.removeEventListener('message', onHello);
      channel.onmessage = ({ data }: MessageEvent<unknown>) => {
        if (closed || !isRecord(data)) return;
        if (data.type === 'dirty' && typeof data.dirty === 'boolean') {
          const dirty = data.dirty;
          dirtyListeners.forEach((listener) => listener(dirty));
          return;
        }
        if (data.type === 'effectPending' && typeof data.pending === 'boolean') {
          const pendingEffect = data.pending;
          effectListeners.forEach((listener) => listener(pendingEffect));
          return;
        }
        if (data.type !== 'result' || !pending || data.requestId !== pending.requestId) return;
        if (data.command !== pending.command || typeof data.ok !== 'boolean' ||
          (data.ok && !matchesResult(pending.command, data.value))) {
          close(new Error('Invalid AudioMass editor response.'));
          return;
        }
        if (data.ok) pending.finish(data.value);
        else pending.finish(undefined, new Error(
          typeof data.error === 'string' && data.error.length <= 240
            ? data.error : 'AudioMass could not complete the request.',
        ));
      };
      channel.onmessageerror = () => close(new Error('Invalid AudioMass editor message.'));
      resolve({
        request<C extends SectionEditorCommand>(command: C): Promise<SectionEditorResults[C['type']]> {
          if (closed) return Promise.reject(new Error('AudioMass editor connection closed.'));
          if (pending) return Promise.reject(new Error('AudioMass editor is busy.'));
          if (command.type === 'loadSource' && (command.wav.byteLength === 0 || command.wav.byteLength > maxWavBytes)) {
            return Promise.reject(new Error('The WAV file exceeds the editor limit or is empty.'));
          }
          const requestId = ++nextRequestId;
          return new Promise((resolveRequest, rejectRequest) => {
            const requestTimeout = window.setTimeout(
              () => close(new Error('AudioMass editor request timed out.')),
              timeoutMs,
            );
            pending = {
              requestId,
              command: command.type,
              finish(value, error) {
                window.clearTimeout(requestTimeout);
                pending = undefined;
                if (error) rejectRequest(error);
                else resolveRequest(value as SectionEditorResults[C['type']]);
              },
            };
            const transfers = command.type === 'loadSource' ? [command.wav] : [];
            try {
              channel.postMessage({ type: 'command', requestId, command }, transfers);
            } catch {
              close(new Error('Could not send an AudioMass editor request.'));
            }
          });
        },
        onDirty(listener) {
          if (!closed) dirtyListeners.add(listener);
          return () => { dirtyListeners.delete(listener); };
        },
        onEffectPending(listener) {
          if (!closed) effectListeners.add(listener);
          return () => { effectListeners.delete(listener); };
        },
        close,
      });
    }

    if (signal.aborted) {
      close();
      return;
    }
    signal.addEventListener('abort', onAbort, { once: true });
    window.addEventListener('message', onHello);
    frame.addEventListener('load', onLoad);
    frame.setAttribute('sandbox', 'allow-scripts');
    frame.src = url.href;
  });
}
