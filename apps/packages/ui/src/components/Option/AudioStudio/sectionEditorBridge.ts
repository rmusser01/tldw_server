const maxWavBytes = 64 * 1024 * 1024;
const maxSectionFrames = 5 * 60 * 48_000;
const timeoutMs = 10_000;

export type SectionEditorCommand =
  | { type: 'loadSource'; sourceId: string; wav: ArrayBuffer }
  | { type: 'restore'; sourceId: string; label: string }
  | { type: 'mixdown' }
  | { type: 'stop' };

export type SectionMix = {
  frames: number;
  channels: [Float32Array, Float32Array];
};

type SectionEditorResults = {
  loadSource: { frames: number };
  restore: null;
  mixdown: SectionMix;
  stop: null;
};

type SectionEditorPort = {
  request<C extends SectionEditorCommand>(command: C): Promise<SectionEditorResults[C['type']]>;
  onDirty(listener: (dirty: boolean) => void): () => void;
  close(): void;
};

function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === 'object' && value !== null;
}

function isFrameCount(value: unknown): value is number {
  return typeof value === 'number' && Number.isInteger(value) && value > 0 && value <= maxSectionFrames;
}

function matchesResult(command: SectionEditorCommand['type'], value: unknown): boolean {
  if (command === 'restore' || command === 'stop') return value === null;
  if (!isRecord(value) || !isFrameCount(value.frames)) return false;
  if (command === 'loadSource') return true;
  const { frames, channels } = value;
  return Array.isArray(channels) && channels.length === 2 &&
    channels.every((channel: unknown) => channel instanceof Float32Array && channel.length === frames);
}

/** Bind a fresh, dedicated iframe and unload its editor document on close. */
export function connectSectionEditor(
  frame: HTMLIFrameElement,
  src: string,
  signal: AbortSignal,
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
        if (data.type !== 'result' || !pending || data.requestId !== pending.requestId) return;
        if (data.command !== pending.command || typeof data.ok !== 'boolean' ||
          (data.ok && !matchesResult(pending.command, data.value))) {
          close(new Error('Invalid AudioMass editor response.'));
          return;
        }
        if (data.ok) pending.finish(data.value);
        else pending.finish(undefined, new Error('AudioMass could not complete the request.'));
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
