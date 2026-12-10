(() => {
  'use strict';

  const fragment = new URLSearchParams(window.location.hash.slice(1));
  const nonce = fragment.get('nonce');
  const parentOrigin = fragment.get('parentOrigin');
  if (window.parent === window || !nonce || !parentOrigin ||
    !/^https?:\/\/[^/]+$/.test(parentOrigin)) return;

  const play = document.querySelector('#play');
  const stop = document.querySelector('#stop');
  const status = document.querySelector('#playback');
  const toolbar = document.querySelector('.tldw-audio-controls');
  const interaction = {
    on: null,
    checkAndSet(owner) {
      if (this.on && this.on !== owner) return false;
      this.on = owner;
      return true;
    },
    forceUnset(owner) {
      if (this.on === owner) this.on = null;
    },
  };
  const editor = window.PKAudioEditor.init('editor', {
    MainHeight: () => window.innerHeight - toolbar.offsetHeight,
    InteractionHandler: interaction,
  });
  const timeline = editor.multitrack;
  const channel = new MessageChannel();
  let source;
  let restoring = false;
  let playing = false;
  let closed = false;
  let handling = false;

  function close() {
    if (closed) return;
    closed = true;
    timeline.Stop();
    source = undefined;
    channel.port1.close();
  }

  function fixtureFrameCount(wav) {
    const header = new DataView(wav);
    const channels = header.getUint16(22, true);
    const bytes = header.getUint32(40, true);
    // Stage 1 only accepts the exact PCM shape produced by the fixture runner.
    if (header.getUint32(0) !== 0x52494646 ||
      header.getUint32(4, true) !== wav.byteLength - 8 ||
      header.getUint32(8) !== 0x57415645 || header.getUint32(12) !== 0x666d7420 ||
      header.getUint32(16, true) !== 16 || header.getUint16(20, true) !== 1 ||
      (channels !== 1 && channels !== 2) || header.getUint32(24, true) !== 48_000 ||
      header.getUint32(28, true) !== 48_000 * channels * 2 ||
      header.getUint16(32, true) !== channels * 2 || header.getUint16(34, true) !== 16 ||
      header.getUint32(36) !== 0x64617461 || bytes !== wav.byteLength - 44 ||
      bytes === 0 || bytes % (channels * 2) !== 0) throw new Error('Expected full PCM WAV.');
    const frames = bytes / (channels * 2);
    if (frames > 14_400_000) throw new Error('WAV exceeds the section limits.');
    return frames;
  }

  async function applyCommand(command) {
    switch (command.type) {
      case 'loadSource': {
        if (typeof command.sourceId !== 'string' || !command.sourceId || command.sourceId.length > 128 ||
          !(command.wav instanceof ArrayBuffer) || command.wav.byteLength < 44 ||
          command.wav.byteLength > 64 * 1024 * 1024) throw new Error('Invalid WAV source.');
        const frames = fixtureFrameCount(command.wav);
        const decoder = new OfflineAudioContext(1, 1, 48_000);
        const buffer = await decoder.decodeAudioData(command.wav);
        if (closed || buffer.length !== frames ||
          buffer.numberOfChannels > 2) throw new Error('WAV exceeds the section limits.');
        source = { id: command.sourceId, buffer };
        return { value: { frames: buffer.length } };
      }
      case 'restore': {
        if (!source || source.id !== command.sourceId ||
          typeof command.label !== 'string' || command.label.length > 160) throw new Error('Source unavailable.');
        restoring = true;
        try {
          timeline.restoreState({
            tracks: [{ id: 'mt1', name: 'Audio' }],
            clips: [{
              id: 'mc1', track: 'mt1', name: command.label, start: 0,
              out: source.buffer.duration, buffer: source.buffer,
            }],
          });
          editor.state.clearAllState();
        } finally {
          restoring = false;
        }
        play.disabled = false;
        stop.disabled = false;
        status.textContent = 'Ready to play';
        return { value: null };
      }
      case 'mixdown': {
        const mix = await new Promise((resolve) => timeline.MixdownAsync(null, resolve));
        if (!mix || closed) throw new Error('Mixdown failed.');
        const channels = [mix.getChannelData(0).slice(), mix.getChannelData(1).slice()];
        return {
          value: { frames: mix.length, channels },
          transfers: channels.map((channel) => channel.buffer),
        };
      }
      case 'stop':
        timeline.Stop();
        return { value: null };
      default:
        throw new Error('Unknown AudioMass command.');
    }
  }

  channel.port1.onmessage = async ({ data }) => {
    if (closed || !data) return;
    if (data.type === 'close') {
      close();
      return;
    }
    if (data.type !== 'command' || !Number.isSafeInteger(data.requestId) ||
      !data.command || typeof data.command.type !== 'string' || handling) return;

    handling = true;
    const result = { type: 'result', requestId: data.requestId, command: data.command.type };
    try {
      const { value, transfers = [] } = await applyCommand(data.command);
      if (!closed) channel.port1.postMessage({ ...result, ok: true, value }, transfers);
    } catch {
      if (!closed) channel.port1.postMessage({ ...result, ok: false });
    } finally {
      handling = false;
    }
  };

  play.onclick = () => timeline.Play();
  stop.onclick = () => timeline.Stop();
  editor.listenFor('DidPlay', () => {
    playing = true;
    status.textContent = 'Playing';
    delete status.dataset.audible;
  });
  editor.listenFor('DidStopPlay', () => {
    playing = false;
    status.textContent = 'Stopped';
  });
  editor.listenFor('DidAudioProcess', (data) => {
    if (playing && data && data[1]?.some((level) => level > -65)) status.dataset.audible = 'true';
  });
  editor.listenFor('DidUpdateMultitrack', () => {
    if (!restoring && !closed) channel.port1.postMessage({ type: 'dirty', dirty: true });
  });
  window.addEventListener('resize', () => editor.fireEvent('RequestResize'));
  window.addEventListener('pagehide', close, { once: true });
  window.parent.postMessage({ type: 'audiomass-ready', nonce }, parentOrigin, [channel.port2]);
})();
