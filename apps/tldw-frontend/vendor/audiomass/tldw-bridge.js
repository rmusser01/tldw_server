(() => {
  'use strict';

  const fragment = new URLSearchParams(window.location.hash.slice(1));
  const nonce = fragment.get('nonce');
  const parentOrigin = fragment.get('parentOrigin');
  if (window.parent === window || !nonce || !parentOrigin ||
    !/^https?:\/\/[^/]+$/.test(parentOrigin)) return;

  const pcm = window.TldwAudioPcm;
  const { EditorError, RATE, MAX_FRAMES, MAX_CLIPS, MAX_LIVE_BYTES, MAX_OPERATION_BYTES, MAX_WAV_BYTES } = pcm;
  const MAX_HISTORY_BYTES = 128 * 1024 * 1024;
  const identifier = (value) => typeof value === 'string' && value.length > 0 && Array.from(value).length <= 120;
  const label = (value) => typeof value === 'string' && Array.from(value).length <= 160;
  const gain = (value) => Number.isFinite(value) && value >= 0;
  const frameCount = (value, max = MAX_FRAMES) => Number.isSafeInteger(value) && value >= 0 && value <= max;
  const boolean = (value) => typeof value === 'boolean';
  const interfaceElement = (id) => document.getElementById(id);
  const play = interfaceElement('play');
  const stop = interfaceElement('stop');
  const playhead = interfaceElement('playhead-time');
  const status = interfaceElement('playback');
  const toolbar = interfaceElement('section-controls');
  const details = interfaceElement('clip-settings');
  const mute = interfaceElement('mute-clip');
  const clipGain = interfaceElement('clip-gain');
  const masterGain = interfaceElement('master-gain');
  const trackSelect = interfaceElement('clip-channel');
  const crossfade = interfaceElement('crossfade');
  const undo = interfaceElement('undo');
  const redo = interfaceElement('redo');
  const numericFields = [
    ['clip-start', 'start'], ['source-in', 'in'], ['source-out', 'out'],
    ['fade-in', 'fi'], ['fade-out', 'fo'],
  ].map(([id, key]) => [interfaceElement(id), key]);

  const sources = new Map();
  const sourceForBuffer = new WeakMap();
  const pending = new Set();
  const channel = new MessageChannel();
  let nextEffectId = 0;
  let restored = false;
  let editLocked = false;
  let effectPending = false;
  let closed = false;
  let handling = false;
  let playing = false;

  const interaction = {
    on: null,
    checkAndSet(owner) {
      if (blocked() || (this.on && this.on !== owner)) return false;
      this.on = owner;
      return true;
    },
    forceUnset(owner) {
      if (this.on === owner) this.on = null;
    },
  };
  const editor = window.PKAudioEditor.init('editor', {
    MainHeight: () => Math.max(0, window.innerHeight - toolbar.offsetHeight),
    InteractionHandler: interaction,
    CanUseAudio: (clips) => totalBytes(liveBuffers(clips)) <= MAX_LIVE_BYTES,
  });
  const timeline = editor.multitrack;

  function blocked() {
    return closed || !restored || editLocked || effectPending;
  }

  function close() {
    if (closed) return;
    closed = true;
    resize.disconnect();
    timeline.setEditLocked(true);
    timeline.restoreState({ tracks: [], clips: [] });
    timeline.clearClipboard();
    editor.state.clearAllState();
    sources.clear();
    pending.clear();
    window.WaveSurferAudioContext?.close().catch(() => {});
    channel.port1.close();
  }

  function liveBuffers(clips = timeline.getState().clips) {
    const buffers = new Set(pending);
    for (const clip of clips) {
      buffers.add(clip.buffer);
      const original = requiredOriginal(clip.buffer);
      if (original) buffers.add(original);
    }
    return buffers;
  }

  function requiredOriginal(buffer) {
    const source = sourceForBuffer.get(buffer);
    const original = sources.get(source?.derivedFromSourceId);
    return original?.retainForDerivation ? original.buffer : undefined;
  }

  function totalBytes(buffers) {
    let bytes = 0;
    for (const buffer of buffers) bytes += pcm.bufferBytes(buffer);
    return bytes;
  }

  function pruneHistory(limit = MAX_HISTORY_BYTES, live = liveBuffers()) {
    const clipboard = timeline.getClipboardBuffer();
    if (clipboard && !live.has(clipboard)) {
      const original = requiredOriginal(clipboard);
      const needsOriginal = original && !live.has(original);
      const bytes = pcm.bufferBytes(clipboard) + (needsOriginal ? pcm.bufferBytes(original) : 0);
      if (bytes > limit) {
        timeline.clearClipboard();
      } else {
        limit -= bytes;
        live.add(clipboard);
        if (needsOriginal) live.add(original);
      }
    }
    const kept = editor.state.trimAudioHistory(live, limit, requiredOriginal);
    for (const [sourceId, { buffer }] of sources) {
      if (!kept.has(buffer)) sources.delete(sourceId);
    }
  }

  function reserve(added, working) {
    const live = liveBuffers();
    const bytes = totalBytes(live);
    if (bytes + added > MAX_LIVE_BYTES)
      throw new EditorError('This would exceed the 256 MiB decoded audio limit. Remove audio or use a shorter source.');
    if (bytes + working > MAX_OPERATION_BYTES)
      throw new EditorError('This would exceed the audio working memory limit. Use a shorter section or source.');
    pruneHistory(Math.min(MAX_HISTORY_BYTES, MAX_OPERATION_BYTES - bytes - working), live);
  }

  function remember(sourceId, buffer, encodable, derivedFromSourceId, retainForDerivation = false) {
    const source = { sourceId, buffer, encodable, derivedFromSourceId, retainForDerivation };
    sources.set(sourceId, source);
    sourceForBuffer.set(buffer, source);
    return source;
  }

  function getSource(sourceId) {
    const source = identifier(sourceId) && sources.get(sourceId);
    if (!source) throw new EditorError('An audio source is unavailable. Reopen the section to load it again.');
    return source;
  }

  function arr(items, max) {
    return Array.isArray(items) && items.length <= max;
  }

  function restoreArrangement(arrangement) {
    const invalid = () => new EditorError('This saved arrangement is invalid or uses an unsupported version.');
    if (!arrangement || arrangement.schema_version !== 1 || arrangement.sample_rate_hz !== RATE ||
      !gain(arrangement.master_gain) || !arr(arrangement.tracks, 8) || !arr(arrangement.clips, MAX_CLIPS) ||
      !arr(arrangement.crossfades, 2016) || !arr(arrangement.markers, 64)) throw invalid();

    const trackIds = new Set();
    const tracks = arrangement.tracks.map((track) => {
      if (!track || !identifier(track.track_id) || trackIds.has(track.track_id) || !label(track.label) ||
        !gain(track.gain) || !Number.isFinite(track.pan) || Math.abs(track.pan) > 1 ||
        !boolean(track.muted) || !boolean(track.solo)) throw invalid();
      trackIds.add(track.track_id);
      return {
        id: track.track_id, name: track.label, vol: track.gain, pan: track.pan,
        mute: track.muted, solo: track.solo,
      };
    });

    const clipIds = new Set();
    const clips = arrangement.clips.map((clip) => {
      if (!clip || !identifier(clip.clip_id) || clipIds.has(clip.clip_id) || !trackIds.has(clip.track_id) ||
        !gain(clip.gain) || !boolean(clip.muted) || !frameCount(clip.start_frame) ||
        !frameCount(clip.fade_in_frames) || !frameCount(clip.fade_out_frames)) throw invalid();
      const { buffer } = getSource(clip.sourceId);
      const length = clip.source_out_frame - clip.source_in_frame;
      if (!frameCount(clip.source_in_frame, buffer.length) || !frameCount(clip.source_out_frame, buffer.length) ||
        length < 1 || clip.start_frame + length > MAX_FRAMES ||
        clip.fade_in_frames + clip.fade_out_frames > length) throw invalid();
      clipIds.add(clip.clip_id);
      return {
        id: clip.clip_id, track: clip.track_id, buffer, name: 'Audio',
        start: pcm.frameToSeconds(clip.start_frame), in: pcm.frameToSeconds(clip.source_in_frame),
        out: pcm.frameToSeconds(clip.source_out_frame), fi: pcm.frameToSeconds(clip.fade_in_frames),
        fo: pcm.frameToSeconds(clip.fade_out_frames), vol: clip.gain, mute: clip.muted,
      };
    });

    const xfades = Object.create(null);
    for (const pair of arrangement.crossfades) {
      if (!pair || pair.first_clip_id === pair.second_clip_id ||
        !clipIds.has(pair.first_clip_id) || !clipIds.has(pair.second_clip_id)) throw invalid();
      const key = timeline.pairKey(pair.first_clip_id, pair.second_clip_id);
      if (xfades[key]) throw invalid();
      xfades[key] = [pair.first_clip_id, pair.second_clip_id];
    }
    const markerIds = new Set();
    for (const marker of arrangement.markers) {
      if (!marker || !identifier(marker.marker_id) || markerIds.has(marker.marker_id) ||
        !label(marker.label) || !frameCount(marker.frame)) throw invalid();
      markerIds.add(marker.marker_id);
    }
    if (totalBytes(new Set(clips.map(({ buffer }) => buffer))) > MAX_LIVE_BYTES) throw invalid();

    timeline.restoreState({
      tracks, clips, xfades, markers: arrangement.markers, master_vol: arrangement.master_gain,
      selected_clip: clips[0]?.id, selected_track: clips[0]?.track ?? tracks[0]?.id,
    });
    timeline.clearClipboard();
    editor.state.clearAllState();
    pending.clear();
    pruneHistory();
    restored = true;
    timeline.setEditLocked(blocked());
    refreshControls();
    status.textContent = clips.length ? 'Ready to play' : 'No audio loaded';
  }

  function readArrangement() {
    if (!restored) throw new EditorError('Open an arrangement before reading edits.');
    pruneHistory();
    const state = timeline.getState();
    const derivedSources = new Map();
    const originalIds = new Set();
    for (const { derivedFromSourceId } of sources.values()) {
      if (derivedFromSourceId) originalIds.add(derivedFromSourceId);
    }
    const clips = state.clips.map((clip) => {
      const { sourceId, derivedFromSourceId } = sourceForBuffer.get(clip.buffer);
      if (derivedFromSourceId) derivedSources.set(sourceId, { sourceId, derivedFromSourceId });
      return {
        clip_id: clip.id, track_id: clip.track, sourceId,
        start_frame: pcm.startFrame(clip), source_in_frame: pcm.inFrame(clip), source_out_frame: pcm.outFrame(clip),
        fade_in_frames: pcm.secondsToEditorFrame(clip.fi), fade_out_frames: pcm.secondsToEditorFrame(clip.fo),
        gain: clip.vol, muted: clip.mute,
      };
    });

    return {
      arrangement: {
        schema_version: 1, sample_rate_hz: RATE, master_gain: state.master_vol,
        tracks: state.tracks.map((track) => ({
          track_id: track.id, label: track.name, gain: track.vol, pan: track.pan,
          muted: track.mute, solo: track.solo,
        })),
        clips,
        crossfades: Object.values(state.xfades).map(([first_clip_id, second_clip_id]) => ({
          first_clip_id, second_clip_id,
        })),
        markers: state.markers,
      },
      derivedSources: Array.from(derivedSources.values()),
      retainedSourceIds: Array.from(new Set([...sources.keys(), ...originalIds])),
      selectedTrackId: state.selected_track ?? null,
    };
  }

  function transferPcm(buffer) {
    const channels = Array.from({ length: buffer.numberOfChannels }, (_, c) => {
      const samples = new Float32Array(buffer.length);
      buffer.copyFromChannel(samples, c);
      return samples;
    });
    return {
      value: { frames: buffer.length, channels },
      transfers: channels.map((samples) => samples.buffer),
    };
  }

  async function applyCommand(command) {
    switch (command.type) {
      case 'loadSource': {
        if (!identifier(command.sourceId) || sources.has(command.sourceId))
          throw new EditorError('Use a new source ID for each WAV.');
        if (command.retainForDerivation !== undefined && !boolean(command.retainForDerivation))
          throw new EditorError('The recording source settings are invalid.');
        const { buffer, info } = await pcm.decodeWav(command.wav, command.media, reserve);
        if (closed) return { value: null };
        const encodable = info.sample_rate_hz === RATE && info.sample_width_bytes === 2;
        if (command.retainForDerivation && !encodable)
          throw new EditorError('Recordings must use 48 kHz PCM16.');
        remember(command.sourceId, buffer, encodable, undefined, command.retainForDerivation);
        pending.add(buffer);
        return { value: { frames: buffer.length } };
      }
      case 'restore':
        if (effectPending) throw new EditorError('Wait for the effect to finish.');
        restoreArrangement(command.arrangement);
        return { value: null };
      case 'readArrangement':
        return { value: readArrangement() };
      case 'addSource': {
        if (!restored || effectPending) throw new EditorError('Open an arrangement and finish any effect before adding audio.');
        if (command.replace !== undefined && !boolean(command.replace))
          throw new EditorError('The source edit is invalid.');
        const { buffer } = getSource(command.sourceId);
        timeline.addSource(buffer, command.replace);
        pending.delete(buffer);
        pruneHistory();
        refreshControls();
        return { value: null };
      }
      case 'discardSource': {
        const source = sources.get(command.sourceId);
        if (source && pending.delete(source.buffer)) pruneHistory();
        return { value: null };
      }
      case 'readDerivedSource': {
        const { buffer, encodable } = getSource(command.sourceId);
        if (!encodable) throw new EditorError('This audio source must be saved from its original WAV.');
        const bytes = pcm.bufferBytes(buffer);
        if (bytes / 2 + 44 > MAX_WAV_BYTES) throw new EditorError('This WAV would exceed the 64 MiB upload limit.');
        reserve(0, bytes + bytes / 2 + 44);
        return transferPcm(buffer);
      }
      case 'setEditLocked':
        if (!boolean(command.locked)) throw new EditorError('The edit lock is invalid.');
        if (command.locked && effectPending) throw new EditorError('Wait for the effect to finish.');
        editLocked = command.locked;
        timeline.setEditLocked(blocked());
        refreshControls();
        return { value: null };
      case 'reserveRecording': {
        if (!restored || !editLocked || !frameCount(command.workingOverheadBytes, MAX_OPERATION_BYTES))
          throw new EditorError('Lock the section before allocating audio working memory.');
        const state = timeline.getState();
        if (state.clips.length >= MAX_CLIPS) throw new EditorError('A section supports up to 64 clips. Remove a clip before recording.');
        const track = state.tracks.find(({ id }) => id === state.selected_track) ?? state.tracks[0];
        const end = pcm.renderLengthFrames(state.clips.filter((clip) => clip.track === track?.id));
        const liveBytes = totalBytes(liveBuffers(state.clips));
        const { frames, decodedBytes, workingBytes } = pcm.recordingCapacity(MAX_FRAMES - end, liveBytes, command.workingOverheadBytes);
        reserve(decodedBytes, workingBytes);
        return { value: { frames } };
      }
      case 'mixdown': {
        if (!restored || !editLocked || effectPending)
          throw new EditorError('Lock the section before rendering a mix.');
        const frames = pcm.renderLengthFrames(timeline.getState().clips);
        reserve(0, pcm.mixWorkingBytes(frames));
        const mix = await timeline.renderSection();
        if (mix.length !== frames || mix.sampleRate !== RATE || mix.numberOfChannels !== 2)
          throw new EditorError('The browser returned an invalid mix.');
        return transferPcm(mix);
      }
      case 'stop':
        timeline.Stop();
        return { value: null };
      default:
        throw new EditorError('Unknown AudioMass command.');
    }
  }

  function safeMessage(error, fallback) {
    return error instanceof EditorError ? error.message : fallback;
  }

  channel.port1.onmessage = async ({ data }) => {
    if (closed || !data) return;
    if (data.type === 'close') {
      close();
      return;
    }
    if (data.type !== 'command' || !Number.isSafeInteger(data.requestId) || data.requestId < 1 ||
      !data.command || typeof data.command.type !== 'string') return;

    const result = { type: 'result', requestId: data.requestId, command: data.command.type };
    if (handling) {
      channel.port1.postMessage({ ...result, ok: false, error: 'An audio operation is still running.' });
      return;
    }
    handling = true;
    try {
      const { value, transfers = [] } = await applyCommand(data.command);
      if (!closed) channel.port1.postMessage({ ...result, ok: true, value }, transfers);
    } catch (error) {
      if (!closed) channel.port1.postMessage({
        ...result, ok: false, error: safeMessage(error, 'The browser could not complete the audio operation.'),
      });
    } finally {
      handling = false;
    }
  };

  function refreshControls() {
    if (closed) return;
    const state = timeline.getState();
    const selected = timeline.getSelectedClip();
    const disabled = blocked();
    play.disabled = disabled || !state.clips.length;
    stop.disabled = disabled || !state.clips.length;
    undo.disabled = disabled || !editor.state.canUndo();
    redo.disabled = disabled || !editor.state.canRedo();
    masterGain.disabled = disabled;
    playhead.disabled = disabled || !state.clips.length;
    masterGain.value = state.master_vol;
    for (const control of document.querySelectorAll('[data-needs-clip]'))
      control.disabled = disabled || !selected;
    details.hidden = !selected;
    if (selected) {
      for (const [input, field] of numericFields) input.value = selected[field];
      clipGain.value = selected.vol;
      mute.textContent = selected.mute ? 'Unmute clip' : 'Mute clip';
      const crossfadeState = timeline.getClipCrossfade();
      crossfade.disabled = disabled || !crossfadeState;
      crossfade.textContent = crossfadeState === 2 ? 'Remove crossfade' : 'Crossfade';
      trackSelect.replaceChildren(...state.tracks.map((track) => {
        const option = document.createElement('option');
        option.value = track.id;
        option.textContent = track.name;
        return option;
      }));
      trackSelect.value = selected.track;
    }
  }

  function editClip(fields) {
    if (blocked()) return;
    try {
      timeline.updateSelectedClip(fields);
    } catch (error) {
      status.textContent = safeMessage(error, 'Could not update the clip.');
    }
  }

  async function applyEffect(effect) {
    const clip = timeline.getSelectedClip();
    if (!clip || blocked() || handling) return;
    const part = timeline.getClipPart(clip);
    const original = sourceForBuffer.get(clip.buffer);
    effectPending = true;
    channel.port1.postMessage({ type: 'effectPending', pending: true });
    try {
      timeline.setEditLocked(true);
      refreshControls();
      status.textContent = effect === 'normalize' ? 'Normalizing audio' : 'Compressing audio';
      const buffer = await pcm.processEffect(clip.buffer, pcm.inFrame(part), pcm.outFrame(part), effect, reserve);
      if (closed) return;
      if (buffer === clip.buffer) {
        status.textContent = 'The selected audio is silent';
        return;
      }
      let sourceId;
      do sourceId = 'fx-' + (++nextEffectId); while (sources.has(sourceId));
      remember(sourceId, buffer, true, original.derivedFromSourceId ?? original.sourceId);
      if (!timeline.replaceSelectedBuffer(clip, buffer))
        throw new EditorError('The selected clip changed before the effect could be applied.');
      status.textContent = effect === 'normalize' ? 'Peak normalized' : 'Compression applied';
    } catch (error) {
      status.textContent = safeMessage(error, 'The browser could not apply the effect.');
    } finally {
      effectPending = false;
      if (!closed) {
        timeline.setEditLocked(blocked());
        refreshControls();
        channel.port1.postMessage({ type: 'effectPending', pending: false });
      }
    }
  }

  play.onclick = () => {
    if (blocked()) return;
    try {
      timeline.Play();
    } catch (error) {
      status.textContent = safeMessage(error, 'The browser could not start playback.');
    }
  };
  stop.onclick = () => timeline.Stop();
  undo.onclick = () => editor.fireEvent('StateRequestUndo');
  redo.onclick = () => editor.fireEvent('StateRequestRedo');
  mute.onclick = () => editClip({ mute: !timeline.getSelectedClip()?.mute });
  crossfade.onclick = () => editor.fireEvent('RequestActionCrossfade');
  interfaceElement('split-clip').onclick = () => editor.fireEvent('RequestActionCut', true);
  interfaceElement('delete-clip').onclick = () => editor.fireEvent('RequestActionCut');
  interfaceElement('normalize').onclick = () => void applyEffect('normalize');
  interfaceElement('compress').onclick = () => void applyEffect('compress');
  clipGain.onchange = () => {
    if (gain(clipGain.valueAsNumber)) editClip({ vol: clipGain.valueAsNumber });
    else refreshControls();
  };
  masterGain.onchange = () => {
    if (gain(masterGain.valueAsNumber)) timeline.setMasterGain(masterGain.valueAsNumber);
    else refreshControls();
  };
  interfaceElement('apply-clip-settings').onclick = () => {
    const update = { track: trackSelect.value };
    for (const [input, field] of numericFields) {
      if (!Number.isFinite(input.valueAsNumber) || input.valueAsNumber < 0) return;
      update[field] = pcm.frameToSeconds(pcm.secondsToEditorFrame(input.valueAsNumber));
    }
    editClip(update);
  };
  playhead.onchange = () => {
    if (!blocked() && frameCount(pcm.secondsToEditorFrame(playhead.valueAsNumber)))
      timeline.SeekToSeconds(playhead.valueAsNumber);
  };
  document.addEventListener('keydown', (event) => {
    if (blocked() || event.defaultPrevented || /INPUT|SELECT|TEXTAREA/.test(event.target.tagName)) return;
    const modifier = event.ctrlKey || event.metaKey;
    const key = event.key.toLowerCase();
    const command = modifier && key === 'z' ? (event.shiftKey ? 'StateRequestRedo' : 'StateRequestUndo')
      : modifier && key === 'y' ? 'StateRequestRedo'
      : modifier && key === 'c' ? 'RequestActionCopy'
      : modifier && key === 'v' ? 'RequestActionPaste'
      : key === 'delete' ? 'RequestActionCut'
      : null;
    if (!command) return;
    event.preventDefault();
    editor.fireEvent(command);
  });

  editor.listenFor('DidPlaybackError', () => {
    status.textContent = 'The browser could not start playback.';
  });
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
    if (data && playhead !== document.activeElement) playhead.value = data[0];
  });
  editor.listenFor('DidSelectClip', refreshControls);
  editor.listenFor('DidDeselectClip', refreshControls);
  editor.listenFor('DidUpdateMultitrack', refreshControls);
  editor.listenFor('DidStateChange', () => {
    if (closed) return;
    undo.disabled = blocked() || !editor.state.canUndo();
    redo.disabled = blocked() || !editor.state.canRedo();
  });
  editor.listenFor('DidEditMultitrack', () => {
    if (closed) return;
    pruneHistory();
    refreshControls();
    channel.port1.postMessage({ type: 'dirty', dirty: true });
  });

  const resize = new ResizeObserver(() => {
    window.requestAnimationFrame(() => {
      if (!closed) editor.fireEvent('RequestResize');
    });
  });
  resize.observe(toolbar);
  window.addEventListener('resize', () => editor.fireEvent('RequestResize'));
  window.addEventListener('pagehide', close, { once: true });
  timeline.setEditLocked(true);
  refreshControls();
  status.textContent = 'No audio loaded';
  window.parent.postMessage({ type: 'audiomass-ready', nonce }, parentOrigin, [channel.port2]);
})();
