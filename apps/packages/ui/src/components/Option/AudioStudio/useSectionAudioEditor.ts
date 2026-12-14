import React from 'react';
import { useAudioRecorder } from '@/hooks/useAudioRecorder';
import {
  fetchSectionSourceWav, publishSectionMix, readSectionEditor, saveSectionEdit,
  type AudioStudioArtifact, type AudioStudioRequestOptions, type SavedSectionEdit,
  type SectionAudioSource, type SectionEditorRead, type SectionReadyState, type SectionWavInfo,
} from '@/services/audio-studio';
import { encodePcm16Wav } from '@/utils/encode-pcm-wav';
import { inspectSectionWav, MAX_SECTION_SOURCE_BYTES } from '@/utils/section-wav';
import { createAudioStudioIdempotencyKey } from './generationPayload';
import {
  connectSectionEditor, maxSectionFrames, sectionSampleRate,
  type SectionArrangement, type SectionEditorCommand, type SectionEditorPort,
} from './sectionEditorBridge';
import {
  createSectionAudioStorage, getSectionReceipt, responseDetail, responseStatus, sectionAudioError,
  type SectionReceipt, type StageIntent,
} from './sectionAudioPersistence';

type SaveBody = Parameters<typeof saveSectionEdit>[2];
type MixBody = Parameters<typeof publishSectionMix>[2];
const maxCaptureBytes = 16 * 1024 * 1024;
const captureOverrunMs = 1_000;
// Budget a late stop and the final codec packet before trimming to the reserved timeline frames.
const captureDecodeOverrunFrames = (captureOverrunMs + 250) * sectionSampleRate / 1_000;
const captureOverheadBytes = 2 * maxCaptureBytes + captureDecodeOverrunFrames * 2 * Float32Array.BYTES_PER_ELEMENT + 44;
type Source = { artifactId: string } | { file?: File; upload: StageIntent };
type Pending =
  | { kind: 'save'; body: SaveBody; arrangement: SectionArrangement }
  | { kind: 'mix'; editId: string; upload: StageIntent; body?: MixBody };

type EditorProps = {
  frameUrl: string;
  projectId: string;
  sectionId: string;
  ownerKey: string;
  options: AudioStudioRequestOptions;
  matchingTake?: AudioStudioArtifact;
  onArtifactsChanged?: () => void;
};

function emptyArrangement(): SectionArrangement {
  return {
    schema_version: 1, sample_rate_hz: sectionSampleRate, master_gain: 1,
    tracks: [{ track_id: 'track-1', label: 'Track 1', gain: 1, pan: 0, muted: false, solo: false }],
    clips: [], markers: [], crossfades: [],
  };
}

async function encodeRecording(blob: Blob, maxFrames: number, assertCurrent: () => void) {
  if (!blob.size || blob.size > maxCaptureBytes) throw new Error('The recording was empty or exceeded 16 MiB.');
  const decoder = new OfflineAudioContext(1, 1, sectionSampleRate);
  const encoded = await blob.arrayBuffer();
  assertCurrent();
  const decoded = await decoder.decodeAudioData(encoded);
  assertCurrent();
  if (decoded.length > maxFrames + captureDecodeOverrunFrames) throw new Error('The recording exceeded its duration limit.');
  if (decoded.numberOfChannels > 2) throw new Error('Use a mono or stereo recording.');
  const channels = Array.from({ length: decoded.numberOfChannels }, (_, index) =>
    decoded.getChannelData(index).subarray(0, maxFrames));
  // Lossy microphone codecs can overshoot full scale when decoded.
  let peak = 1;
  for (const channel of channels) {
    for (const sample of channel) {
      if (!Number.isFinite(sample)) throw new Error('The recording contains invalid audio samples.');
      peak = Math.max(peak, Math.abs(sample));
    }
  }
  if (peak > 1) {
    for (const channel of channels) {
      for (let frame = 0; frame < channel.length; frame++) channel[frame] /= peak;
    }
  }
  return encodePcm16Wav(channels, sectionSampleRate);
}

type EditorRuntime = {
  scope: AudioStudioRequestOptions & { signal: AbortSignal; assertCurrent: () => void };
  storage: ReturnType<typeof createSectionAudioStorage>;
  sources: Map<string, Source>;
  request: SectionEditorPort['request'];
  disconnected: boolean;
  pending?: Pending;
  dirty: boolean;
  editId: string | null;
  version: number;
  conflictVersion?: number;
};

function recoveredMix(value: Record<string, unknown> | undefined): AudioStudioArtifact | undefined {
  if (value?.artifact_type === 'section_audio_mix' && typeof value.artifact_id === 'string')
    return value as AudioStudioArtifact;
}

const isUnknownResult = (error: unknown) => !responseStatus(error) || Number(responseStatus(error)) >= 500;

/** Bind the frame, draft, microphone and requests to the same section and owner lifetime. */
export function useSectionAudioEditor({
  frameUrl, projectId, sectionId, ownerKey, options, matchingTake, onArtifactsChanged,
}: EditorProps) {
  const host = React.useRef<HTMLDivElement>(null);
  const runtime = React.useRef<EditorRuntime | null>(null);
  const openingTake = React.useRef(matchingTake);
  openingTake.current = matchingTake;
  const notify = React.useRef(onArtifactsChanged);
  notify.current = onArtifactsChanged;
  const recorder = useAudioRecorder();
  const capture = React.useRef<{ session: EditorRuntime; frames: number } | null>(null);
  const busy = React.useRef(false);
  const [ready, setReady] = React.useState(false);
  const [dirty, setDirty] = React.useState(false);
  const [hasClips, setHasClips] = React.useState(false);
  const [editId, setEditId] = React.useState<string | null>(null);
  const [readyState, setReadyState] = React.useState<SectionReadyState>();
  const [conflictVersion, setConflictVersion] = React.useState<number>();
  const [pending, setPending] = React.useState<Pending['kind']>();
  const [mix, setMix] = React.useState<AudioStudioArtifact>();
  const [operation, setOperation] = React.useState<string>();
  const [capturing, setCapturing] = React.useState(false);
  const [effectPending, setEffectPending] = React.useState(false);
  const [status, setStatus] = React.useState('');
  const [error, setError] = React.useState('');
  const [load, setLoad] = React.useState(0);

  React.useEffect(() => {
    const container = host.current;
    if (!container) return;
    const controller = new AbortController();
    let port: SectionEditorPort | undefined;
    const sources: EditorRuntime['sources'] = new Map();
    const abort = () => {
      controller.abort();
      port?.close();
      port = undefined;
      sources.clear();
      capture.current = null;
    };
    if (options.signal?.aborted) abort();
    else options.signal?.addEventListener('abort', abort, { once: true });
    const scope = {
      ...options,
      signal: controller.signal,
      assertCurrent: () => {
        controller.signal.throwIfAborted();
        options.assertCurrent?.();
      },
    };
    const frame = document.createElement('iframe');
    frame.title = 'AudioMass section editor';
    frame.className = 'block h-[580px] min-h-[420px] w-full bg-surface2';
    frame.referrerPolicy = 'no-referrer';
    const connection = connectSectionEditor(frame, frameUrl, controller.signal, () => {
      session.disconnected = true;
      abort();
      setOperation(undefined);
      setCapturing(false);
      setEffectPending(false);
      setReady(false);
      setError('The editor disconnected. Reload the saved arrangement to continue.');
    });
    container.appendChild(frame);
    const storage = createSectionAudioStorage(projectId, sectionId, ownerKey, scope);
    const session: EditorRuntime = {
      scope, storage, sources, disconnected: false, dirty: false, version: 0, editId: null,
      async request<C extends SectionEditorCommand>(command: C) {
        scope.assertCurrent();
        const result = await (await connection).request(command);
        scope.assertCurrent();
        return result;
      },
    };
    runtime.current = session;
    busy.current = true;
    setReady(false);
    setDirty(false);
    setHasClips(false);
    setEditId(null);
    setReadyState(undefined);
    setConflictVersion(undefined);
    setError('');
    setStatus('');
    setPending(undefined);
    setMix(undefined);
    setCapturing(false);
    setEffectPending(false);
    setOperation('Opening section audio…');
    const initialTake = openingTake.current;

    async function loadWav(artifactId: string, info?: SectionWavInfo) {
      if (info && info.byte_length > MAX_SECTION_SOURCE_BYTES) throw new Error('WAV exceeds 64 MiB.');
      const wav = await fetchSectionSourceWav(projectId, artifactId, scope);
      scope.assertCurrent();
      const { frames } = await session.request({ type: 'loadSource', sourceId: artifactId, wav, media: info ?? inspectSectionWav(wav) });
      session.sources.set(artifactId, { artifactId });
      return frames;
    }

    void (async () => {
      try {
        port = await connection;
        scope.assertCurrent();
        const receipt = storage.readReceipt();
        const head = await readSectionEditor(projectId, sectionId, scope, receipt);
        scope.assertCurrent();
        session.version = head.audio_state_version;
        session.editId = head.edit_id;
        setEditId(head.edit_id);
        setReadyState(head);
        let arrangement = emptyArrangement();

        if (head.manifest) {
          const loaded = new Set<string>();
          const clips = [];
          for (const { source, ...clip } of head.manifest.clips) {
            const artifactId = source.artifact_id;
            if (!artifactId) throw new Error('A saved clip is missing its audio reference.');
            if (!loaded.has(artifactId)) {
              try {
                await loadWav(artifactId, head.sources[artifactId]);
              } catch (error) {
                throw new Error(`Saved source ${artifactId} could not load. ${sectionAudioError(error)}`);
              }
              loaded.add(artifactId);
            }
            clips.push({ ...clip, sourceId: artifactId });
          }
          arrangement = { ...head.manifest, clips };
          setStatus('Saved arrangement loaded');
        } else if (initialTake) {
          const take = initialTake;
          try {
            if ((take.size_bytes ?? 0) > MAX_SECTION_SOURCE_BYTES)
              throw new Error('This take exceeds 64 MiB. Choose a shorter WAV to edit.');
            const frames = await loadWav(take.artifact_id);
            arrangement.clips.push({
              clip_id: 'first-take', track_id: arrangement.tracks[0].track_id, sourceId: take.artifact_id,
              source_in_frame: 0, source_out_frame: Math.min(frames, maxSectionFrames), start_frame: 0,
              gain: 1, muted: false, fade_in_frames: 0, fade_out_frames: 0,
            });
            setStatus(`Started with generated take ${take.artifact_id}${frames > maxSectionFrames ? ' (first five minutes)' : ''}`);
          } catch (error) {
            scope.assertCurrent();
            setError(`The matching take could not open. ${sectionAudioError(error)}`);
          }
        }
        await session.request({ type: 'restore', arrangement });
        port.onDirty((changed) => {
          if (!controller.signal.aborted && changed) {
            session.dirty = true;
            setDirty(true);
            setStatus('');
          }
        });
        port.onEffectPending((active) => {
          if (!controller.signal.aborted) setEffectPending(active);
        });
        if (receipt) {
          const result = getSectionReceipt(head, receipt);
          if (receipt.operation === 'save_edit') {
            if (result?.edit_id === head.edit_id && result?.edit_id)
              setStatus('Save confirmed on reopen');
            else if (result?.edit_id)
              setStatus(`The earlier save was confirmed. The current server edit is version ${head.audio_state_version}.`);
            else setStatus('The earlier save could not be confirmed. The current server arrangement is open.');
          } else {
            setMix(recoveredMix(result));
            setStatus(result ? 'Render confirmed on reopen' : 'The earlier render could not be confirmed. Check the project’s mixes.');
          }
          storage.clearReceipt();
        }
        setHasClips(arrangement.clips.length > 0);
        setReady(true);
      } catch (error) {
        if (!controller.signal.aborted) {
          setError(sectionAudioError(error));
          frame.hidden = true;
        }
      } finally {
        if (!controller.signal.aborted) {
          busy.current = false;
          setOperation(undefined);
        }
      }
    })();
    return () => {
      abort();
      options.signal?.removeEventListener('abort', abort);
      frame.remove();
      runtime.current = null;
      busy.current = false;
    };
  }, [frameUrl, load, options, ownerKey, projectId, sectionId]);

  function begin(label: string, allowPending = false) {
    const session = runtime.current;
    if (!session || !ready || session.disconnected || busy.current || (!allowPending && session.pending)) return;
    session.scope.assertCurrent();
    session.scope.assertCanWrite?.();
    busy.current = true;
    setOperation(label);
    setError('');
    setStatus('');
    return session;
  }

  async function finish(session: EditorRuntime) {
    if (session.scope.signal.aborted) return;
    try {
      if (!session.pending && !session.disconnected) await session.request({ type: 'setEditLocked', locked: false });
    } catch (error) {
      if (!session.scope.signal.aborted) setError(sectionAudioError(error));
    } finally {
      if (!session.scope.signal.aborted) {
        busy.current = false;
        setOperation(undefined);
        setPending(session.pending?.kind);
      }
    }
  }

  const reportError = (session: EditorRuntime | undefined, error: unknown) => {
    if (!session?.scope.signal.aborted) setError(sectionAudioError(error));
  };

  async function attach(session: EditorRuntime, sourceId: string, wav: ArrayBuffer, source: Source, replace: boolean) {
    const media = inspectSectionWav(wav);
    await session.request({
      type: 'loadSource', sourceId, wav, media,
      retainForDerivation: 'upload' in source && !source.file,
    });
    try {
      await session.request({ type: 'addSource', sourceId, replace });
    } catch (error) {
      if (!session.scope.signal.aborted && !session.disconnected)
        await session.request({ type: 'discardSource', sourceId });
      throw error;
    }
    session.sources.set(sourceId, source);
    session.dirty = true;
    setDirty(true);
  }

  async function addAudio(input: File | AudioStudioArtifact, replace = false) {
    let session: EditorRuntime | undefined;
    try {
      session = begin(replace ? 'Replacing take…' : 'Adding audio…');
      if (!session) return;
      await session.request({ type: 'setEditLocked', locked: true });
      if (input instanceof File) {
        if (input.size > MAX_SECTION_SOURCE_BYTES) throw new Error('Choose a WAV that is 64 MiB or smaller.');
        const sourceId = createAudioStudioIdempotencyKey('source', '');
        await attach(session, sourceId, await input.arrayBuffer(), { file: input, upload: {} }, replace);
      } else {
        const { arrangement } = await session.request({ type: 'readArrangement' });
        const sources = session.sources;
        const reused = arrangement.clips.find(({ sourceId }) => {
          const source = sources.get(sourceId);
          return source && 'artifactId' in source && source.artifactId === input.artifact_id;
        });
        if (reused) {
          await session.request({ type: 'addSource', sourceId: reused.sourceId, replace });
          return;
        }
        if ((input.size_bytes ?? 0) > MAX_SECTION_SOURCE_BYTES) throw new Error('Choose a take that is 64 MiB or smaller.');
        const wav = await fetchSectionSourceWav(projectId, input.artifact_id, session.scope);
        await attach(session, createAudioStudioIdempotencyKey('source', ''), wav, { artifactId: input.artifact_id }, replace);
      }
    } catch (error) {
      reportError(session, error);
    } finally {
      if (session) await finish(session);
    }
  }

  const { blob, error: recorderError, clearRecording, startRecording, stopRecording } = recorder;
  async function recordTake() {
    let session: EditorRuntime | undefined;
    try {
      session = begin('Preparing microphone…');
      if (!session) return;
      if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === 'undefined')
        throw new Error('Microphone recording requires a supported browser on HTTPS or localhost.');
      await session.request({ type: 'setEditLocked', locked: true });
      const { frames } = await session.request({ type: 'reserveRecording', workingOverheadBytes: captureOverheadBytes });
      capture.current = { session, frames };
      setCapturing(true);
      await startRecording({
        owner: 'audio_studio', maxDurationMs: frames * 1000 / sectionSampleRate,
        maxDurationOverrunMs: captureOverrunMs, maxBytes: maxCaptureBytes, signal: session.scope.signal,
      });
    } catch (error) {
      capture.current = null;
      reportError(session, error);
      if (session && !session.scope.signal.aborted) {
        setCapturing(false);
        await finish(session);
      }
    }
  }

  React.useEffect(() => {
    const active = capture.current;
    if (!active || (!blob && !recorderError)) return;
    capture.current = null;
    const { session, frames } = active;
    void (async () => {
      try {
        session.scope.assertCurrent();
        if (recorderError) throw new Error(recorderError);
        if (!blob) throw new Error('No audio was recorded.');
        setOperation('Adding recorded audio…');
        const wav = await encodeRecording(blob, frames, session.scope.assertCurrent);
        clearRecording();
        await attach(session, createAudioStudioIdempotencyKey('recording', ''), wav, { upload: {} }, false);
      } catch (error) {
        reportError(session, error);
      } finally {
        if (!session.scope.signal.aborted) {
          clearRecording();
          await finish(session);
          setCapturing(false);
        }
      }
    })();
    // A captured Blob is consumed once, against the frame and remaining timeline reserved at start.
  }, [blob, recorderError, clearRecording]);

  async function prepareSave(session: EditorRuntime, version: number): Promise<Extract<Pending, { kind: 'save' }>> {
    const { arrangement, derivedSources, retainedSourceIds } = await session.request({ type: 'readArrangement' });
    const retained = new Set(retainedSourceIds);
    for (const id of session.sources.keys()) if (!retained.has(id)) session.sources.delete(id);
    const lineage = new Map(derivedSources.map(({ sourceId, derivedFromSourceId }) => [sourceId, derivedFromSourceId]));
    const refs = new Map<string, SectionAudioSource>();

    async function resolve(sourceId: string, origin = false): Promise<SectionAudioSource> {
      const existing = refs.get(sourceId);
      if (existing) return existing;
      let source = session.sources.get(sourceId);
      if (!source) {
        if (!lineage.has(sourceId) || origin) throw new Error('A clip’s audio source is missing. Reload the saved arrangement.');
        source = { upload: {} };
        session.sources.set(sourceId, source);
      }
      if ('artifactId' in source) {
        const ref = { artifact_id: source.artifactId };
        refs.set(sourceId, ref);
        return ref;
      }
      const ancestor = lineage.get(sourceId);
      if (ancestor && (origin || ancestor === sourceId)) throw new Error('Invalid audio effect ancestry.');
      const file = source.file;
      const stageId = await session.storage.stage(source.upload, async () => {
        if (file) return file.arrayBuffer();
        const pcm = await session.request({ type: 'readDerivedSource', sourceId });
        return encodePcm16Wav(pcm.channels, sectionSampleRate);
      }, ancestor ? await resolve(ancestor, true) : undefined);
      const ref = { stage_id: stageId };
      refs.set(sourceId, ref);
      return ref;
    }

    const clips = [];
    for (const { sourceId, ...clip } of arrangement.clips) {
      clips.push({ ...clip, source: await resolve(sourceId) });
    }
    return {
      kind: 'save', arrangement,
      body: {
        expected_audio_state_version: version,
        manifest: { ...arrangement, clips },
        request_key: createAudioStudioIdempotencyKey('save', projectId),
      },
    };
  }

  async function readReceipt(session: EditorRuntime, receipt: SectionReceipt) {
    try {
      const head = await readSectionEditor(projectId, sectionId, session.scope, receipt);
      session.scope.assertCurrent();
      return head;
    } catch {
      session.scope.assertCurrent();
    }
  }

  function updateConflict(session: EditorRuntime, head: SectionReadyState, message: string) {
    session.conflictVersion = head.audio_state_version;
    setConflictVersion(head.audio_state_version);
    setReadyState(head);
    setError(message);
  }

  function confirmSave(session: EditorRuntime, draft: Extract<Pending, { kind: 'save' }>, saved: SavedSectionEdit) {
    const sources = new Map(saved.manifest.clips.map((clip) => [clip.clip_id, clip.source.artifact_id]));
    for (const clip of draft.arrangement.clips) {
      const artifactId = sources.get(clip.clip_id);
      if (!artifactId) throw new Error('The save returned an incomplete arrangement. Reload to check the result.');
      session.sources.set(clip.sourceId, { artifactId });
    }
    session.pending = undefined;
    session.storage.clearReceipt();
    session.version = saved.audio_state_version;
    session.editId = saved.edit_id;
    session.dirty = false;
    session.conflictVersion = undefined;
    setHasClips(saved.manifest.clips.length > 0);
    setEditId(saved.edit_id);
    setReadyState((current) => ({
      ready_artifact_id: current?.ready_artifact_id ?? null,
      edit_id: saved.edit_id,
      audio_state_version: saved.audio_state_version,
    }));
    setDirty(false);
    setConflictVersion(undefined);
    setStatus('Edits saved');
    notify.current?.();
  }

  async function save(rebase = false) {
    let session: EditorRuntime | undefined;
    try {
      session = begin('Saving section edits…', true);
      if (!session || session.pending?.kind === 'mix') return false;
      await session.request({ type: 'setEditLocked', locked: true });
      const version = rebase ? session.conflictVersion : session.version;
      if (version === undefined) return false;
      const retrying = session.pending?.kind === 'save';
      const draft = session.pending ?? await prepareSave(session, version);
      const receipt = { operation: 'save_edit', requestKey: draft.body.request_key } as const;
      session.storage.trackReceipt(receipt);
      session.pending = draft;
      const current = session;
      function confirmRecovered(head: SectionEditorRead, saved: SavedSectionEdit) {
        confirmSave(current, draft, saved);
        if (head.edit_id === saved.edit_id) {
          current.version = head.audio_state_version;
          setReadyState(head);
          return true;
        }
        current.dirty = true;
        setDirty(true);
        updateConflict(current, head, `The earlier save was confirmed. Server version ${head.audio_state_version} is now current.`);
        return false;
      }
      if (retrying) {
        const head = await readReceipt(session, receipt);
        const earlier = head && getSectionReceipt(head, receipt);
        if (earlier?.edit_id && head) return confirmRecovered(head, earlier as SavedSectionEdit);
      }
      let saved: SavedSectionEdit;
      try {
        saved = await saveSectionEdit(projectId, sectionId, draft.body, session.scope);
        session.scope.assertCurrent();
      } catch (error) {
        session.scope.assertCurrent();
        if (isUnknownResult(error)) {
          const head = await readReceipt(session, receipt);
          const result = head && getSectionReceipt(head, receipt);
          if (!result?.edit_id || !head) throw new Error('The save has not been confirmed. Retry save to check the same request.');
          return confirmRecovered(head, result as SavedSectionEdit);
        }
        session.pending = undefined;
        session.storage.clearReceipt();
        if (responseDetail(error) === 'section_audio_stale_version') {
          const head = await readReceipt(session, receipt);
          if (head) {
            session.dirty = true;
            setDirty(true);
            updateConflict(session, head, `Another change reached the server. Version ${head.audio_state_version} is current.`);
            return false;
          }
        }
        throw error;
      }
      if (retrying) {
        const head = await readReceipt(session, receipt);
        if (!head) throw new Error('The save was acknowledged. Retry save to confirm the current server version.');
        return confirmRecovered(head, saved);
      }
      confirmSave(session, draft, saved);
      return true;
    } catch (error) {
      reportError(session, error);
      return false;
    } finally {
      if (session) await finish(session);
    }
  }

  async function renderMix() {
    let session: EditorRuntime | undefined;
    try {
      session = begin('Rendering saved mix…', true);
      if (!session || session.pending?.kind === 'save') return;
      await session.request({ type: 'setEditLocked', locked: true });
      if (session.dirty || session.conflictVersion !== undefined || !session.editId)
        throw new Error('Save the arrangement before rendering it.');
      const current = session;
      const draft = session.pending ?? { kind: 'mix', editId: session.editId, upload: {} };
      if (!draft.body) {
        try {
          const stageId = await session.storage.stage(draft.upload, async () => {
            const pcm = await current.request({ type: 'mixdown' });
            return encodePcm16Wav(pcm.channels, sectionSampleRate);
          });
          draft.body = {
            edit_id: draft.editId, stage_id: stageId,
            request_key: createAudioStudioIdempotencyKey('mix', projectId),
          };
        } catch (error) {
          if (draft.upload.reservation && (isUnknownResult(error) || responseDetail(error) === 'section_audio_stage_busy'))
            session.pending = draft;
          throw error;
        }
      }
      const receipt = { operation: 'publish_mix', requestKey: draft.body.request_key } as const;
      session.storage.trackReceipt(receipt);
      session.pending = draft;
      let result;
      try {
        result = await publishSectionMix(projectId, sectionId, draft.body, session.scope);
        session.scope.assertCurrent();
      } catch (error) {
        session.scope.assertCurrent();
        if (isUnknownResult(error)) {
          const head = await readReceipt(session, receipt);
          result = head && recoveredMix(getSectionReceipt(head, receipt));
          if (!result || !head) throw new Error('The render has not been confirmed. Retry render to check the same request.');
          if (head.edit_id !== draft.editId)
            updateConflict(session, head, `The rendered mix was saved. Server version ${head.audio_state_version} is now current.`);
        } else {
          session.pending = undefined;
          session.storage.clearReceipt();
          if (responseDetail(error) === 'section_audio_stale_edit') {
            const head = await readReceipt(session, receipt);
            if (head) {
              updateConflict(session, head, `The saved edit changed. Reload server version ${head.audio_state_version} before rendering.`);
              return;
            }
          }
          if (responseStatus(error) === 410) {
            draft.body = undefined;
            draft.upload.reservation = undefined;
            session.pending = draft;
          }
          throw error;
        }
      }
      session.pending = undefined;
      session.storage.clearReceipt();
      setMix(result);
      setStatus('Mix rendered');
      notify.current?.();
    } catch (error) {
      reportError(session, error);
    } finally {
      if (session) await finish(session);
    }
  }

  function applyReadyState(head: SectionReadyState) {
    const session = runtime.current;
    if (!session) return;
    session.scope.assertCurrent();
    if (head.edit_id !== session.editId) {
      updateConflict(session, head,
        `The saved edit changed. Review server version ${head.audio_state_version} before rendering.`);
    } else {
      session.version = head.audio_state_version;
      setReadyState(head);
    }
    notify.current?.();
  }

  return {
    host, ready, dirty, hasClips, editId, readyState, pending, conflictVersion, mix, status, error,
    applyReadyState, readyOptions: runtime.current?.scope ?? options,
    operation: recorder.starting ? 'Waiting for microphone permission…'
      : recorder.status === 'recording' ? 'Recording take…' : operation ?? (effectPending ? 'Applying audio effect…' : undefined),
    recording: recorder.status === 'recording', capturing, effectPending,
    recordingDurationMs: recorder.durationMs,
    addAudio, recordTake, stopRecording, save, renderMix,
    reload: () => setLoad((attempt) => attempt + 1),
  };
}
