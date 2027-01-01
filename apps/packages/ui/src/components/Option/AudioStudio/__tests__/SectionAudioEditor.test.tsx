import React from 'react';
import { act, fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { afterEach, beforeEach, describe, expect, test, vi } from 'vitest';
import type { SectionEditorRead } from '@/services/audio-studio';
import { encodePcm16Wav } from '@/utils/encode-pcm-wav';
import { SectionAudioEditor } from '../SectionAudioEditor';
import type { SectionArrangement, SectionEditorCommand } from '../sectionEditorBridge';

const mocks = vi.hoisted(() => ({
  connect: vi.fn(),
  request: vi.fn(),
  close: vi.fn(),
  onDirty: vi.fn(),
  onEffectPending: vi.fn(),
  reserveRecording: vi.fn(),
  startRecording: vi.fn(),
  read: vi.fn(),
  fetch: vi.fn(),
  reserve: vi.fn(),
  upload: vi.fn(),
  save: vi.fn(),
  publish: vi.fn(),
  choose: vi.fn(),
  ticket: vi.fn(),
}));

vi.mock('../sectionEditorBridge', async (importOriginal) => ({
  ...(await importOriginal<typeof import('../sectionEditorBridge')>()),
  connectSectionEditor: mocks.connect,
}));
vi.mock('@/services/audio-studio', () => ({
  readSectionEditor: mocks.read,
  fetchSectionSourceWav: mocks.fetch,
  reserveSectionStage: mocks.reserve,
  uploadSectionStage: mocks.upload,
  saveSectionEdit: mocks.save,
  publishSectionMix: mocks.publish,
  changeSectionReady: mocks.choose,
  mintAudioStudioArtifactMediaTicket: mocks.ticket,
}));
vi.mock('@/hooks/useAudioRecorder', () => ({
  useAudioRecorder: () => {
    const [blob, setBlob] = React.useState<Blob | null>(null);
    return {
      status: 'idle', starting: false, blob, error: null,
      clearRecording: React.useCallback(() => setBlob(null), []),
      startRecording: async (options: unknown) => {
        const captured = await mocks.startRecording(options);
        if (captured) setBlob(captured);
      },
    };
  },
}));

const head: SectionEditorRead = {
  audio_state_version: 0, edit_id: null, manifest: null, sources: {},
  ready_artifact_id: null, receipt: null,
};
const take = {
  artifact_id: 'take-1', artifact_type: 'generated_audio',
  mime_type: 'audio/wav', created_at: '2026-12-10', metadata: {},
};
const replacement = { ...take, artifact_id: 'take-2' };
const wav = () => encodePcm16Wav([Float32Array.of(0, 0.5)], 48_000);
const mix = {
  artifact_id: 'mix-1', artifact_type: 'section_audio_mix',
  mime_type: 'audio/wav', source_revision_id: 'edit-1', created_at: '2026-12-10', metadata: {},
};
const stage = { stage_id: 'stage-1', status: 'uploaded' };
let arrangement: SectionArrangement;
let dirty: (changed: boolean) => void;
let effectPending: (pending: boolean) => void;
let duringLock: (() => void) | undefined;

const mount = (overrides: Partial<React.ComponentProps<typeof SectionAudioEditor>> = {}) => {
  const controller = new AbortController();
  const onClose = vi.fn();
  const result = render(<SectionAudioEditor
    frameUrl="/audiomass/v1/index.html"
    projectId="project-1"
    projectTitle="Radio hour"
    sectionId="chapter-1"
    sectionTitle="Introduction"
    takes={[take, replacement]}
    matchingTake={take}
    mixes={[]}
    ownerKey="owner-1"
    options={{ signal: controller.signal }}
    onClose={onClose}
    {...overrides}
  />);
  return { ...result, controller, onClose };
};
const click = (name: string) => fireEvent.click(screen.getByRole('button', { name }));
const changeFrame = () => act(() => {
  arrangement = { ...arrangement, master_gain: 0.5 };
  dirty(true);
});
const expectLoaded = () => waitFor(() => expect(mocks.onDirty).toHaveBeenCalledOnce());

beforeEach(() => {
  vi.resetAllMocks();
  sessionStorage.clear();
  duringLock = undefined;
  effectPending = () => {};
  mocks.read.mockResolvedValue(head);
  mocks.fetch.mockImplementation(async () => wav());
  mocks.reserve.mockResolvedValue(stage);
  mocks.save.mockImplementation(async (_projectId, _sectionId, body) => ({
    edit_id: 'edit-1', audio_state_version: 1, manifest: {
      ...body.manifest,
      clips: body.manifest.clips.map((clip: { source: { stage_id?: string } }) => clip.source.stage_id
        ? { ...clip, source: { artifact_id: 'saved-' + clip.source.stage_id } } : clip),
    },
  }));
  mocks.publish.mockResolvedValue(mix);
  mocks.ticket.mockResolvedValue({ ticket_url: 'https://studio.example/mix.wav' });
  mocks.connect.mockResolvedValue({
    onDirty: mocks.onDirty, onEffectPending: mocks.onEffectPending, request: mocks.request, close: mocks.close,
  });
  mocks.onDirty.mockImplementation((listener) => { dirty = listener; return () => {}; });
  mocks.onEffectPending.mockImplementation((listener) => { effectPending = listener; return () => {}; });
  mocks.reserveRecording.mockResolvedValue({ frames: 48 });
  mocks.request.mockImplementation(async (command: SectionEditorCommand) => {
    switch (command.type) {
      case 'setEditLocked': if (command.locked) duringLock?.(); return null;
      case 'loadSource': return { frames: 2 };
      case 'restore': arrangement = command.arrangement; return null;
      case 'addSource':
        dirty(true);
        return null;
      case 'readArrangement': return {
        arrangement, derivedSources: [], retainedSourceIds: arrangement.clips.map((clip) => clip.sourceId),
        selectedTrackId: arrangement.tracks[0]?.track_id ?? null,
      };
      case 'mixdown': return { frames: 2, channels: [new Float32Array(2), new Float32Array(2)] };
      case 'reserveRecording': return mocks.reserveRecording();
      default: return null;
    }
  });
});

afterEach(() => vi.unstubAllGlobals());

describe('section audio editor capture', () => {
  beforeEach(() => {
    vi.stubGlobal('navigator', { mediaDevices: { getUserMedia: vi.fn() } });
    vi.stubGlobal('MediaRecorder', class {});
  });

  test('does not start the microphone if the section cannot accept another clip', async () => {
    mocks.reserveRecording.mockRejectedValueOnce(new Error('A section supports up to 64 clips.'));
    mount();
    await expectLoaded();
    arrangement.clips = Array.from({ length: 64 }, (_, index) => ({
      ...arrangement.clips[0], clip_id: `clip-${index}`,
    }));
    click('Record take');
    expect(await screen.findByRole('alert')).toHaveTextContent(/64 clips/);
    expect(mocks.startRecording).not.toHaveBeenCalled();
  });

  test('attaches only the reserved frames when the recording decodes with padding', async () => {
    const samples = new Float32Array(60).fill(0.5, 0, 48).fill(0.75, 48);
    vi.stubGlobal('OfflineAudioContext', class {
      async decodeAudioData() {
        return { length: 60, numberOfChannels: 1, getChannelData: () => samples };
      }
    });
    const recorded = new Blob(['captured']);
    Object.defineProperty(recorded, 'arrayBuffer', { value: async () => new ArrayBuffer(8) });
    mocks.startRecording.mockResolvedValueOnce(recorded);
    mount();
    await expectLoaded();
    arrangement.clips[0].start_frame = 14_399_950;
    click('Record take');
    await waitFor(() => expect(mocks.request).toHaveBeenCalledWith(expect.objectContaining({
      type: 'loadSource', retainForDerivation: true, media: expect.objectContaining({ frames: 48 }),
    })));
    const { wav } = mocks.request.mock.calls.find(([command]) => command.type === 'loadSource' && command.retainForDerivation)![0];
    expect(new DataView(wav).getInt16(wav.byteLength - 2, true)).toBe(16_384);
  });
});

describe('section audio editor persistence', () => {
  test('keeps Ready mix A when rendering B and uses the Ready mutation version for the next save', async () => {
    const newer = { ...mix, artifact_id: 'mix-2', created_at: '2026-12-11' };
    mocks.publish.mockResolvedValueOnce(newer);
    mocks.choose.mockResolvedValue({
      edit_id: 'edit-1', ready_artifact_id: 'mix-1', audio_state_version: 2,
    });
    mount({ mixes: [mix], readyEnabled: true });
    await expectLoaded();
    click('Save edits');
    await screen.findByText('Edits saved');
    const latest = within(screen.getByRole('region', { name: 'Latest render' }));
    expect(latest.getByRole('button', { name: 'Mark Ready' })).toBeDisabled();
    fireEvent.click(latest.getByRole('button', { name: 'Load audio preview' }));
    fireEvent.loadedMetadata(await latest.findByLabelText('Audio mix-1'));
    fireEvent.click(latest.getByRole('button', { name: 'Mark Ready' }));
    await screen.findByText('Ready mix · mix-1');
    click('Render mix');
    await screen.findByText('Mix rendered');

    expect(within(screen.getByRole('region', { name: 'Latest render' })).getByRole('button', { name: 'Mark Ready' })).toBeDisabled();
    expect(screen.getByText('Ready mix · mix-1')).toBeInTheDocument();
    expect(mocks.choose).toHaveBeenCalledTimes(1);
    changeFrame();
    click('Save edits');
    await screen.findByText('Edits saved');
    expect(mocks.save.mock.calls[1][2].expected_audio_state_version).toBe(2);
  });

  test('seeds the matching take and saves arrangement edits without uploading bytes', async () => {
    mount();
    await expectLoaded();
    expect(arrangement.clips[0].source_out_frame).toBe(2);
    expect(mocks.fetch).toHaveBeenCalledWith('project-1', 'take-1', expect.anything());
    click('Save edits');
    await screen.findByText('Edits saved');
    expect(mocks.save.mock.calls[0][2].manifest.clips[0].source).toEqual({ artifact_id: 'take-1' });
    expect(mocks.upload).not.toHaveBeenCalled();
    click('Render mix');
    await screen.findByText('Mix rendered');
    expect(mocks.publish).toHaveBeenCalledWith(
      'project-1', 'chapter-1', expect.objectContaining({ edit_id: 'edit-1' }), expect.anything(),
    );
  });

  test('opens an empty arrangement without a matching take', async () => {
    mount({ matchingTake: undefined });
    await expectLoaded();
    expect(arrangement.clips).toEqual([]);
    expect(mocks.fetch).not.toHaveBeenCalled();
  });

  test('reopens the saved sources before considering a newly generated take', async () => {
    mocks.read.mockResolvedValue({
      ...head, audio_state_version: 1, edit_id: 'edit-1',
      manifest: {
        schema_version: 1, sample_rate_hz: 48_000, master_gain: 0.5,
        tracks: [{ track_id: 'track-1', label: 'Edited', gain: 1, pan: 0, muted: false, solo: false }],
        clips: [{
          clip_id: 'saved', track_id: 'track-1', source: { artifact_id: 'saved-audio' },
          source_in_frame: 0, source_out_frame: 2, start_frame: 1,
          gain: 1, muted: false, fade_in_frames: 0, fade_out_frames: 0,
        }],
        markers: [], crossfades: [],
      },
    });
    mount();
    await screen.findByText('Saved arrangement loaded');
    expect(mocks.fetch).toHaveBeenCalledExactlyOnceWith('project-1', 'saved-audio', expect.anything());
    expect(arrangement).toMatchObject({
      master_gain: 0.5, clips: [{ clip_id: 'saved', sourceId: 'saved-audio', start_frame: 1 }],
    });
  });

  test('reports an out-of-range replacement and keeps the existing draft', async () => {
    mount();
    await expectLoaded();
    mocks.request.mockImplementationOnce(async () => null)
      .mockImplementationOnce(async () => ({
        arrangement, derivedSources: [], retainedSourceIds: ['take-1'], selectedTrackId: 'track-1',
      }))
      .mockRejectedValueOnce(new Error('Replacement is shorter than the selected trim.'));
    click('Replace take');
    await screen.findByRole('alert');
    expect(screen.getByRole('alert')).toHaveTextContent('shorter than the selected trim');
    expect(arrangement.clips[0].source_out_frame).toBe(2);
  });

  test('freezes the section before taking the save snapshot', async () => {
    mount();
    await expectLoaded();
    duringLock = () => {
      arrangement = { ...arrangement, master_gain: 0.25 };
      dirty(true);
    };
    click('Save edits');
    await screen.findByText('Edits saved');
    expect(mocks.save.mock.calls[0][2].manifest.master_gain).toBe(0.25);
  });

  test('replays exactly the same save payload when an outcome is unknown', async () => {
    mocks.save.mockRejectedValueOnce(new Error('connection closed'));
    mount();
    await expectLoaded();
    click('Save edits');
    await screen.findByText(/save has not been confirmed/i);
    expect(JSON.stringify(Object.values(sessionStorage))).not.toContain('master_gain');
    mocks.read.mockResolvedValue({ ...head, edit_id: 'edit-1', audio_state_version: 1 });
    click('Retry save');
    await screen.findByText('Edits saved');
    expect(mocks.save.mock.calls[1][2]).toEqual(mocks.save.mock.calls[0][2]);
  });

  test('does not render a recovered save that another tab has superseded', async () => {
    mocks.save.mockImplementationOnce(async (_project, _section, body) => {
      mocks.read.mockResolvedValueOnce({
        ...head, edit_id: 'other-edit', audio_state_version: 2,
        receipt: {
          request_key: body.request_key, operation: 'save_edit',
          result: { manifest: body.manifest, edit_id: 'edit-1', audio_state_version: 1 },
        },
      });
      throw new Error('connection closed');
    });
    mount();
    await expectLoaded();
    click('Save edits');
    expect(await screen.findByRole('alert')).toHaveTextContent(/version 2/i);
    expect(screen.getByRole('button', { name: 'Render mix' })).toBeDisabled();
  });

  test('closes after recovering a save when another tab changed only Ready', async () => {
    mocks.save.mockImplementationOnce(async (_project, _section, body) => {
      mocks.read.mockResolvedValueOnce({
        ...head, edit_id: 'edit-1', ready_artifact_id: 'mix-1', audio_state_version: 2,
        receipt: {
          request_key: body.request_key, operation: 'save_edit',
          result: { manifest: body.manifest, edit_id: 'edit-1', audio_state_version: 1 },
        },
      });
      throw new Error('connection closed');
    });
    const { onClose } = mount();
    await expectLoaded();
    changeFrame();
    click('Close editor');
    click('Save and close');
    await waitFor(() => expect(onClose).toHaveBeenCalledOnce());
  });

  test('guards a clean editor from closing while an audio effect is running', async () => {
    const { onClose } = mount();
    await expectLoaded();
    act(() => effectPending(true));
    click('Close editor');
    const decision = await screen.findByRole('dialog');
    expect(within(decision).getByText('Leave section audio?')).toBeInTheDocument();
    expect(within(decision).getByRole('button', { name: 'Save and close' })).toBeDisabled();
    expect(onClose).not.toHaveBeenCalled();
    click('Keep editing');
    act(() => { dirty(true); effectPending(false); });
    expect(screen.getByRole('button', { name: 'Save edits' })).toBeEnabled();
  });

  test('checks the current head even when a replay itself succeeds', async () => {
    mocks.save.mockRejectedValueOnce(new Error('connection closed'));
    mount();
    await expectLoaded();
    mocks.read.mockRejectedValueOnce(new Error('receipt read dropped'));
    click('Save edits');
    await screen.findByText(/save has not been confirmed/i);
    mocks.read.mockResolvedValueOnce(head).mockResolvedValueOnce({
      ...head, edit_id: 'other-edit', audio_state_version: 2,
    });
    click('Retry save');
    expect(await screen.findByRole('alert')).toHaveTextContent('Server version 2 is now current');
    expect(screen.getByRole('button', { name: 'Render mix' })).toBeDisabled();
  });

  test('saves over an observed conflict only after an explicit choice', async () => {
    mocks.save.mockRejectedValueOnce({ status: 409, details: { detail: 'section_audio_stale_version' } });
    mount();
    await expectLoaded();
    mocks.read.mockResolvedValueOnce({ ...head, edit_id: 'other-edit', audio_state_version: 2 });
    changeFrame();
    click('Save edits');
    await screen.findByRole('button', { name: 'Save over version 2' });
    expect(mocks.save).toHaveBeenCalledOnce();
    click('Save over version 2');
    await screen.findByText('Edits saved');
    const [original, rebased] = mocks.save.mock.calls.map((args) => args[2]);
    expect(rebased).toMatchObject({ expected_audio_state_version: 2, manifest: original.manifest });
    expect(rebased.request_key).not.toBe(original.request_key);
  });

  test('recovers an uploaded stage without sending the WAV twice', async () => {
    mount({ matchingTake: undefined });
    await expectLoaded();
    const file = new File([wav()], 'first.wav', { type: 'audio/wav' });
    Object.defineProperty(file, 'arrayBuffer', { value: async () => wav() });
    mocks.request.mockImplementationOnce(async () => null)
      .mockImplementationOnce(async () => ({ frames: 2 }))
      .mockImplementationOnce(async (command: Extract<SectionEditorCommand, { type: 'addSource' }>) => {
        arrangement.clips.push({
          clip_id: 'clip-1', track_id: 'track-1', sourceId: command.sourceId,
          source_in_frame: 0, source_out_frame: 2, start_frame: 0,
          gain: 1, muted: false, fade_in_frames: 0, fade_out_frames: 0,
        });
        return null;
      });
    fireEvent.change(screen.getByLabelText('Import WAV file'), { target: { files: [file] } });
    await screen.findByText('Unsaved edits');
    mocks.reserve.mockResolvedValueOnce({ ...stage, status: 'reserved' });
    mocks.upload.mockRejectedValueOnce(new Error('upload acknowledgement dropped'));
    click('Save edits');
    expect(await screen.findByRole('alert')).toHaveTextContent('upload acknowledgement dropped');
    click('Save edits');
    await screen.findByText('Edits saved');
    expect(mocks.reserve.mock.calls[1][2]).toEqual(mocks.reserve.mock.calls[0][2]);
    expect(mocks.upload).toHaveBeenCalledOnce();
  });

  test('offers all dirty close choices and waits for the save acknowledgement', async () => {
    const { onClose } = mount();
    await expectLoaded();
    changeFrame();
    click('Close editor');
    expect(screen.getByRole('dialog')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Discard' })).toBeEnabled();
    expect(screen.getByRole('button', { name: 'Keep editing' })).toBeEnabled();
    let confirm!: (result: unknown) => void;
    mocks.save.mockImplementationOnce(() => new Promise((resolve) => { confirm = resolve; }));
    click('Save and close');
    await waitFor(() => expect(mocks.save).toHaveBeenCalledOnce());
    expect(screen.getByRole('button', { name: 'Keep editing' })).toBeDisabled();
    expect(onClose).not.toHaveBeenCalled();
    const body = mocks.save.mock.calls[0][2];
    await act(() => confirm({ edit_id: 'edit-1', audio_state_version: 1, manifest: body.manifest }));
    expect(onClose).toHaveBeenCalledOnce();
  });

  test('closes the frame and invalidates pending reads when the owner changes', async () => {
    let finish!: (bytes: ArrayBuffer) => void;
    mocks.fetch.mockImplementation(() => new Promise((resolve) => { finish = resolve; }));
    const { controller } = mount();
    await waitFor(() => expect(mocks.fetch).toHaveBeenCalledOnce());
    await act(() => {
      controller.abort();
      finish(wav());
    });
    expect(mocks.close).toHaveBeenCalledOnce();
    expect(mocks.request).not.toHaveBeenCalledWith(expect.objectContaining({ type: 'loadSource' }));
  });
});
