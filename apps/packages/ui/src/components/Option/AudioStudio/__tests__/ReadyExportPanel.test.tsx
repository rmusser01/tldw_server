import React from 'react';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { MemoryRouter } from 'react-router-dom';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import type { AudioStudioArtifact, AudioStudioProject, SectionEditorRead } from '@/services/audio-studio';
import { useAudioStudioStore } from '@/store/audio-studio';
import { RenderExportPanel } from '../RenderExportPanel';
import { SpeechSections } from '../SpeechSections';
import { ArchivedAudioStudioProjects } from '../ArchivedAudioStudioProjects';
import { ProjectSidebar } from '../ProjectSidebar';
import { restoreAudioStudioIntents, saveAudioStudioIntent } from '../audioStudioAdmission';

const service = vi.hoisted(() => ({
  review: vi.fn(), queue: vi.fn(), read: vi.fn(), change: vi.fn(), ticket: vi.fn(), artifacts: vi.fn(),
  exact: vi.fn(), listJobs: vi.fn(), projects: vi.fn(),
}));
vi.mock('@/services/audio-studio', async (original) => ({
  ...await original<typeof import('@/services/audio-studio')>(),
  reviewReadyExport: service.review,
  queueReadyExport: service.queue,
  readSectionEditor: service.read,
  changeSectionReady: service.change,
  mintAudioStudioArtifactMediaTicket: service.ticket,
  listAudioStudioArtifacts: service.artifacts,
  listAudioStudioProjects: service.projects,
  listAudioStudioJobs: service.listJobs,
  getReadyExportJob: service.exact,
}));
const session = { ownerKey: 'ready-test', options: {} };
vi.mock('../AudioStudioSession', () => ({ useAudioStudioSession: () => session }));

const project: AudioStudioProject = {
  project_id: 'p', title: 'Radio hour', status: 'draft', workflow: 'narration',
  current_revision_id: 'r', ready_export_enabled: true, section_editing_enabled: false,
  sections: [
    { section_id: 'first', title: 'Opening', workflow: 'narration', order: 0 },
    { section_id: 'scratch', title: 'Scratch', workflow: 'narration', order: 1 },
  ],
  tracks: [], clips: [], settings: {},
};
const take: AudioStudioArtifact = {
  artifact_id: 'take', artifact_type: 'generated_audio', source_resource_kind: 'section',
  source_resource_id: 'first', source_revision_id: 'r', mime_type: 'audio/wav',
  size_bytes: 88, metadata: {}, created_at: '2026-12-10T00:00:00Z',
};
const mix: AudioStudioArtifact = {
  ...take, artifact_id: 'mix', artifact_type: 'section_audio_mix', source_revision_id: 'edit-1',
};
const head: SectionEditorRead = {
  audio_state_version: 3, edit_id: 'edit-1', ready_artifact_id: null,
  manifest: null, sources: {}, receipt: null,
};
const reviewFor = (omitted: string[], reviewId = 'review-one') => ({
  project_id: 'p', project_revision_id: 'r', review_id: reviewId,
  can_queue: omitted.includes('scratch') && !omitted.includes('first'),
  sections: [
    {
      section_id: 'first', title: 'Opening', included: !omitted.includes('first'), eligible: true,
      edit_id: 'edit-1', audio_state_version: 3, ready_artifact_id: 'mix',
      artifact_type: 'section_audio_mix', provenance: 'earlier_mix', source_revision_id: 'older-edit',
    },
    {
      section_id: 'scratch', title: 'Scratch', included: !omitted.includes('scratch'), eligible: false,
      edit_id: null, audio_state_version: 0, ready_artifact_id: null,
      artifact_type: null, provenance: null, source_revision_id: null,
    },
  ],
});

const mount = (component: React.ReactElement) => render(
  <QueryClientProvider client={new QueryClient({ defaultOptions: {
    queries: { retry: false },
  } })}>
    {component}
  </QueryClientProvider>,
);

beforeEach(() => {
  vi.resetAllMocks();
  sessionStorage.clear();
  useAudioStudioStore.getState().resetAudioStudio();
  useAudioStudioStore.getState().setProjects([project]);
  useAudioStudioStore.getState().setActiveProjectId('p');
  service.review.mockImplementation(async (_id, omitted) => reviewFor(omitted));
  service.queue.mockResolvedValue({ job_id: 'export', status: 'queued' });
  service.listJobs.mockResolvedValue([]);
  service.exact.mockResolvedValue({ job_id: 'export', status: 'queued', job_type: 'audio_studio_ready_export' });
  service.read.mockResolvedValue(head);
  service.artifacts.mockResolvedValue([]);
  service.ticket.mockResolvedValue({ ticket_url: 'https://audio.example/preview' });
  service.change.mockResolvedValue({ ...head, ready_artifact_id: 'take', audio_state_version: 4 });
});

async function openReview() {
  fireEvent.click(screen.getByRole('button', { name: 'Export Ready audio' }));
  return within(await screen.findByRole('region', { name: 'Review Ready export' }));
}

describe('Ready audio review', () => {
  it('lets the owner open archived projects while a Ready export is pending', () => {
    saveAudioStudioIntent(session.ownerKey, 'p', {
      kind: 'ready_export', job_id: 'export', first_submitted_at: Date.now(),
      body: { idempotency_key: 'retained-ready-key', review_id: 'review-one', omitted_section_ids: [] },
    });
    const showArchived = vi.fn();
    mount(<MemoryRouter><ProjectSidebar onShowArchive={showArchived} /></MemoryRouter>);
    const archives = screen.getByRole('button', { name: 'Archived projects' });
    expect(archives).toBeEnabled();
    fireEvent.click(archives);
    expect(showArchived).toHaveBeenCalledOnce();
  });

  it('reconciles a retained admission after its project is archived and the tab reloads', async () => {
    const retainedBody = { idempotency_key: 'retained-ready-key', review_id: 'review-one', omitted_section_ids: ['scratch'] };
    service.projects.mockResolvedValue([{ ...project, status: 'archived' }]);
    service.artifacts.mockResolvedValue([{ ...mix, artifact_id: 'archived-wav', artifact_type: 'ready_export_wav' }]);
    service.exact.mockResolvedValue({
      job_id: 'export', job_type: 'audio_studio_ready_export', status: 'completed',
      result: { artifact_id: 'archived-wav' },
    });
    saveAudioStudioIntent(session.ownerKey, 'p', {
      kind: 'ready_export', first_submitted_at: Date.now(), body: retainedBody,
    });
    useAudioStudioStore.getState().resetAudioStudio();
    restoreAudioStudioIntents(session.ownerKey);
    mount(<ArchivedAudioStudioProjects selectedId="p" onSelect={() => {}} onBack={() => {}} />);
    fireEvent.click(await screen.findByRole('button', { name: 'Retry Ready export admission' }));
    expect(await screen.findByText('Ready export · completed')).toBeInTheDocument();
    expect(service.queue).toHaveBeenCalledExactlyOnceWith('p', retainedBody, session.options);
    expect(service.exact).toHaveBeenCalledExactlyOnceWith('p', 'export', session.options);
    expect(service.listJobs).not.toHaveBeenCalled();
    await waitFor(() => expect(useAudioStudioStore.getState().jobIntents).toEqual({}));
    expect(screen.getByRole('button', { name: 'Download Ready export' })).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Export Ready audio' })).not.toBeInTheDocument();
  });

  it('includes every section in saved order until the user explicitly omits unfinished audio', async () => {
    mount(<RenderExportPanel />);
    const review = await openReview();
    expect(await review.findByRole('checkbox', { name: 'Include Scratch' })).toBeChecked();
    expect(review.getAllByRole('checkbox').map((row) => row.getAttribute('aria-label')))
      .toEqual(['Include Opening', 'Include Scratch']);
    expect(review.getByText(/earlier mix/i)).toBeInTheDocument();
    expect(review.getByRole('button', { name: 'Queue export' })).toBeDisabled();

    fireEvent.click(review.getByRole('checkbox', { name: 'Include Scratch' }));
    await waitFor(() => expect(review.getByRole('button', { name: 'Queue export' })).toBeEnabled());
    fireEvent.click(review.getByRole('button', { name: 'Queue export' }));
    await waitFor(() => expect(service.queue).toHaveBeenCalledExactlyOnceWith('p', {
      review_id: 'review-one', idempotency_key: expect.any(String), omitted_section_ids: ['scratch'],
    }, session.options));
  });

  it('refreshes a stale review and waits for another explicit confirmation', async () => {
    service.review.mockImplementation(async (_id, omitted) => reviewFor(omitted, 'refreshed-review'));
    service.review.mockImplementationOnce(async () => reviewFor([], 'initial-review'));
    service.review.mockImplementationOnce(async () => reviewFor(['scratch'], 'initial-review'));
    service.queue.mockRejectedValueOnce({ status: 409, details: { detail: 'ready_export_stale_review' } });
    mount(<RenderExportPanel />);
    const review = await openReview();
    fireEvent.click(await review.findByRole('checkbox', { name: 'Include Scratch' }));
    await waitFor(() => expect(review.getByRole('button', { name: 'Queue export' })).toBeEnabled());

    fireEvent.click(review.getByRole('button', { name: 'Queue export' }));
    expect(await screen.findByRole('alert')).toHaveTextContent(/review.*again/i);
    await waitFor(() => expect(service.review.mock.calls.length).toBeGreaterThanOrEqual(3));
    expect(service.queue).toHaveBeenCalledTimes(1);
    await waitFor(() => expect(review.getByRole('button', { name: 'Queue export' })).toBeEnabled());
    fireEvent.click(review.getByRole('button', { name: 'Queue export' }));
    await waitFor(() => expect(service.queue.mock.calls[1][1]).toMatchObject({ review_id: 'refreshed-review' }));
  });

  it('explains when the server rejects the export inputs before creating a job', async () => {
    service.queue.mockRejectedValueOnce({ status: 422, details: { detail: 'ready_export_payload_rejected' } });
    mount(<RenderExportPanel />);
    const review = await openReview();
    fireEvent.click(await review.findByRole('checkbox', { name: 'Include Scratch' }));
    await waitFor(() => expect(review.getByRole('button', { name: 'Queue export' })).toBeEnabled());
    fireEvent.click(review.getByRole('button', { name: 'Queue export' }));
    expect(await screen.findByRole('alert')).toHaveTextContent(/server rejected.*export inputs/i);
    expect(useAudioStudioStore.getState().jobIntents).toEqual({});
    expect(screen.queryByRole('button', { name: 'Retry Ready export admission' })).not.toBeInTheDocument();
  });

  it('labels and loads a previously exported WAV from the retained project artifacts', async () => {
    service.artifacts.mockResolvedValue([{ ...mix, artifact_id: 'export-wav', artifact_type: 'ready_export_wav' }]);
    mount(<RenderExportPanel />);
    expect(await screen.findByRole('button', { name: 'Download Ready export' })).toBeInTheDocument();
  });
});

describe('Ready choices on saved speech sections', () => {
  it('warns when the recorded text hash identifies an older take with incomplete voice provenance', async () => {
    mount(<SpeechSections savedProject={project} artifacts={[{
      ...take, metadata: { source_text_hash: 'a'.repeat(64) },
    }]} />);
    const row = within(screen.getByRole('region', { name: 'Opening' }));
    fireEvent.click(row.getByText('Ready audio', { exact: true }));
    const chooser = within(await row.findByRole('region', { name: 'Generated take for Ready' }));
    expect(chooser.getByText(/older generated take/i)).toBeInTheDocument();
  });

  it('previews an unverified generated take and explicitly uses it with a saved edit without opening an editor', async () => {
    mount(<SpeechSections savedProject={project} artifacts={[take, mix]} />);
    const row = within(screen.getByRole('region', { name: 'Opening' }));
    fireEvent.click(row.getByText('Ready audio', { exact: true }));
    const chooser = within(await row.findByRole('region', { name: 'Generated take for Ready' }));
    expect(chooser.getByText(/unedited audio/i)).toBeInTheDocument();
    expect(chooser.getByText(/provenance unavailable/i)).toBeInTheDocument();
    expect(chooser.getByRole('button', { name: 'Use generated take' })).toBeDisabled();
    fireEvent.click(chooser.getByRole('button', { name: 'Load audio preview' }));
    fireEvent.loadedMetadata(await chooser.findByLabelText('Audio take'));
    fireEvent.click(chooser.getByRole('button', { name: 'Use generated take' }));
    await waitFor(() => expect(service.change).toHaveBeenCalledExactlyOnceWith(
      'p', 'first', expect.objectContaining({ expected_audio_state_version: 3, artifact_id: 'take' }),
      expect.anything(),
    ));
    expect(await row.findByRole('button', { name: 'Clear Ready' })).toBeInTheDocument();
    expect(row.queryByTitle('AudioMass section editor')).not.toBeInTheDocument();
  });
});
