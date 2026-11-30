import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import { act, fireEvent, screen, waitFor } from '@testing-library/react';
import userEvent from '@testing-library/user-event';

import { renderWithProviders } from '@web/__tests__/testUtils/renderWithProviders';

const mocks = vi.hoisted(() => ({
  listResearchRuns: vi.fn(),
  createResearchRun: vi.fn(),
  getResearchRun: vi.fn(),
  pauseResearchRun: vi.fn(),
  resumeResearchRun: vi.fn(),
  cancelResearchRun: vi.fn(),
  approveResearchCheckpoint: vi.fn(),
  getResearchArtifact: vi.fn(),
  getResearchBundle: vi.fn(),
  subscribeResearchRunEvents: vi.fn(),
}));

// Mirrors the real module's pure WP-40 cadence helper (the real module cannot
// be importOriginal'd here because it evaluates the API base config).
const researchRunsRefetchIntervalMock = vi.hoisted(() => {
  const terminalStatuses = new Set(['completed', 'failed', 'cancelled']);
  return (runs: Array<{ status: string }> | undefined): number | false =>
    Array.isArray(runs) && runs.some((run) => !terminalStatuses.has(run.status))
      ? 5000
      : false;
});

vi.mock('@web/lib/api/researchRuns', () => ({
  hasActiveResearchRun: (runs: Array<{ status: string }> | undefined) =>
    researchRunsRefetchIntervalMock(runs) !== false,
  RESEARCH_RUNS_ACTIVE_REFETCH_INTERVAL_MS: 5000,
  researchRunsRefetchInterval: researchRunsRefetchIntervalMock,
  listResearchRuns: (...args: unknown[]) => mocks.listResearchRuns(...args),
  createResearchRun: (...args: unknown[]) => mocks.createResearchRun(...args),
  getResearchRun: (...args: unknown[]) => mocks.getResearchRun(...args),
  pauseResearchRun: (...args: unknown[]) => mocks.pauseResearchRun(...args),
  resumeResearchRun: (...args: unknown[]) => mocks.resumeResearchRun(...args),
  cancelResearchRun: (...args: unknown[]) => mocks.cancelResearchRun(...args),
  approveResearchCheckpoint: (...args: unknown[]) => mocks.approveResearchCheckpoint(...args),
  getResearchArtifact: (...args: unknown[]) => mocks.getResearchArtifact(...args),
  getResearchBundle: (...args: unknown[]) => mocks.getResearchBundle(...args),
  subscribeResearchRunEvents: (...args: unknown[]) => mocks.subscribeResearchRunEvents(...args),
}));

import ResearchRunsPage from '@web/pages/research';

function makeRun(overrides: Record<string, unknown> = {}) {
  return {
    id: 'rs_1',
    query: 'Investigate local evidence',
    status: 'running',
    phase: 'collecting',
    control_state: 'running',
    progress_percent: 35,
    progress_message: 'Planning research',
    active_job_id: '11',
    latest_checkpoint_id: 'chk_1',
    created_at: '2026-03-07T10:00:00Z',
    updated_at: '2026-03-07T10:05:00Z',
    completed_at: null,
    ...overrides,
  };
}

function makeSnapshot(overrides: Record<string, unknown> = {}) {
  return {
    run: makeRun(),
    latest_event_id: 5,
    checkpoint: {
      checkpoint_id: 'chk_1',
      checkpoint_type: 'plan_review',
      status: 'pending',
      proposed_payload: {
        query: 'Investigate local evidence',
        focus_areas: ['background', 'counterevidence'],
        constraints: ['Use cited sources'],
        open_questions: ['What changed most recently?'],
        stop_criteria: {
          min_cited_sections: 1,
          min_sources: 2,
        },
      },
      resolution: null,
    },
    artifacts: [
      {
        artifact_name: 'plan.json',
        artifact_version: 1,
        content_type: 'application/json',
        phase: 'drafting_plan',
        job_id: '11',
      },
    ],
    ...overrides,
  };
}

function makeTrustArtifacts(overrides: Record<string, unknown> = {}) {
  return [
    {
      artifact_name: 'verification_summary.json',
      artifact_version: 1,
      content_type: 'application/json',
      phase: 'synthesizing',
      job_id: '11',
    },
    {
      artifact_name: 'unsupported_claims.json',
      artifact_version: 1,
      content_type: 'application/json',
      phase: 'synthesizing',
      job_id: '11',
    },
    {
      artifact_name: 'contradictions.json',
      artifact_version: 1,
      content_type: 'application/json',
      phase: 'synthesizing',
      job_id: '11',
    },
    {
      artifact_name: 'source_trust.json',
      artifact_version: 1,
      content_type: 'application/json',
      phase: 'synthesizing',
      job_id: '11',
    },
  ].map((artifact) => ({ ...artifact, ...overrides }));
}

function makeTrustBundle(overrides: Record<string, unknown> = {}) {
  return {
    concise_answer: 'Final synthesized answer',
    report: '# Final report',
    verification_summary: {
      supported_claim_count: 2,
      unsupported_claim_count: 1,
      contradiction_count: 1,
      warnings: ['Needs corroboration'],
    },
    unsupported_claims: [
      {
        claim_id: 'clm_1',
        text: 'Unverified assertion',
        focus_area: 'background',
        reason: 'no_supporting_notes',
      },
    ],
    contradictions: [
      {
        note_id: 'note_1',
        text: 'Evidence contradicted by later note.',
        focus_area: 'counterevidence',
        source_id: 'src_2',
      },
    ],
    source_trust: [
      {
        source_id: 'src_1',
        title: 'Primary memo',
        provider: 'local_corpus',
        trust_tier: 'internal',
        snapshot_policy: 'full_artifact',
        trust_labels: ['local_corpus', 'internal'],
      },
    ],
    ...overrides,
  };
}

const TRUST_ARTIFACT_CONTENTS: Record<string, unknown> = {
  'verification_summary.json': {
    supported_claim_count: 2,
    unsupported_claim_count: 1,
    contradiction_count: 1,
    warnings: ['Needs corroboration'],
  },
  'unsupported_claims.json': {
    claims: [
      {
        claim_id: 'clm_1',
        text: 'Unverified assertion',
        focus_area: 'background',
        reason: 'no_supporting_notes',
      },
    ],
  },
  'contradictions.json': {
    contradictions: [
      {
        note_id: 'note_1',
        text: 'Evidence contradicted by later note.',
        focus_area: 'counterevidence',
        source_id: 'src_2',
      },
    ],
  },
  'source_trust.json': {
    sources: [
      {
        source_id: 'src_1',
        title: 'Primary memo',
        provider: 'local_corpus',
        trust_tier: 'internal',
        snapshot_policy: 'full_artifact',
        trust_labels: ['local_corpus', 'internal'],
      },
    ],
  },
};

describe('ResearchRunsPage', () => {
  let currentSnapshot: ReturnType<typeof makeSnapshot>;
  let streamHandlers: Map<string, (event: { event: string; id?: number; payload?: unknown }) => void>;

  function emitStreamEvent(sessionId: string, event: { event: string; id?: number; payload?: unknown }) {
    streamHandlers.get(sessionId)?.(event);
  }

  beforeEach(() => {
    vi.clearAllMocks();
    window.history.replaceState({}, '', '/research');
    currentSnapshot = makeSnapshot();
    streamHandlers = new Map();

    mocks.listResearchRuns.mockResolvedValue([
      makeRun(),
      makeRun({
        id: 'rs_0',
        query: 'Older run',
        latest_checkpoint_id: null,
        created_at: '2026-03-07T09:00:00Z',
        updated_at: '2026-03-07T09:05:00Z',
      }),
    ]);
    mocks.getResearchRun.mockImplementation(async (sessionId: string) => {
      if (sessionId === 'rs_new') {
        return makeRun({
          id: 'rs_new',
          query: 'Newly created run',
          latest_checkpoint_id: null,
        });
      }
      return makeRun({ id: sessionId });
    });
    mocks.createResearchRun.mockResolvedValue(
      makeRun({
        id: 'rs_new',
        query: 'Newly created run',
        latest_checkpoint_id: null,
      })
    );
    mocks.pauseResearchRun.mockResolvedValue(makeRun({ control_state: 'pause_requested' }));
    mocks.resumeResearchRun.mockResolvedValue(makeRun({ control_state: 'running' }));
    mocks.cancelResearchRun.mockResolvedValue(makeRun({ control_state: 'cancel_requested' }));
    mocks.approveResearchCheckpoint.mockResolvedValue(
      makeRun({
        phase: 'collecting',
        latest_checkpoint_id: null,
      })
    );
    mocks.getResearchArtifact.mockImplementation(async (_sessionId: string, artifactName: string) => ({
      artifact_name: artifactName,
      content_type: 'application/json',
      content:
        TRUST_ARTIFACT_CONTENTS[artifactName] ?? {
          artifact_summary: 'Loaded artifact body',
        },
    }));
    mocks.getResearchBundle.mockResolvedValue(makeTrustBundle());
    mocks.subscribeResearchRunEvents.mockImplementation((options: {
      sessionId: string;
      onEvent: (event: { event: string; id?: number; payload?: unknown }) => void;
    }) => {
      streamHandlers.set(options.sessionId, options.onEvent);
      if (options.sessionId === 'rs_1') {
        options.onEvent({
          event: 'snapshot',
          id: 5,
          payload: currentSnapshot,
        });
        options.onEvent({
          event: 'progress',
          id: 6,
          payload: {
            id: 'rs_1',
            progress_percent: 55,
            progress_message: 'Collecting sources',
          },
        });
      }
      if (options.sessionId === 'rs_new') {
        options.onEvent({
          event: 'snapshot',
          id: 7,
          payload: makeSnapshot({
            run: makeRun({
              id: 'rs_new',
              query: 'Newly created run',
              latest_checkpoint_id: null,
            }),
            checkpoint: null,
            artifacts: [],
          }),
        });
      }
      return () => {};
    });
  });

  function deferred<T>() {
    let resolve!: (value: T) => void;
    let reject!: (reason: Error) => void;
    const promise = new Promise<T>((accept, fail) => {
      resolve = accept;
      reject = fail;
    });
    return { promise, resolve, reject };
  }

  function mockCompletedSelections() {
    const runs = ['First', 'Second'].map((name) =>
      makeRun({
        id: name,
        query: name + ' question',
        status: 'completed',
        phase: 'completed',
        latest_checkpoint_id: null,
      })
    );
    mocks.listResearchRuns.mockResolvedValue(runs);
    mocks.getResearchRun.mockImplementation(async (id: string) =>
      runs.find((run) => run.id === id)
    );
    mocks.subscribeResearchRunEvents.mockImplementation(({ sessionId, onEvent }) => {
      onEvent({
        event: 'snapshot',
        id: 1,
        payload: makeSnapshot({
          run: runs.find((run) => run.id === sessionId),
          checkpoint: null,
          artifacts: [...makeSnapshot().artifacts, ...makeTrustArtifacts()],
        }),
      });
      return () => {};
    });
  }

  it.each(['Load bundle', 'Load plan.json', 'Load trust details'])(
    'keeps results with their selected run when %s finishes out of order',
    async (control) => {
      mockCompletedSelections();
      const first = deferred<string>();
      const summary = (id: string) =>
        id === 'First' ? first.promise : Promise.resolve('Selected second result');
      mocks.getResearchBundle.mockImplementation(async (id: string) => ({
        report: await summary(id),
      }));
      mocks.getResearchArtifact.mockImplementation(async (id: string) => ({
        content: await summary(id),
      }));
      const user = userEvent.setup();
      renderWithProviders(<ResearchRunsPage />);
      await user.click(await screen.findByRole('button', { name: control }));
      await user.click(screen.getByRole('button', { name: /Second question/ }));
      await user.click(await screen.findByRole('button', { name: control }));
      expect((await screen.findAllByText(/Selected second result/))[0]).toBeVisible();
      await act(async () => {
        first.resolve('Obsolete first result');
        await first.promise;
      });
      expect(screen.queryAllByText(/Obsolete first result/)).toHaveLength(0);
      expect(screen.getAllByText(/Selected second result/)[0]).toBeVisible();
    }
  );

  it.each(['Load bundle', 'Load plan.json'])(
    'reports %s failures only for the active run',
    async (control) => {
      mockCompletedSelections();
      const previous = deferred<unknown>();
      const read = control === 'Load bundle' ? mocks.getResearchBundle : mocks.getResearchArtifact;
      read
        .mockReturnValueOnce(previous.promise)
        .mockRejectedValueOnce(new Error('Selected read failed'));
      const user = userEvent.setup();
      renderWithProviders(<ResearchRunsPage />);
      await user.click(await screen.findByRole('button', { name: control }));
      await user.click(screen.getByRole('button', { name: /Second question/ }));
      await act(async () => {
        previous.reject(new Error('Unselected read failed'));
      });
      expect(screen.queryByText('Unselected read failed')).not.toBeInTheDocument();
      await user.click(await screen.findByRole('button', { name: control }));
      expect(await screen.findByText('Selected read failed')).toBeVisible();
    }
  );

  it('ignores an earlier request after selecting the same run again', async () => {
    mockCompletedSelections();
    const firstVisit = deferred<{ report: string }>();
    mocks.getResearchBundle
      .mockReturnValueOnce(firstVisit.promise)
      .mockResolvedValueOnce({ report: 'New visit result' });
    const user = userEvent.setup();
    renderWithProviders(<ResearchRunsPage />);
    await user.click(await screen.findByRole('button', { name: 'Load bundle' }));
    await user.click(screen.getByRole('button', { name: /Second question/ }));
    await user.click(screen.getByRole('button', { name: /First question/ }));
    await user.click(await screen.findByRole('button', { name: 'Load bundle' }));
    expect(await screen.findByText(/New visit result/)).toBeVisible();
    await act(async () => {
      firstVisit.resolve({ report: 'Previous visit result' });
      await firstVisit.promise;
    });
    expect(screen.queryByText(/Previous visit result/)).not.toBeInTheDocument();
    expect(screen.getByText(/New visit result/)).toBeVisible();
  });

  it('keeps a new trust request pending when a previous run fails', async () => {
    mockCompletedSelections();
    const old = deferred<unknown>();
    const active = deferred<unknown>();
    mocks.getResearchArtifact.mockImplementation((id: string) =>
      id === 'First' ? old.promise : active.promise
    );
    const user = userEvent.setup();
    renderWithProviders(<ResearchRunsPage />);
    await user.click(await screen.findByRole('button', { name: 'Load trust details' }));
    await user.click(screen.getByRole('button', { name: /Second question/ }));
    await user.click(await screen.findByRole('button', { name: 'Load trust details' }));
    await act(async () => {
      old.reject(new Error('First trust failed'));
    });
    expect(screen.queryByText(/First trust failed/)).not.toBeInTheDocument();
    expect(screen.getByRole('button', { name: /loading trust details/i })).toBeDisabled();
    await act(async () => {
      active.reject(new Error('Second trust failed'));
    });
    expect(await screen.findByText(/Second trust failed/)).toBeVisible();
    expect(screen.getByRole('button', { name: 'Load trust details' })).toBeEnabled();
  });

  it('starts once on repeated submit and permits a deliberate retry after failure', async () => {
    const pending = deferred<ReturnType<typeof makeRun>>();
    mocks.createResearchRun.mockReturnValueOnce(pending.promise);
    const user = userEvent.setup();
    renderWithProviders(<ResearchRunsPage />);
    const input = await screen.findByLabelText('Research question');
    await user.type(input, 'Compare the evidence');
    const form = screen.getByRole('button', { name: 'Start run' }).closest('form')!;
    act(() => {
      fireEvent.submit(form);
      fireEvent.submit(form);
    });
    expect(mocks.createResearchRun).toHaveBeenCalledTimes(1);
    expect(screen.getByRole('button', { name: /starting run/i })).toBeDisabled();
    await act(async () => {
      pending.reject(new Error('Launch unavailable'));
    });
    expect(input).toHaveValue('Compare the evidence');
    await user.click(screen.getByRole('button', { name: 'Start run' }));
    expect(mocks.createResearchRun).toHaveBeenCalledTimes(2);
    expect(
      await screen.findByRole('heading', { name: 'Selected run: Compare the evidence' })
    ).toBeVisible();
    expect(input).toHaveValue('');
    await user.type(input, 'Another question');
    await user.click(screen.getByRole('button', { name: 'Start run' }));
    expect(mocks.createResearchRun).toHaveBeenCalledTimes(3);
  });

  it('uses the requested id and exact match when a deep link is outside the recent page', async () => {
    window.history.replaceState({}, '', '/research?run=off-page');
    const recent = Array.from({ length: 25 }, (_, i) =>
      makeRun({ id: 'recent-' + i, query: 'Recent question ' + i })
    );
    const match = deferred<ReturnType<typeof makeRun>[]>();
    mocks.listResearchRuns.mockImplementation((_limit?: number, id?: string) =>
      id ? match.promise : Promise.resolve(recent)
    );
    mocks.getResearchRun.mockResolvedValue({
      id: 'off-page',
      phase: 'completed',
      status: 'completed',
      control_state: 'running',
    });
    renderWithProviders(<ResearchRunsPage />);
    await waitFor(() => expect(mocks.getResearchRun).toHaveBeenCalledWith('off-page'));
    expect(screen.getByRole('heading', { name: 'Selected run: off-page' })).toBeVisible();
    await waitFor(() => expect(mocks.listResearchRuns).toHaveBeenCalledWith(1, 'off-page'));
    await act(async () => {
      match.resolve([recent[0], makeRun({ id: 'off-page', query: 'Older question' })]);
    });
    expect(
      await screen.findByRole('heading', { name: 'Selected run: Older question' })
    ).toBeVisible();
    expect(
      screen.queryByRole('heading', { name: /^Selected run: Recent question/ })
    ).not.toBeInTheDocument();
  });

  it('retries an off-page title when the exact lookup fails', async () => {
    window.history.replaceState({}, '', '/research?run=off-page');
    const recent = makeRun({ id: 'recent', query: 'Newer question' });
    const old = makeRun({ id: 'off-page', query: 'Older question' });
    const lookup = vi
      .fn()
      .mockRejectedValueOnce(new Error('Temporary failure'))
      .mockResolvedValueOnce([old]);
    mocks.listResearchRuns.mockImplementation((_limit?: number, id?: string) =>
      id ? lookup() : Promise.resolve([recent])
    );
    mocks.getResearchRun.mockResolvedValue({
      id: old.id,
      status: 'completed',
      phase: 'completed',
      control_state: 'running',
    });
    const user = userEvent.setup();
    renderWithProviders(<ResearchRunsPage />);
    await waitFor(() => expect(lookup).toHaveBeenCalledTimes(1));
    expect(screen.getByRole('heading', { name: 'Selected run: off-page' })).toBeVisible();
    await user.click(screen.getByRole('button', { name: 'Refresh selected run' }));
    expect(
      await screen.findByRole('heading', { name: 'Selected run: Older question' })
    ).toBeVisible();
    expect(lookup).toHaveBeenCalledTimes(2);
  });

  it('retains an unavailable linked id and recovers through Refresh selected run', async () => {
    window.history.replaceState({}, '', '/research?run=off-page');
    const recent = makeRun({ id: 'recent', query: 'Unrelated recent question' });
    const matched = makeRun({ id: 'off-page', query: 'Recovered question' });
    mocks.listResearchRuns.mockImplementation(async (_limit?: number, id?: string) =>
      id ? [matched] : [recent]
    );
    mocks.getResearchRun
      .mockRejectedValueOnce(new Error('Forbidden'))
      .mockResolvedValue({
        id: 'off-page',
        status: 'completed',
        phase: 'completed',
        control_state: 'running',
      });
    const user = userEvent.setup();
    renderWithProviders(<ResearchRunsPage />);
    await waitFor(() => expect(mocks.getResearchRun).toHaveBeenCalledTimes(1));
    expect(await screen.findByRole('heading', { name: 'Selected run: off-page' })).toBeVisible();
    expect(await screen.findByRole('alert')).toHaveTextContent('Unable to load this research run.');
    expect(mocks.listResearchRuns).not.toHaveBeenCalledWith(1, 'off-page');
    await user.click(screen.getByRole('button', { name: 'Refresh selected run' }));
    expect(
      await screen.findByRole('heading', { name: 'Selected run: Recovered question' })
    ).toBeVisible();
  });

  it('shows research-run loading failure and recovers with one manual retry', async () => {
    mocks.listResearchRuns.mockRejectedValueOnce(new Error('Controlled list outage'));
    const user = userEvent.setup();
    renderWithProviders(<ResearchRunsPage />);

    expect(await screen.findByRole('alert')).toHaveTextContent('Unable to load research runs.');
    expect(screen.queryByText('No research runs yet.')).not.toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Retry loading runs' }));
    expect(await screen.findByText('Investigate local evidence')).toBeInTheDocument();
    expect(screen.queryByRole('alert')).not.toBeInTheDocument();
    expect(mocks.listResearchRuns).toHaveBeenCalledTimes(2);
  });

  it('retains saved runs when a list refresh fails', async () => {
    const { queryClient } = renderWithProviders(<ResearchRunsPage />);
    expect(await screen.findByText('Older run')).toBeInTheDocument();
    mocks.listResearchRuns.mockRejectedValue(new Error('Controlled refresh outage'));

    await act(async () => {
      await queryClient.refetchQueries({ queryKey: ['research-runs'], exact: true });
    });

    expect(await screen.findByRole('alert')).toHaveTextContent('Unable to load research runs.');
    expect(screen.getByText('Older run')).toBeInTheDocument();
    expect(screen.queryByText('No research runs yet.')).not.toBeInTheDocument();
  });

  it('renders run history and applies live snapshot updates for the selected run', async () => {
    renderWithProviders(<ResearchRunsPage />);

    expect(await screen.findByText('Investigate local evidence')).toBeInTheDocument();
    expect(await screen.findByText('Collecting sources')).toBeInTheDocument();
    expect(screen.getByText('plan_review')).toBeInTheDocument();
    expect(mocks.subscribeResearchRunEvents).toHaveBeenCalledWith(
      expect.objectContaining({
        sessionId: 'rs_1',
        afterId: 0,
      })
    );
  });

  it('creates a run and selects the new session', async () => {
    const user = userEvent.setup();

    renderWithProviders(<ResearchRunsPage />);

    await screen.findByText('Investigate local evidence');
    await user.type(screen.getByLabelText('Research question'), 'Newly created run');
    await user.click(screen.getByRole('button', { name: 'Start run' }));

    await waitFor(() => {
      expect(mocks.createResearchRun).toHaveBeenCalledWith({
        query: 'Newly created run',
        source_policy: 'balanced',
        autonomy_mode: 'checkpointed',
      });
    });
    expect(await screen.findByText('Selected run: Newly created run')).toBeInTheDocument();
  });

  it('shows a back-to-chat link only for runs with linked chat context', async () => {
    mocks.getResearchRun.mockResolvedValue(
      makeRun({
        id: 'rs_1',
        chat_id: 'chat_123',
      })
    );

    renderWithProviders(<ResearchRunsPage />);

    const link = await screen.findByRole('link', { name: 'Back to Chat' });
    expect(link).toHaveAttribute(
      'href',
      '/chat?settingsServerChatId=chat_123&researchReturnRunId=rs_1'
    );
  });

  it('does not show a back-to-chat link for unlinked runs', async () => {
    mocks.getResearchRun.mockResolvedValue(
      makeRun({
        id: 'rs_1',
        chat_id: null,
      })
    );

    renderWithProviders(<ResearchRunsPage />);

    await screen.findByText('Selected run: Investigate local evidence');
    expect(screen.queryByRole('link', { name: 'Back to Chat' })).not.toBeInTheDocument();
  });

  it('preserves Research Workspace source context after manual run creation', async () => {
    const user = userEvent.setup();
    const params = new URLSearchParams({
      query: 'Verify matrix gaps',
      source_policy: 'local_first',
      autonomy_mode: 'checkpointed',
      from: 'research-workspace',
      source_workspace_id: 'workspace-literature',
      source_artifact_id: 'artifact-gap',
      source_artifact_template: 'corpus_gap_finder',
      source_artifact_title: 'Corpus Gap Finder',
    });
    window.history.replaceState({}, '', `/research?${params.toString()}`);

    renderWithProviders(<ResearchRunsPage />);

    expect(await screen.findByDisplayValue('Verify matrix gaps')).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Start run' }));

    await waitFor(() => {
      expect(mocks.createResearchRun).toHaveBeenCalledWith({
        query: 'Verify matrix gaps',
        source_policy: 'local_first',
        autonomy_mode: 'checkpointed',
      });
    });
    await waitFor(() => {
      expect(window.location.search).toContain('run=rs_new');
      expect(window.location.search).toContain('from=research-workspace');
      expect(window.location.search).toContain('source_workspace_id=workspace-literature');
      expect(window.location.search).toContain('source_artifact_id=artifact-gap');
      expect(window.location.search).toContain('source_artifact_template=corpus_gap_finder');
      expect(window.location.search).not.toContain('query=');
    });

    const returnLink = await screen.findByRole('link', {
      name: 'Back to Research Workspace',
    });
    expect(returnLink).toHaveAttribute(
      'href',
      '/research-workspace?source_workspace_id=workspace-literature&source_artifact_id=artifact-gap&source_artifact_template=corpus_gap_finder&source_artifact_title=Corpus+Gap+Finder&research_run_id=rs_new'
    );
    expect(screen.getByText('Source artifact: Corpus Gap Finder')).toBeInTheDocument();
  });

  it('prefills the research question from launch query params', async () => {
    window.history.replaceState(
      {},
      '',
      '/research?query=Trace%20the%20policy%20timeline&source_policy=local_first'
    );

    renderWithProviders(<ResearchRunsPage />);

    expect(await screen.findByDisplayValue('Trace the policy timeline')).toBeInTheDocument();
    expect(mocks.createResearchRun).not.toHaveBeenCalled();
  });

  it('carries launch follow-up context into manual run creation', async () => {
    const user = userEvent.setup();
    const followUp = {
      question: 'Verify the peer coaching retention hypothesis.',
      background: {
        question: 'Verify the peer coaching retention hypothesis.',
        outline: [{ title: 'Hypothesis 1', focus_area: 'hypothesis_1' }],
        key_claims: [
          {
            claim_id: 'artifact-hypotheses:finding-1',
            text: 'Evidence-supported finding: Paper A reports higher completion.'
          }
        ],
        unresolved_questions: [
          'Which parts of the hypothesis are evidence-supported versus proposed work?'
        ],
        verification_summary: {
          supported_claim_count: 1,
          unsupported_claim_count: 1
        },
        source_trust_summary: {
          high_trust_count: 2,
          low_trust_count: 1
        }
      }
    };
    const params = new URLSearchParams({
      query: 'Verify the peer coaching retention hypothesis.',
      source_policy: 'local_first',
      autonomy_mode: 'checkpointed',
      follow_up: JSON.stringify(followUp),
      from: 'research-workspace'
    });
    window.history.replaceState({}, '', `/research?${params.toString()}`);

    renderWithProviders(<ResearchRunsPage />);

    expect(
      await screen.findByDisplayValue('Verify the peer coaching retention hypothesis.')
    ).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Start run' }));

    await waitFor(() => {
      expect(mocks.createResearchRun).toHaveBeenCalledWith({
        query: 'Verify the peer coaching retention hypothesis.',
        source_policy: 'local_first',
        autonomy_mode: 'checkpointed',
        follow_up: followUp,
      });
    });
  });

  it('keeps launch follow-up background question aligned when the query is edited', async () => {
    const user = userEvent.setup();
    const followUp = {
      question: 'Verify the peer coaching retention hypothesis.',
      background: {
        question: 'Verify the peer coaching retention hypothesis.',
        outline: [{ title: 'Hypothesis 1', focus_area: 'hypothesis_1' }],
        key_claims: [
          {
            claim_id: 'artifact-hypotheses:finding-1',
            text: 'Evidence-supported finding: Paper A reports higher completion.'
          }
        ],
        unresolved_questions: [
          'Which parts of the hypothesis are evidence-supported versus proposed work?'
        ],
        verification_summary: {
          supported_claim_count: 1,
          unsupported_claim_count: 1
        },
        source_trust_summary: {
          high_trust_count: 2,
          low_trust_count: 1
        }
      }
    };
    const params = new URLSearchParams({
      query: 'Verify the peer coaching retention hypothesis.',
      source_policy: 'local_first',
      autonomy_mode: 'checkpointed',
      follow_up: JSON.stringify(followUp),
      from: 'research-workspace'
    });
    window.history.replaceState({}, '', `/research?${params.toString()}`);

    renderWithProviders(<ResearchRunsPage />);

    const questionField = await screen.findByLabelText('Research question');
    await user.clear(questionField);
    await user.type(questionField, 'Refined peer coaching retention question.');
    await user.click(screen.getByRole('button', { name: 'Start run' }));

    await waitFor(() => {
      expect(mocks.createResearchRun).toHaveBeenCalledWith({
        query: 'Refined peer coaching retention question.',
        source_policy: 'local_first',
        autonomy_mode: 'checkpointed',
        follow_up: {
          ...followUp,
          question: 'Refined peer coaching retention question.',
          background: {
            ...followUp.background,
            question: 'Refined peer coaching retention question.',
          },
        },
      });
    });
  });

  it('bounds unresolved question entries parsed from launch follow-up context', async () => {
    const user = userEvent.setup();
    const oversizedQuestion = 'x'.repeat(2200);
    const followUp = {
      question: 'Verify bounded unresolved questions.',
      background: {
        question: 'Verify bounded unresolved questions.',
        outline: [{ title: 'Hypothesis 1', focus_area: 'hypothesis_1' }],
        key_claims: [
          {
            claim_id: 'artifact-hypotheses:finding-1',
            text: 'Evidence-supported finding: Paper A reports higher completion.'
          }
        ],
        unresolved_questions: [
          oversizedQuestion,
          'Which claims still need a primary source?',
          oversizedQuestion
        ],
        verification_summary: {
          supported_claim_count: 1,
          unsupported_claim_count: 1
        },
        source_trust_summary: {
          high_trust_count: 2,
          low_trust_count: 1
        }
      }
    };
    const params = new URLSearchParams({
      query: 'Verify bounded unresolved questions.',
      source_policy: 'local_first',
      autonomy_mode: 'checkpointed',
      follow_up: JSON.stringify(followUp),
      from: 'research-workspace'
    });
    window.history.replaceState({}, '', `/research?${params.toString()}`);

    renderWithProviders(<ResearchRunsPage />);

    expect(
      await screen.findByDisplayValue('Verify bounded unresolved questions.')
    ).toBeInTheDocument();
    await user.click(screen.getByRole('button', { name: 'Start run' }));

    await waitFor(() => {
      expect(mocks.createResearchRun).toHaveBeenCalledWith(
        expect.objectContaining({
          follow_up: expect.objectContaining({
            background: expect.objectContaining({
              unresolved_questions: [
                'x'.repeat(1800),
                'Which claims still need a primary source?',
              ],
            }),
          }),
        })
      );
    });
  });

  it('auto-creates a run from launch params when autorun is enabled', async () => {
    mocks.createResearchRun.mockResolvedValue(
      makeRun({
        id: 'rs_launch',
        query: 'Trace the policy timeline',
        latest_checkpoint_id: null,
      })
    );
    window.history.replaceState(
      {},
      '',
      '/research?query=Trace%20the%20policy%20timeline&source_policy=local_first&autonomy_mode=autonomous&autorun=1&from=chat&chat_id=chat_123'
    );

    renderWithProviders(<ResearchRunsPage />);

    await waitFor(() => {
      expect(mocks.createResearchRun).toHaveBeenCalledWith({
        query: 'Trace the policy timeline',
        source_policy: 'local_first',
        autonomy_mode: 'autonomous',
        chat_handoff: {
          chat_id: 'chat_123',
        },
      });
    });
    await waitFor(() => {
      expect(window.location.search).not.toContain('autorun=1');
      expect(window.location.search).not.toContain('query=');
      expect(window.location.search).not.toContain('chat_id=');
    });
  });

  it('submits an edited plan_review checkpoint patch', async () => {
    const user = userEvent.setup();

    renderWithProviders(<ResearchRunsPage />);

    await screen.findByText('Investigate local evidence');
    const focusAreasField = await screen.findByLabelText('Focus areas');
    await user.clear(focusAreasField);
    await user.type(focusAreasField, 'background{enter}counterevidence{enter}primary sources');
    await user.clear(screen.getByLabelText('Minimum sources'));
    await user.type(screen.getByLabelText('Minimum sources'), '3');
    await user.click(screen.getByRole('button', { name: 'Approve checkpoint' }));

    await waitFor(() => {
      expect(mocks.approveResearchCheckpoint).toHaveBeenCalledWith('rs_1', 'chk_1', {
        focus_areas: ['background', 'counterevidence', 'primary sources'],
        constraints: ['Use cited sources'],
        open_questions: ['What changed most recently?'],
        stop_criteria: {
          min_cited_sections: 1,
          min_sources: 3,
        },
      });
    });
  });

  it('submits a sources_review patch with curation and recollection directives', async () => {
    const user = userEvent.setup();
    currentSnapshot = makeSnapshot({
      checkpoint: {
        checkpoint_id: 'chk_sources',
        checkpoint_type: 'sources_review',
        status: 'pending',
        proposed_payload: {
          query: 'Investigate local evidence',
          focus_areas: ['background'],
          source_inventory: [
            { source_id: 'src_1', title: 'Primary memo', provider: 'local_corpus', focus_area: 'background' },
            { source_id: 'src_2', title: 'Counter note', provider: 'kagi', focus_area: 'background' },
          ],
          collection_summary: { source_count: 2 },
        },
        resolution: null,
      },
    });
    mocks.approveResearchCheckpoint.mockResolvedValue(
      makeRun({
        phase: 'collecting',
        latest_checkpoint_id: null,
      })
    );

    renderWithProviders(<ResearchRunsPage />);

    await screen.findByText('Investigate local evidence');
    await user.click(await screen.findByRole('button', { name: 'Pin Primary memo' }));
    await user.click(screen.getByRole('button', { name: 'Drop Counter note' }));
    await user.click(screen.getByRole('button', { name: 'Prioritize Primary memo' }));
    await user.click(screen.getByLabelText('Recollect sources'));
    await user.click(screen.getByLabelText('Need more primary sources'));
    await user.click(screen.getByLabelText('Need more contradictions'));
    await user.type(screen.getByLabelText('Recollection guidance'), 'Look for newer contradictory primary sources.');
    await user.click(screen.getByRole('button', { name: 'Approve checkpoint' }));

    await waitFor(() => {
      expect(mocks.approveResearchCheckpoint).toHaveBeenCalledWith('rs_1', 'chk_sources', {
        pinned_source_ids: ['src_1'],
        dropped_source_ids: ['src_2'],
        prioritized_source_ids: ['src_1'],
        recollect: {
          enabled: true,
          need_primary_sources: true,
          need_contradictions: true,
          guidance: 'Look for newer contradictory primary sources.',
        },
      });
    });
  });

  it('blocks invalid sources_review edits and submits an edited outline_review patch', async () => {
    const user = userEvent.setup();
    mocks.subscribeResearchRunEvents.mockImplementation(({ sessionId, onEvent }) => {
      streamHandlers.set(sessionId, onEvent);
      return () => {};
    });
    currentSnapshot = makeSnapshot({
      checkpoint: {
        checkpoint_id: 'chk_outline',
        checkpoint_type: 'outline_review',
        status: 'pending',
        proposed_payload: {
          outline: {
            sections: [
              { title: 'Background', focus_area: 'background' },
              { title: 'Counterevidence', focus_area: 'counterevidence' },
            ],
          },
          focus_areas: ['background', 'counterevidence'],
        },
        resolution: null,
      },
    });

    renderWithProviders(<ResearchRunsPage />);

    await screen.findByText('Investigate local evidence');
    // The run list can render before the stream delivers the editable checkpoint.
    await waitFor(() => expect(streamHandlers.has('rs_1')).toBe(true));
    expect(screen.queryByLabelText('Section title 1')).not.toBeInTheDocument();
    await act(async () => {
      emitStreamEvent('rs_1', { event: 'snapshot', id: 5, payload: currentSnapshot });
    });
    await user.clear(await screen.findByLabelText('Section title 1'));
    await user.click(screen.getByRole('button', { name: 'Approve checkpoint' }));

    expect(screen.getByText('Every outline section needs a title and focus area.')).toBeInTheDocument();
    expect(screen.getByRole('button', { name: 'Approve checkpoint' })).toBeDisabled();

    await user.type(screen.getByLabelText('Section title 1'), 'Background context');
    await user.click(screen.getByRole('button', { name: 'Move section down: background' }));
    await user.click(screen.getByRole('button', { name: 'Approve checkpoint' }));

    await waitFor(() => {
      expect(mocks.approveResearchCheckpoint).toHaveBeenCalledWith('rs_1', 'chk_outline', {
        sections: [
          { title: 'Counterevidence', focus_area: 'counterevidence' },
          { title: 'Background context', focus_area: 'background' },
        ],
      });
    });
  });

  it('shows a trust empty state before synthesis', async () => {
    renderWithProviders(<ResearchRunsPage />);

    await screen.findByText('Investigate local evidence');

    expect(screen.getByText('Research Trust')).toBeInTheDocument();
    expect(screen.getByText('Trust signals will appear after synthesis')).toBeInTheDocument();
  });

  it('renders trust details from a loaded bundle', async () => {
    const user = userEvent.setup();

    mocks.getResearchRun.mockResolvedValue(
      makeRun({
        id: 'rs_1',
        status: 'completed',
        phase: 'completed',
        progress_message: 'Completed',
        latest_checkpoint_id: null,
        completed_at: '2026-03-07T10:10:00Z',
      })
    );
    mocks.getResearchBundle.mockResolvedValue(makeTrustBundle());

    renderWithProviders(<ResearchRunsPage />);

    await screen.findByText('Investigate local evidence');
    await user.click(screen.getByRole('button', { name: 'Load bundle' }));

    expect(await screen.findByText('Supported claims: 2')).toBeInTheDocument();
    expect(screen.getByText('Unsupported claims: 1')).toBeInTheDocument();
    expect(screen.getByText('Contradictions: 1')).toBeInTheDocument();
    expect(screen.getByText('Needs corroboration')).toBeInTheDocument();
    expect(screen.getByText('Unverified assertion')).toBeInTheDocument();
    expect(screen.getByText('Primary memo')).toBeInTheDocument();
    expect(
      screen.getByText(/local_corpus\s+·\s+internal\s+·\s+full_artifact/i),
    ).toBeInTheDocument();
  });

  it('lazy-loads trust artifacts when they are available but no bundle is loaded', async () => {
    const user = userEvent.setup();
    mocks.getResearchRun.mockResolvedValue(
      makeRun({
        id: 'rs_1',
        status: 'waiting_human',
        phase: 'awaiting_outline_review',
        latest_checkpoint_id: null,
      })
    );
    currentSnapshot = makeSnapshot({
      checkpoint: null,
      run: makeRun({
        phase: 'awaiting_outline_review',
        status: 'waiting_human',
        latest_checkpoint_id: null,
      }),
      artifacts: makeTrustArtifacts(),
    });

    renderWithProviders(<ResearchRunsPage />);

    await screen.findByText('Investigate local evidence');
    await user.click(await screen.findByRole('button', { name: 'Load trust details' }));

    await waitFor(() => {
      expect(mocks.getResearchArtifact).toHaveBeenCalledWith('rs_1', 'verification_summary.json');
      expect(mocks.getResearchArtifact).toHaveBeenCalledWith('rs_1', 'unsupported_claims.json');
      expect(mocks.getResearchArtifact).toHaveBeenCalledWith('rs_1', 'contradictions.json');
      expect(mocks.getResearchArtifact).toHaveBeenCalledWith('rs_1', 'source_trust.json');
    });
  });

  it('reuses trust artifacts that were already loaded through the raw artifact viewer', async () => {
    const user = userEvent.setup();
    mocks.getResearchRun.mockResolvedValue(
      makeRun({
        id: 'rs_1',
        status: 'waiting_human',
        phase: 'awaiting_outline_review',
        latest_checkpoint_id: null,
      })
    );
    currentSnapshot = makeSnapshot({
      checkpoint: null,
      run: makeRun({
        phase: 'awaiting_outline_review',
        status: 'waiting_human',
        latest_checkpoint_id: null,
      }),
      artifacts: makeTrustArtifacts(),
    });

    renderWithProviders(<ResearchRunsPage />);

    await screen.findByText('Investigate local evidence');
    await user.click(await screen.findByRole('button', { name: 'Load verification_summary.json' }));
    await user.click(screen.getByRole('button', { name: 'Load unsupported_claims.json' }));
    await user.click(screen.getByRole('button', { name: 'Load contradictions.json' }));
    await user.click(screen.getByRole('button', { name: 'Load source_trust.json' }));

    expect(await screen.findByText('Supported claims: 2')).toBeInTheDocument();
    expect(screen.queryByRole('button', { name: 'Load trust details' })).not.toBeInTheDocument();
  });

  it('clears stale trust details when the run returns to collecting', async () => {
    const user = userEvent.setup();
    mocks.getResearchRun.mockResolvedValue(
      makeRun({
        id: 'rs_1',
        status: 'waiting_human',
        phase: 'awaiting_outline_review',
        latest_checkpoint_id: null,
      })
    );
    currentSnapshot = makeSnapshot({
      checkpoint: null,
      run: makeRun({
        phase: 'awaiting_outline_review',
        status: 'waiting_human',
        latest_checkpoint_id: null,
      }),
      artifacts: makeTrustArtifacts(),
    });

    renderWithProviders(<ResearchRunsPage />);

    await screen.findByText('Investigate local evidence');
    await user.click(await screen.findByRole('button', { name: 'Load verification_summary.json' }));
    await user.click(screen.getByRole('button', { name: 'Load unsupported_claims.json' }));
    await user.click(screen.getByRole('button', { name: 'Load contradictions.json' }));
    await user.click(screen.getByRole('button', { name: 'Load source_trust.json' }));
    expect(await screen.findByText('Supported claims: 2')).toBeInTheDocument();

    emitStreamEvent('rs_1', {
      event: 'status',
      id: 7,
      payload: {
        id: 'rs_1',
        status: 'running',
        phase: 'collecting',
        progress_message: 'Collecting sources',
      },
    });

    await waitFor(() => {
      expect(screen.queryByText('Supported claims: 2')).not.toBeInTheDocument();
    });
    expect(screen.getByText('Trust signals will appear after synthesis')).toBeInTheDocument();
  });

  it('lazy-loads artifacts and completed bundles', async () => {
    const user = userEvent.setup();
    mocks.subscribeResearchRunEvents.mockImplementation((options: {
      sessionId: string;
      onEvent: (event: { event: string; id?: number; payload?: unknown }) => void;
    }) => {
      streamHandlers.set(options.sessionId, options.onEvent);
      return () => {};
    });

    renderWithProviders(<ResearchRunsPage />);

    await screen.findByText('Investigate local evidence');
    await waitFor(() => expect(streamHandlers.has('rs_1')).toBe(true));
    expect(screen.queryByRole('button', { name: 'Load plan.json' })).not.toBeInTheDocument();
    // Run history can render before the independent event-stream snapshot.
    const artifactButton = screen.findByRole('button', { name: 'Load plan.json' });
    act(() => {
      emitStreamEvent('rs_1', { event: 'snapshot', id: 5, payload: currentSnapshot });
    });
    await user.click(await artifactButton);
    await waitFor(() => {
      expect(mocks.getResearchArtifact).toHaveBeenCalledWith('rs_1', 'plan.json');
    });
    expect(await screen.findByText(/Loaded artifact body/)).toBeInTheDocument();

    mocks.getResearchRun.mockResolvedValueOnce(
      makeRun({
        id: 'rs_1',
        status: 'completed',
        phase: 'completed',
        progress_message: 'Completed',
        latest_checkpoint_id: null,
        completed_at: '2026-03-07T10:10:00Z',
      })
    );

    await user.click(screen.getByRole('button', { name: 'Refresh selected run' }));
    await waitFor(() => expect(screen.getByRole('button', { name: 'Load bundle' })).toBeEnabled());
    await user.click(screen.getByRole('button', { name: 'Load bundle' }));
    await waitFor(() => {
      expect(mocks.getResearchBundle).toHaveBeenCalledWith('rs_1');
    });
    expect(await screen.findByText(/Final synthesized answer/)).toBeInTheDocument();
  });
});

describe('ResearchRunsPage list polling (WP-40)', () => {
  beforeEach(() => {
    vi.clearAllMocks();
    window.history.replaceState({}, '', '/research');
    mocks.listResearchRuns.mockResolvedValue([
      makeRun({ id: 'rs_done', query: 'Finished run', status: 'completed', phase: 'completed' }),
    ]);
    mocks.getResearchRun.mockResolvedValue(
      makeRun({ id: 'rs_done', status: 'completed', phase: 'completed', latest_checkpoint_id: null })
    );
    mocks.subscribeResearchRunEvents.mockImplementation(() => () => {});
  });

  afterEach(() => {
    vi.useRealTimers();
  });

  it('stops list polling when every run is terminal', async () => {
    vi.useFakeTimers();

    renderWithProviders(<ResearchRunsPage />);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(screen.getByText('Finished run')).toBeInTheDocument();
    expect(mocks.listResearchRuns).toHaveBeenCalledTimes(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(15_000);
    });
    expect(mocks.listResearchRuns).toHaveBeenCalledTimes(1);
  });

  it('keeps the 5 s list cadence while a run is active', async () => {
    mocks.listResearchRuns.mockResolvedValue([
      makeRun({ id: 'rs_live', query: 'Live run' }),
    ]);
    mocks.getResearchRun.mockResolvedValue(makeRun({ id: 'rs_live' }));
    vi.useFakeTimers();

    renderWithProviders(<ResearchRunsPage />);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(mocks.listResearchRuns).toHaveBeenCalledTimes(1);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(15_000);
    });
    expect(mocks.listResearchRuns).toHaveBeenCalledTimes(4);
  });

  it('refetches the run list exactly once when the stream reports a terminal event', async () => {
    let streamOnEvent: ((event: { event: string; id?: number; payload?: unknown }) => void) | undefined;
    mocks.subscribeResearchRunEvents.mockImplementation((options: {
      onEvent: (event: { event: string; id?: number; payload?: unknown }) => void;
    }) => {
      streamOnEvent = options.onEvent;
      return () => {};
    });
    vi.useFakeTimers();

    renderWithProviders(<ResearchRunsPage />);
    await act(async () => {
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(mocks.listResearchRuns).toHaveBeenCalledTimes(1);

    await act(async () => {
      streamOnEvent?.({
        event: 'terminal',
        id: 9,
        payload: { id: 'rs_done', status: 'completed', phase: 'completed' },
      });
      await vi.advanceTimersByTimeAsync(0);
    });
    expect(mocks.listResearchRuns).toHaveBeenCalledTimes(2);

    await act(async () => {
      await vi.advanceTimersByTimeAsync(15_000);
    });
    expect(mocks.listResearchRuns).toHaveBeenCalledTimes(2);
  });
});
