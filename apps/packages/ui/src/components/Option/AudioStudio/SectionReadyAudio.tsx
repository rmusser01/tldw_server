import React from 'react';
import { Button } from 'antd';
import {
  changeSectionReady, readSectionEditor,
  type AudioStudioArtifact, type AudioStudioRequestOptions, type ChangeSectionReadyRequest,
  type ReadyAudioProvenance, type SectionReadyState,
} from '@/services/audio-studio';
import { ArtifactOutput } from './ArtifactOutput';
import { createAudioStudioIdempotencyKey, readyAudioLabels } from './generationPayload';
import { getSectionReceipt, responseDetail, responseStatus, sectionAudioError } from './sectionAudioPersistence';

function ReadyCandidate({ projectId, artifact, action, choose, disabled }: {
  projectId: string;
  artifact: AudioStudioArtifact;
  action: string;
  choose?: () => void;
  disabled: boolean;
}) {
  const [previewed, setPreviewed] = React.useState(false);
  return (
    <div className="space-y-2">
      <ArtifactOutput projectId={projectId} artifact={artifact} onPreviewReady={setPreviewed} />
      {choose && <Button size="small" disabled={disabled || !previewed} onClick={choose}>{action}</Button>}
    </div>
  );
}

export function SectionReadyAudio({
  projectId, sectionId, head, takes, mixes, latestMix = mixes[0], preferredTakeId,
  takeProvenance, disabled, canChange, options, onReadyChanged, onBusyChange,
}: {
  projectId: string;
  sectionId: string;
  head?: SectionReadyState;
  takes: AudioStudioArtifact[];
  mixes: AudioStudioArtifact[];
  latestMix?: AudioStudioArtifact;
  preferredTakeId?: string;
  takeProvenance?: (take: AudioStudioArtifact) => ReadyAudioProvenance;
  disabled?: boolean;
  canChange: boolean;
  options?: AudioStudioRequestOptions;
  onReadyChanged: (head: SectionReadyState) => void;
  onBusyChange?: (busy: boolean) => void;
}) {
  const [takeId, setTakeId] = React.useState(preferredTakeId);
  const [busy, setBusy] = React.useState(false);
  const [pending, setPending] = React.useState<ChangeSectionReadyRequest>();
  const [message, setMessage] = React.useState('');
  const [error, setError] = React.useState('');
  const inFlight = React.useRef(false);
  const selection = head?.ready_artifact_id;
  const readyMix = selection === latestMix?.artifact_id ? latestMix : mixes.find((mix) => mix.artifact_id === selection);
  const readyTake = takes.find((take) => take.artifact_id === selection);
  const take = takes.find((candidate) => candidate.artifact_id === takeId) ?? takes[0];
  const earlierMixes = mixes.filter((mix) => mix.artifact_id !== latestMix?.artifact_id && mix.artifact_id !== selection);
  const canChoose = canChange && Boolean(head && !disabled && !busy && !pending);

  async function choose(artifactId: string | null) {
    if (!canChange || !head || disabled || inFlight.current || (pending && pending.artifact_id !== artifactId)) return;
    inFlight.current = true;
    setBusy(true);
    onBusyChange?.(true);
    setMessage('');
    setError('');
    const body = pending ?? {
      artifact_id: artifactId, expected_audio_state_version: head.audio_state_version,
      request_key: createAudioStudioIdempotencyKey('section-ready', projectId),
    };
    const receipt = { operation: 'change_ready', requestKey: body.request_key } as const;
    const confirm = (current: SectionReadyState) => {
      options?.assertCurrent?.();
      onReadyChanged(current);
      setPending(undefined);
      setMessage(current.ready_artifact_id === artifactId
        ? artifactId ? 'Ready selection saved.' : 'Ready selection cleared.'
        : 'The earlier choice was saved. A newer Ready selection is shown.');
    };
    try {
      const chosen = await changeSectionReady(projectId, sectionId, body, options);
      confirm(pending ? await readSectionEditor(projectId, sectionId, options, receipt) : chosen);
    } catch (failure) {
      if (options?.signal?.aborted) return;
      const stale = responseDetail(failure) === 'section_audio_stale_version';
      const status = responseStatus(failure);
      if (stale || !status || status >= 500) {
        try {
          const current = await readSectionEditor(projectId, sectionId, options, receipt);
          if (getSectionReceipt(current, receipt)) {
            confirm(current);
            return;
          }
          options?.assertCurrent?.();
          onReadyChanged(current);
        } catch {
          if (options?.signal?.aborted) return;
        }
        setPending(stale ? undefined : body);
        setError(stale
          ? 'The saved audio changed. Check the current selection and try again.'
          : 'The Ready change could not be confirmed. Retry the same choice to check it.');
      } else {
        setPending(undefined);
        setError(sectionAudioError(failure));
      }
    } finally {
      inFlight.current = false;
      if (!options?.signal?.aborted) {
        onBusyChange?.(false);
        setBusy(false);
      }
    }
  }

  return (
    <div className="space-y-3">
      {head && <section aria-label="Ready audio" className="space-y-2">
        <h2 className="m-0 text-sm font-semibold">Ready selection</h2>
        {selection ? <>
          <p className="m-0 break-words text-sm">
            {readyMix ? 'Ready mix' : readyTake ? 'Ready generated take' : 'Ready selection'} · {selection}
          </p>
          {readyMix && <p className="m-0 text-xs text-text-muted">
            {readyAudioLabels[readyMix.source_revision_id === head.edit_id ? 'current_mix' : 'earlier_mix']}
          </p>}
          {readyTake && <p className="m-0 text-xs text-text-muted">
            {readyAudioLabels[takeProvenance?.(readyTake) ?? 'unverified_take']}
            {head.edit_id && ' · Uses unedited audio'}
          </p>}
          {readyMix && readyMix.artifact_id !== latestMix?.artifact_id &&
            <ArtifactOutput projectId={projectId} artifact={readyMix} />}
          {readyTake && <ArtifactOutput projectId={projectId} artifact={readyTake} />}
          {canChange && <Button size="small" disabled={!canChoose} onClick={() => void choose(null)}>Clear Ready</Button>}
        </> : <p className="m-0 text-xs text-text-muted">No Ready audio selected.</p>}
      </section>}
      {latestMix && <section aria-label="Latest render" className="space-y-2">
        <h2 className="m-0 text-sm font-semibold">Latest render</h2>
        {head && <p className="m-0 text-xs text-text-muted">
          {readyAudioLabels[latestMix.source_revision_id === head.edit_id ? 'current_mix' : 'earlier_mix']}
        </p>}
        <ReadyCandidate key={latestMix.artifact_id} projectId={projectId} artifact={latestMix}
          action="Mark Ready" disabled={!canChoose}
          choose={canChange && latestMix.artifact_id !== selection ? () => void choose(latestMix.artifact_id) : undefined} />
      </section>}
      {canChange && take && <section aria-label="Generated take for Ready" className="space-y-2">
        <h2 className="m-0 text-sm font-semibold">Generated take</h2>
        {takes.length > 1 && <label className="block text-sm">
          Take for Ready audio
          <select className="w-full rounded border border-border bg-surface p-2" value={take.artifact_id}
            onChange={(event) => setTakeId(event.currentTarget.value)}>
            {takes.map((choice, index) => <option key={choice.artifact_id} value={choice.artifact_id}>
              Take {takes.length - index} · {new Date(choice.created_at).toLocaleString()}
            </option>)}
          </select>
        </label>}
        <p className="m-0 text-xs text-text-muted">
          {readyAudioLabels[takeProvenance?.(take) ?? 'unverified_take']}
          {head?.edit_id && ' · Uses unedited audio'}
        </p>
        {take.artifact_id !== selection && <ReadyCandidate key={take.artifact_id} projectId={projectId} artifact={take}
          action="Use generated take" disabled={!canChoose} choose={() => void choose(take.artifact_id)} />}
      </section>}
      {canChange && earlierMixes.length > 0 && <details className="space-y-2">
        <summary className="cursor-pointer text-sm">Choose an earlier render</summary>
        {earlierMixes.map((mix) => <ReadyCandidate key={mix.artifact_id} projectId={projectId} artifact={mix}
          action="Mark Ready" disabled={!canChoose} choose={() => void choose(mix.artifact_id)} />)}
      </details>}
      {busy && <p role="status" className="text-xs text-text-muted">Saving the Ready selection…</p>}
      {message && <p role="status" className="text-xs text-text-muted">{message}</p>}
      {error && <p role="alert" className="text-xs text-danger">{error}</p>}
      {pending && <Button size="small" disabled={busy || disabled}
        onClick={() => void choose(pending.artifact_id)}>Retry Ready change</Button>}
    </div>
  );
}
