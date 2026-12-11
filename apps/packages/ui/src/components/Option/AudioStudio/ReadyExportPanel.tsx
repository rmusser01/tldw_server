import React from 'react';
import { Button } from 'antd';
import { keepPreviousData, useQuery } from '@tanstack/react-query';
import { useCreateReadyExport, useRetryAudioStudioAdmission } from '@/hooks/useAudioStudioGeneration';
import { audioStudioProjectQueryKeys } from '@/hooks/useAudioStudioProjects';
import {
  reviewReadyExport, type AudioStudioJob, type AudioStudioSection, type QueueReadyExportRequest,
} from '@/services/audio-studio';
import { useAudioStudioSession } from './AudioStudioSession';
import { createAudioStudioIdempotencyKey, readyAudioLabels } from './generationPayload';

export function ReadyExportJobStatus({ job, sections = [] }: {
  job: AudioStudioJob;
  sections?: AudioStudioSection[];
}) {
  const sectionId = typeof job.result?.section_id === 'string' ? job.result.section_id : undefined;
  const title = sections.find((section) => section.section_id === sectionId)?.title || sectionId;
  return <>
    <p>Ready export · {job.result?.status === 'purged' ? 'audio removed' : job.status}</p>
    <p className="break-all">{job.job_id}</p>
    {['failed', 'quarantined', 'skipped'].includes(job.status) && <p role="alert">
      {title ? `Export stopped at ${title}. Check its Ready audio before reviewing again.`
        : job.error || 'Ready audio could not be exported.'}
    </p>}
  </>;
}

export function ReadyExportPanel({ projectId, dirty = false, archived = false }: {
  projectId: string; dirty?: boolean; archived?: boolean;
}) {
  const session = useAudioStudioSession();
  const [open, setOpen] = React.useState(false);
  const [omissions, setOmissions] = React.useState<string[]>([]);
  const [revision, setRevision] = React.useState(0);
  const [message, setMessage] = React.useState<{ text: string; error?: boolean }>();
  const panelId = React.useId();
  const admission = useCreateReadyExport(projectId);
  const retry = useRetryAudioStudioAdmission(projectId, true);
  const intent = retry.intent?.kind === 'ready_export' ? retry.intent : undefined;
  const busy = admission.isPending || retry.isPending;
  const readOnly = session?.readOnlyReason;
  const review = useQuery({
    queryKey: [...audioStudioProjectQueryKeys.all, 'ready-review', projectId, session?.ownerKey, omissions, revision],
    queryFn: () => reviewReadyExport(projectId, omissions, session?.options),
    enabled: open && !dirty && !archived && Boolean(session && !readOnly),
    placeholderData: keepPreviousData,
    refetchOnWindowFocus: false,
  });

  async function submit(body: QueueReadyExportRequest, retained = false) {
    setMessage(undefined);
    try {
      await (retained ? retry.mutateAsync(body) : admission.mutateAsync(body));
      setMessage({ text: archived ? 'Ready export admission recovered.' : 'Ready export accepted. Follow its status in Project jobs.' });
      setOpen(false);
      setOmissions([]);
    } catch (error) {
      const failure = error as {
        code?: string;
        details?: { detail?: string | { code: string; active_job_id?: string | null } };
      } | null;
      const detail = failure?.details?.detail;
      const code = typeof detail === 'string' ? detail : detail?.code ?? failure?.code;
      if (archived) {
        setMessage({ text: code === 'ready_export_review_required'
          ? 'The saved admission is past its retry window.' : 'The archived export admission could not be confirmed.',
        error: true });
      } else if (code === 'ready_export_stale_review' || code === 'ready_export_review_required' ||
          code === 'ready_export_idempotency_conflict' || code === 'ready_export_unknown_omission') {
        setOmissions(code === 'ready_export_unknown_omission' ? [] : body.omitted_section_ids);
        setOpen(true);
        setRevision((version) => version + 1);
        setMessage({ text: code === 'ready_export_stale_review'
          ? 'The saved audio changed. Review the updated selections and confirm again.'
          : 'Review the current audio and confirm again to start a new export.', error: true });
      } else if (code === 'ready_export_active_conflict') {
        const jobId = typeof detail === 'object' ? detail.active_job_id : null;
        setMessage({ text: `Another Ready export is active${jobId ? ` (job ${jobId})` : ''}. Wait for it to finish, then review again.`, error: true });
      } else if (code === 'ready_export_payload_rejected') {
        setMessage({ text: 'The server rejected these export inputs. Review the included sections or check the server’s Jobs payload settings.', error: true });
      } else {
        setMessage({ text: 'Ready export could not be confirmed. Check the pending admission or reload the review.', error: true });
      }
    }
  }

  const included = review.data?.sections.some((row) => row.included);
  if (archived && !intent && !message) return null;
  return (
    <div className="space-y-2 border-t border-border pt-3">
      {!archived && <Button block aria-controls={open ? panelId : undefined} aria-expanded={open}
        disabled={dirty || Boolean(readOnly)}
        onClick={() => {
          if (open) {
            setOmissions([]);
            setMessage(undefined);
          } else {
            setRevision((version) => version + 1);
          }
          setOpen(!open);
        }}>
        Export Ready audio
      </Button>}
      {dirty && <p className="text-xs text-text-muted">Save the section order before reviewing Ready audio.</p>}
      {intent && <div className="space-y-2 text-xs">
        <p role="status">{intent.job_id
          ? archived ? 'Checking the retained Ready export…' : 'Ready export pending. Follow its status in Project jobs.'
          : 'Ready export admission is uncertain. Retry the saved request to check it.'}</p>
        {!intent.job_id && <Button size="small" disabled={busy || Boolean(readOnly)}
          onClick={() => void submit(intent.body, true)}>Retry Ready export admission</Button>}
      </div>}
      {message && <p className="break-words text-xs" role={message.error ? 'alert' : 'status'}>{message.text}</p>}
      {open && <section id={panelId} aria-label="Review Ready export" className="space-y-2" aria-busy={review.isFetching}>
        {review.isFetching && <p role="status" className="text-xs text-text-muted">Checking saved audio…</p>}
        {review.isError && (
          <div role="alert" className="space-y-2 text-xs">
            <p>The review could not load. Reload it to check the saved selections.</p>
            <div className="flex flex-wrap gap-2">
              <Button size="small" onClick={() => void review.refetch()}>Reload review</Button>
              {omissions.length > 0 && <Button size="small" onClick={() => setOmissions([])}>Include all sections</Button>}
            </div>
          </div>
        )}
        <ol role="list" className="m-0 list-none divide-y divide-border p-0">
          {review.data?.sections.map((row) => {
            const title = row.title || 'Untitled section';
            return (
              <li key={row.section_id} className="py-2">
                <label className="flex items-start gap-2 text-sm font-medium">
                  <input type="checkbox" className="mt-1 accent-primary" aria-label={`Include ${title}`}
                    checked={!omissions.includes(row.section_id)} disabled={busy || Boolean(intent) || dirty || Boolean(readOnly)}
                    onChange={(event) => {
                      const include = event.currentTarget.checked;
                      setOmissions((ids) => include
                        ? ids.filter((id) => id !== row.section_id)
                        : [...ids, row.section_id].sort());
                    }} />
                  <span className="min-w-0 break-words">{title}</span>
                </label>
                <p className="m-0 pl-5 text-xs text-text-muted">
                  {omissions.includes(row.section_id) ? 'Omitted from this export · ' : ''}
                  {row.provenance ? readyAudioLabels[row.provenance] : 'No Ready audio'}
                  {row.artifact_type === 'generated_audio' && row.edit_id ? ' · Uses unedited audio' : ''}
                  {row.ready_artifact_id && !row.eligible ? ' · Selection unavailable' : ''}
                </p>
                {row.ready_artifact_id && <p className="m-0 break-all pl-5 text-xs text-text-muted">
                  {row.ready_artifact_id}
                </p>}
              </li>
            );
          })}
        </ol>
        {review.data && !review.isPlaceholderData && !review.data.can_queue && <p className="text-xs text-text-muted">
          {included ? 'Choose Ready audio for every included section, or omit unfinished sections.' : 'Include at least one section.'}
        </p>}
        <Button type="primary" block loading={busy} aria-label="Queue export" aria-busy={busy}
          disabled={busy || dirty || Boolean(readOnly || intent) || !review.data?.can_queue ||
            review.isFetching || review.isPlaceholderData || review.isError}
          onClick={() => {
            if (!review.data?.can_queue || review.isFetching || review.isPlaceholderData || review.isError) return;
            void submit({
              review_id: review.data.review_id,
              omitted_section_ids: omissions,
              idempotency_key: createAudioStudioIdempotencyKey('ready-export', projectId),
            });
          }}>
          Queue export
        </Button>
      </section>}
    </div>
  );
}
