import {
  createAudioStudioGeneration,
  createAudioStudioRender,
  createAudioStudioExport,
  listAudioStudioJobs,
  queueReadyExport,
  type AudioStudioAdmissionKind,
  type AudioStudioAdmissionBody,
  type AudioStudioAdmissionIntent,
  type AudioStudioGenerationCreateRequest,
  type AudioStudioRenderCreateRequest,
  type AudioStudioExportCreateRequest,
  type AudioStudioRequestOptions,
  type AudioStudioJobResponse,
} from '@/services/audio-studio';
import { useAudioStudioStore } from '@/store/audio-studio';

const inFlight = new Set<string>();
const storageKey = (ownerKey: string) => `tldw:audio-studio:admissions:${ownerKey}`;
const readyReplayWindowMs = 30 * 24 * 60 * 60 * 1000;
export const READY_EXPORT_JOB_TYPE = 'audio_studio_ready_export';
export const readyExportIntentKey = (projectId: string) => `ready-export:${projectId}`;
export const isTerminalAudioStudioJob = (status: string) =>
  ['completed', 'failed', 'cancelled', 'quarantined', 'skipped'].includes(status);

function validIntent(key: string, intent: AudioStudioAdmissionIntent) {
  if (!intent?.body || typeof intent.body.idempotency_key !== 'string' ||
    (intent.job_id !== undefined && typeof intent.job_id !== 'string')) return false;
  if (intent.kind === 'ready_export') {
    return key.startsWith('ready-export:') && Number.isFinite(intent.first_submitted_at) &&
      intent.first_submitted_at > 0 && typeof intent.body.review_id === 'string' &&
      Array.isArray(intent.body.omitted_section_ids) &&
      intent.body.omitted_section_ids.every((id) => typeof id === 'string');
  }
  return ['generation', 'render', 'export'].includes(intent.kind) && !key.includes(':') &&
    typeof intent.body.target_resource_id === 'string' && typeof intent.body.target_revision_id === 'string';
}

export const restoreAudioStudioIntents = (ownerKey: string) => {
  const text = sessionStorage.getItem(storageKey(ownerKey));
  const intents: Record<string, AudioStudioAdmissionIntent> = text ? JSON.parse(text) : {};
  if (
    !intents ||
    typeof intents !== 'object' ||
    Array.isArray(intents) ||
    Object.entries(intents).some(([key, intent]) => !validIntent(key, intent))
  )
    throw new Error('Pending Audio Studio job identity could not be restored.');
  useAudioStudioStore.setState({ jobIntents: intents });
};

export const saveAudioStudioIntent = (
  ownerKey: string,
  projectId: string,
  intent?: AudioStudioAdmissionIntent,
  kind = intent?.kind,
) => {
  const key = kind === 'ready_export' ? readyExportIntentKey(projectId) : projectId;
  const intents = { ...useAudioStudioStore.getState().jobIntents };
  if (intent) intents[key] = intent;
  else delete intents[key];
  // Persist before dispatch so a reload or lost response cannot silently create another job.
  sessionStorage.setItem(storageKey(ownerKey), JSON.stringify(intents));
  useAudioStudioStore.setState({ jobIntents: intents });
};

const sameInput = (
  kind: AudioStudioAdmissionKind,
  a: AudioStudioAdmissionBody,
  b: AudioStudioAdmissionBody,
) => {
  if ('review_id' in a && 'review_id' in b) {
    return a.review_id === b.review_id &&
      JSON.stringify([...a.omitted_section_ids].sort()) === JSON.stringify([...b.omitted_section_ids].sort());
  }
  const comparable = (body: AudioStudioAdmissionBody) => ({
    ...body,
    idempotency_key: undefined,
    ...(kind === 'generation' ? {} : { target_resource_id: undefined }),
  });
  return JSON.stringify(comparable(a)) === JSON.stringify(comparable(b));
};

export const admitAudioStudioJob = async (
  ownerKey: string,
  projectId: string,
  kind: AudioStudioAdmissionKind,
  body: AudioStudioAdmissionBody,
  options?: AudioStudioRequestOptions,
  retryStored = false,
): Promise<AudioStudioJobResponse> => {
  options?.assertCurrent?.();
  options?.assertCanWrite?.();
  const readyExport = kind === 'ready_export';
  const key = readyExport ? readyExportIntentKey(projectId) : projectId;
  const lock = JSON.stringify([ownerKey, key]);
  if (inFlight.has(lock)) throw new Error('A project job admission is already in progress.');
  inFlight.add(lock);
  let dispatched = false;
  try {
    const jobs = readyExport ? [] : await listAudioStudioJobs(projectId, options);
    options?.assertCurrent?.();
    let retained = useAudioStudioStore.getState().jobIntents[key];
    if (retained?.job_id) {
      if (readyExport) throw new Error('A Ready export is pending. Wait for its status to refresh.');
      const known = jobs.find((job) => job.job_id === retained.job_id);
      if (known && isTerminalAudioStudioJob(known.status)) {
        saveAudioStudioIntent(ownerKey, projectId);
        if (retryStored) return known;
        retained = undefined;
      } else {
        if (retryStored && known) return known;
        throw new Error('A project job is pending. Check its status before generating again.');
      }
    }
    if (retained?.kind === 'ready_export' && Date.now() - retained.first_submitted_at > readyReplayWindowMs) {
      saveAudioStudioIntent(ownerKey, projectId, undefined, kind);
      throw Object.assign(new Error('The admission retry window expired. Review the Ready export again.'), {
        code: 'ready_export_review_required',
      });
    }
    if (retained && (retained.kind !== kind || !sameInput(kind, retained.body, body))) {
      throw new Error(
        'A previous admission is uncertain. Retry the pending admission before changing the request.',
      );
    }
    if (!retained && jobs.some((job) =>
      job.job_type !== READY_EXPORT_JOB_TYPE && !isTerminalAudioStudioJob(job.status),
    )) {
      throw new Error('A project job is already queued or processing.');
    }
    let intent = retained;
    if (!intent) {
      if (kind === 'ready_export' && 'review_id' in body) {
        intent = { kind, body, first_submitted_at: Date.now() };
      } else if (kind !== 'ready_export' && 'target_resource_id' in body) {
        intent = { kind, body };
      } else {
        throw new Error('The job admission request is invalid.');
      }
    }
    saveAudioStudioIntent(ownerKey, projectId, intent);
    dispatched = true;
    let result: AudioStudioJobResponse;
    if (intent.kind === 'ready_export')
      result = await queueReadyExport(projectId, intent.body, options);
    else if (intent.kind === 'generation')
      result = await createAudioStudioGeneration(
        projectId,
        intent.body as AudioStudioGenerationCreateRequest,
        options,
      );
    else if (intent.kind === 'render')
      result = await createAudioStudioRender(
        projectId,
        intent.body as AudioStudioRenderCreateRequest,
        options,
      );
    else
      result = await createAudioStudioExport(
        projectId,
        intent.body as AudioStudioExportCreateRequest,
        options,
      );
    options?.assertCurrent?.();
    saveAudioStudioIntent(ownerKey, projectId, { ...intent, job_id: result.job_id });
    return result;
  } catch (error) {
    const status = (error as { status?: number })?.status;
    if (dispatched && [400, 401, 403, 404, 409, 422].includes(status ?? 0)) {
      options?.assertCurrent?.();
      saveAudioStudioIntent(ownerKey, projectId, undefined, kind);
    }
    throw error;
  } finally {
    inFlight.delete(lock);
  }
};
