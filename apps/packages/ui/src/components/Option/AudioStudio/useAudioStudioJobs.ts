import { useEffect } from 'react';
import { useAudioStudioStore } from '@/store/audio-studio';
import { isTerminalAudioStudioJob, READY_EXPORT_JOB_TYPE, readyExportIntentKey, saveAudioStudioIntent } from './audioStudioAdmission';
import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query';
import {
  cancelAudioStudioJob, getReadyExportJob, listAudioStudioJobs,
  type AudioStudioArtifact, type AudioStudioJob,
} from '@/services/audio-studio';
import { audioStudioProjectQueryKeys } from '@/hooks/useAudioStudioProjects';
import { useAudioStudioSession } from './AudioStudioSession';
import { responseStatus } from './sectionAudioPersistence';
export const isAudioStudioJobActive = (status: string) =>
  ['queued', 'pending', 'scheduled', 'running', 'processing', 'leased', 'retrying'].includes(
    status,
  );
export const useAudioStudioJobs = (projectId: string | null, archived = false) => {
  const session = useAudioStudioSession();
  const client = useQueryClient();
  const intent = useAudioStudioStore((state) =>
    projectId ? state.jobIntents[projectId] : undefined,
  );
  const readyKey = projectId ? readyExportIntentKey(projectId) : undefined;
  const readyIntent = useAudioStudioStore((state) => readyKey ? state.jobIntents[readyKey] : undefined);
  const queryKey = [...audioStudioProjectQueryKeys.all, 'jobs', projectId, session?.ownerKey, archived];
  const query = useQuery({
    queryKey,
    queryFn: async () => {
      const knownId = readyKey ? useAudioStudioStore.getState().jobIntents[readyKey]?.job_id : undefined;
      const jobs = archived ? [] : await listAudioStudioJobs(projectId!, session?.options).catch((error) => {
        if (knownId && responseStatus(error) === 404) return [];
        throw error;
      });
      const listedIds = new Set(jobs.map((job) => job.job_id));
      if (knownId && listedIds.has(knownId)) return jobs;
      const lastTerminal = client.getQueryData<AudioStudioJob[]>(queryKey)?.find((job) =>
        job.job_type === READY_EXPORT_JOB_TYPE && isTerminalAudioStudioJob(job.status) &&
        (knownId ? job.job_id === knownId : !listedIds.has(job.job_id)),
      );
      if (lastTerminal) return [...jobs, lastTerminal];
      if (knownId) {
        const exact = await getReadyExportJob(projectId!, knownId, session?.options);
        return [...jobs, exact];
      }
      return jobs;
    },
    enabled: Boolean(projectId && (!archived || readyIntent?.job_id)),
    refetchInterval: projectId ? 2000 : false,
  });
  useEffect(() => {
    if (!session || !projectId) return;
    const artifactsKey = [...audioStudioProjectQueryKeys.artifacts(projectId), session.ownerKey];
    let cancelled = false;
    for (const pending of archived ? [readyIntent] : [intent, readyIntent]) {
      if (!pending?.job_id) continue;
      const job = query.data?.find((candidate) => candidate.job_id === pending.job_id);
      if (!job || !isTerminalAudioStudioJob(job.status)) continue;
      const key = pending.kind === 'ready_export' ? readyExportIntentKey(projectId) : projectId;
      void client
        .invalidateQueries(
          { queryKey: artifactsKey },
          { cancelRefetch: false, throwOnError: true },
        )
        .then(() => {
          if (cancelled || useAudioStudioStore.getState().jobIntents[key]?.job_id !== job.job_id) return;
          if (pending.kind === 'ready_export' && job.status === 'completed') {
            const output = job.result?.artifact_id;
            const artifacts = client.getQueryData<AudioStudioArtifact[]>(artifactsKey);
            if (!artifacts?.some((artifact) => artifact.artifact_id === output)) return;
          }
          session.options.assertCurrent?.();
          saveAudioStudioIntent(session.ownerKey, projectId, undefined, pending.kind);
        })
        .catch(() => {
          /* Retain the intent until both artifacts and browser storage are available. */
        });
    }
    return () => {
      cancelled = true;
    };
  }, [session, projectId, intent, readyIntent, query.data, query.dataUpdatedAt, client, archived]);
  return query;
};
export const useCancelAudioStudioJob = (projectId: string | null) => {
  const session = useAudioStudioSession();
  const client = useQueryClient();
  return useMutation({
    mutationFn: (jobId: string) => {
      if (!projectId) throw new Error('Select a project first.');
      return cancelAudioStudioJob(projectId, jobId, session?.options);
    },
    onSettled: () => {
      void client.invalidateQueries({ queryKey: audioStudioProjectQueryKeys.all });
    },
  });
};
