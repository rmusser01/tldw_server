import React from 'react';
import { Button, Modal } from 'antd';
import { useQueryClient } from '@tanstack/react-query';
import {
  audioStudioProjectQueryKeys, useArchiveAudioStudioProject, useArchivedAudioStudioProjects,
  useAudioStudioArtifacts,
} from '@/hooks/useAudioStudioProjects';
import type { AudioStudioProject } from '@/services/audio-studio';
import { ArtifactOutput } from './ArtifactOutput';
import { ReadyExportJobStatus, ReadyExportPanel } from './ReadyExportPanel';
import { useAudioStudioJobs } from './useAudioStudioJobs';
import { getProjectRevisionId } from './generationPayload';
import { responseStatus } from './sectionAudioPersistence';

export function ArchiveProjectButton({ project, onArchived }: {
  project: AudioStudioProject;
  onArchived: (projectId: string) => void;
}) {
  const queryClient = useQueryClient();
  const archive = useArchiveAudioStudioProject();
  const [confirm, setConfirm] = React.useState(false);
  const revision = getProjectRevisionId(project);
  async function archiveProject() {
    if (!revision) return;
    try {
      await archive.mutateAsync({ projectId: project.project_id, baseRevisionId: revision });
      onArchived(project.project_id);
      void queryClient.invalidateQueries({ queryKey: audioStudioProjectQueryKeys.projects() });
    } catch {
      void queryClient.invalidateQueries({ queryKey: audioStudioProjectQueryKeys.projects() });
    }
  }
  return <>
    <Button disabled={!revision} onClick={() => { archive.reset(); setConfirm(true); }}>Archive project</Button>
    <Modal
      title={`Archive ${project.title}?`}
      open={confirm}
      onCancel={() => setConfirm(false)}
      onOk={() => void archiveProject()}
      okText="Archive project"
      confirmLoading={archive.isPending}
    >
      <p>This project will become read-only. Retained section audio will remain downloadable and count toward your storage quota.</p>
      {archive.isError && <p role="alert" className="text-danger">
        {responseStatus(archive.error) === 409
          ? 'The project revision changed. Close and reopen this dialog to review the current project.'
          : 'Archive could not be confirmed. Refresh the project list and try again if it is still active.'}
      </p>}
    </Modal>
  </>;
}

export function ArchivedAudioStudioProjects({ selectedId, onSelect, onBack }: {
  selectedId: string | null;
  onSelect: (projectId: string) => void;
  onBack: () => void;
}) {
  const projects = useArchivedAudioStudioProjects();
  const project = projects.data?.find((item) => item.project_id === selectedId);
  const artifacts = useAudioStudioArtifacts(project?.project_id ?? null);
  const jobs = useAudioStudioJobs(project?.project_id ?? null, true);
  const unavailable = artifacts.isError && responseStatus(artifacts.error) !== 404;
  return (
    <section className="space-y-4">
      <header className="flex flex-wrap items-center justify-between gap-3 border-b border-border pb-3">
        <h1 className="m-0 text-xl font-semibold text-text">Archived projects</h1>
        <Button onClick={onBack}>Back to Audio Studio</Button>
      </header>
      <div className="grid gap-4 md:grid-cols-[280px_minmax(0,1fr)]">
        <aside className="space-y-2 rounded-md border border-border bg-surface p-3" aria-label="Archived Audio Studio projects">
          {projects.isPending && <p role="status">Loading archived projects…</p>}
          {projects.isError && (
            <p role="alert">Archived projects could not load. <Button onClick={() => void projects.refetch()}>Retry</Button></p>
          )}
          {projects.data?.length === 0 && <p>No archived projects.</p>}
          {projects.data?.map((item) => <button
            key={item.project_id}
            type="button"
            className="block w-full rounded border border-border px-3 py-2 text-left text-sm hover:border-primary"
            aria-pressed={item.project_id === project?.project_id}
            onClick={() => onSelect(item.project_id)}
          >
            {item.title}
          </button>)}
        </aside>
        {project && <div className="space-y-3 rounded-md border border-border bg-surface p-4">
          <h2 className="m-0 break-words text-base font-semibold text-text">{project.title}</h2>
          <ReadyExportPanel key={project.project_id} projectId={project.project_id} archived />
          {jobs.isError && <p role="alert">
            Ready export status could not load. <Button size="small" onClick={() => void jobs.refetch()}>Reload status</Button>
          </p>}
          {jobs.data?.map((job) => <div key={job.job_id} className="rounded border border-border p-2 text-xs">
            <ReadyExportJobStatus job={job} sections={project.sections} />
          </div>)}
          {artifacts.isFetching && !artifacts.isFetched && <p role="status">Loading retained audio…</p>}
          {unavailable && (
            <p role="alert">Retained audio could not load. <Button onClick={() => void artifacts.refetch()}>Retry</Button></p>
          )}
          {!unavailable && artifacts.isFetched && !artifacts.data?.length && <p>No retained section audio.</p>}
          {artifacts.data?.map((artifact) => (
            <ArtifactOutput key={artifact.artifact_id} projectId={project.project_id} artifact={artifact} />
          ))}
        </div>}
      </div>
    </section>
  );
}
