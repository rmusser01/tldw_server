import { useAudioStudioSession } from './AudioStudioSession';
import React from 'react';
import { Button, Input, Typography } from 'antd';
import { useQuery, useQueryClient } from '@tanstack/react-query';
import { audioStudioProjectQueryKeys } from '@/hooks/useAudioStudioProjects';
import { readSectionEditor, type AudioStudioArtifact, type AudioStudioProject, type AudioStudioSection, type SectionReadyState } from '@/services/audio-studio';
import { useAudioStudioStore } from '@/store/audio-studio';
import { ArtifactOutput } from './ArtifactOutput';
import { SectionReadyAudio } from './SectionReadyAudio';
import { READY_EXPORT_JOB_TYPE } from './audioStudioAdmission';
import { getReadyTakeProvenance, isReadySectionTake } from './generationPayload';
import { useAudioStudioGenerationActions } from './useAudioStudioGenerationActions';
import { isAudioStudioJobActive, useAudioStudioJobs } from './useAudioStudioJobs';

type SpeechSectionsProps = {
  onEditAudio?: (section: AudioStudioSection, button: HTMLElement) => void;
  savedProject?: AudioStudioProject;
  editDisabled?: boolean;
  artifacts?: AudioStudioArtifact[];
};

function SavedSectionReady({ project, section, takes, mixes }: {
  project: AudioStudioProject;
  section: AudioStudioSection;
  takes: AudioStudioArtifact[];
  mixes: AudioStudioArtifact[];
}) {
  const session = useAudioStudioSession();
  const client = useQueryClient();
  const [open, setOpen] = React.useState(false);
  const projectId = project.project_id;
  const sectionId = section.section_id;
  const ownerKey = session?.ownerKey;
  const key = [...audioStudioProjectQueryKeys.all, 'section-ready', projectId, sectionId, ownerKey];
  const head = useQuery({
    queryKey: key,
    queryFn: () => readSectionEditor(projectId, sectionId, session?.options),
    enabled: open && Boolean(session),
  });

  function readyChanged(current: SectionReadyState) {
    client.setQueryData(key, current);
    void client.invalidateQueries({
      queryKey: [...audioStudioProjectQueryKeys.all, 'ready-review', projectId, ownerKey],
    });
  }

  return <details className="space-y-2" onToggle={(event) => setOpen(event.currentTarget.open)}>
    <summary className="cursor-pointer text-sm text-text">Ready audio</summary>
    {open && (
      head.isPending ? <p role="status" className="text-xs text-text-muted">Loading the Ready selection…</p>
      : head.isError ? <p role="alert" className="text-xs">
        The Ready selection could not load. <Button size="small" onClick={() => void head.refetch()}>Retry</Button>
      </p>
      : <SectionReadyAudio projectId={projectId} sectionId={sectionId} head={head.data}
          takes={takes} mixes={mixes} canChange={Boolean(session && !session.readOnlyReason)}
          disabled={head.isFetching} options={session?.options} onReadyChanged={readyChanged}
          preferredTakeId={takes.find((take) => getReadyTakeProvenance({ settings: project.settings ?? {} }, section, take) === 'current_take')?.artifact_id}
          takeProvenance={(take) => getReadyTakeProvenance({ settings: project.settings ?? {} }, section, take)} />
    )}
  </details>;
}

export const SpeechSections: React.FC<SpeechSectionsProps> = ({
  onEditAudio, savedProject, editDisabled, artifacts = [],
}) => {
  const session = useAudioStudioSession();
  const project = useAudioStudioStore((state) => state.activeProject);
  const update = useAudioStudioStore((state) => state.updateProjectLocal);
  const generation = useAudioStudioGenerationActions();
  const jobs = useAudioStudioJobs(project?.project_id ?? null);
  const [error, setError] = React.useState<string | null>(null);
  if (!project) return <p>Select or create a project to write sections.</p>;
  const sections = [...project.sections].sort((a, b) => a.order - b.order);
  const busy =
    Boolean(session?.readOnlyReason) ||
    generation.isPending ||
    generation.hasPendingIntent ||
    (jobs.data ?? []).some((job) => job.job_type !== READY_EXPORT_JOB_TYPE && isAudioStudioJobActive(job.status));
  const edit = (id: string, values: Partial<(typeof sections)[number]>) =>
    update(project.project_id, {
      sections: project.sections.map((section) =>
        section.section_id === id ? { ...section, ...values } : section,
      ),
    });
  const move = (index: number, delta: number) => {
    const ordered = [...sections];
    [ordered[index], ordered[index + delta]] = [ordered[index + delta], ordered[index]];
    update(project.project_id, {
      sections: ordered.map((section, order) => ({ ...section, order })),
    });
  };
  const generate = async (id: string) => {
    setError(null);
    try {
      await generation.queueSpeechGenerationForSection(id);
    } catch (failure) {
      setError(
        failure instanceof Error
          ? failure.message
          : 'Speech could not be queued. Your saved text is retained.',
      );
    }
  };
  return (
    <section className="space-y-4 rounded-md border border-border bg-surface p-4">
      <Typography.Title level={3}>Speech sections</Typography.Title>
      <p className="text-sm text-text-muted">
        Write the spoken text in playback order. Save changes before generating. Each section can
        use a different voice.
      </p>
      {sections.map((section, index) => {
        const saved = savedProject?.sections?.find((item) => item.section_id === section.section_id);
        const outputs = artifacts.filter((artifact) =>
          artifact.artifact_type === 'section_audio_mix' && artifact.source_resource_id === section.section_id);
        return <section
          key={section.section_id}
          aria-label={section.title || `Section ${index + 1}`}
          className="space-y-2 rounded border border-border p-3"
        >
        <fieldset className="space-y-2"
          disabled={busy}
        >
          <legend>Section {index + 1}</legend>
          <Input
            aria-label={`Section ${index + 1} title`}
            value={section.title}
            onChange={(e) => edit(section.section_id, { title: e.target.value })}
          />
          <Input.TextArea
            aria-label={`Section ${index + 1} text`}
            value={section.body_text ?? ''}
            autoSize={{ minRows: 4, maxRows: 16 }}
            onChange={(e) => edit(section.section_id, { body_text: e.target.value })}
          />
          <Input
            aria-label={`Section ${index + 1} voice override`}
            placeholder="Optional voice ID; blank uses the project voice"
            value={typeof section.settings?.voice === 'string' ? section.settings.voice : ''}
            onChange={(e) =>
              edit(section.section_id, { settings: { ...section.settings, voice: e.target.value } })
            }
          />
          <div className="flex flex-wrap gap-2">
            <Button
              disabled={busy || index === 0}
              onClick={() => move(index, -1)}
              aria-label={`Move section ${index + 1} up`}
            >
              Move up
            </Button>
            <Button
              disabled={busy || index === sections.length - 1}
              onClick={() => move(index, 1)}
              aria-label={`Move section ${index + 1} down`}
            >
              Move down
            </Button>
            <Button
              disabled={
                busy || Boolean(generation.speechDraftDisabledReason) || !section.body_text?.trim()
              }
              title={generation.speechDraftDisabledReason}
              onClick={() => void generate(section.section_id)}
            >
              Generate section {index + 1}
            </Button>
          </div>
        </fieldset>
        {onEditAudio && saved && (
          <Button
            data-section-action={section.section_id}
            disabled={editDisabled}
            onClick={(event) => onEditAudio(section, event.currentTarget)}
          >
            Edit audio
          </Button>
        )}
        {outputs.length > 0 && (
          <details className="space-y-2">
            <summary className="cursor-pointer text-sm text-text">Saved mixes ({outputs.length})</summary>
            {outputs.map((mix) => (
              <ArtifactOutput key={mix.artifact_id} projectId={project.project_id} artifact={mix} />
            ))}
          </details>
        )}
        {savedProject?.ready_export_enabled && saved && (
          <SavedSectionReady project={savedProject} section={saved}
            takes={artifacts.filter((artifact) => isReadySectionTake(artifact, section.section_id))}
            mixes={outputs} />
        )}
        </section>;
      })}
      <Button
        disabled={busy}
        onClick={() =>
          update(project.project_id, {
            sections: [
              ...sections,
              {
                section_id: `section_${crypto.randomUUID()}`,
                workflow: project.workflow,
                title: `Section ${sections.length + 1}`,
                body_text: '',
                order: sections.length,
              },
            ],
          })
        }
      >
        Add section
      </Button>
      {error ? (
        <p role="alert" className="text-danger">
          {error}
        </p>
      ) : null}
    </section>
  );
};
