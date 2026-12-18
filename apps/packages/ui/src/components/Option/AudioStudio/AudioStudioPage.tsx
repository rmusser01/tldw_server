import React, { useEffect } from "react";
import { Button, Typography } from "antd";
import { PageShell } from "@/components/Common/PageShell";
import { useLocation, useNavigate } from "react-router-dom";
import {
  useAudioStudioArtifacts,
  useAudioStudioProjects,
  useAudioStudioProjectDetail,
} from "@/hooks/useAudioStudioProjects";
import {
  AUDIO_STUDIO_WORKFLOWS,
  useAudioStudioStore,
  type AudioStudioWorkflow,
} from "@/store/audio-studio";
import type { AudioStudioSection } from "@/services/audio-studio";
import { ArchivedAudioStudioProjects, ArchiveProjectButton } from "./ArchivedAudioStudioProjects";
import { GenerationPanel } from "./GenerationPanel";
import { MigrationBanner } from "./MigrationBanner";
import { MusicWorkflow } from "./MusicWorkflow";
import { ProjectHeader } from "./ProjectHeader";
import { ProjectSidebar } from "./ProjectSidebar";
import { RenderExportPanel } from "./RenderExportPanel";
import { TimelineEditor } from "./TimelineEditor";
import { WorkflowSwitcher } from "./WorkflowSwitcher";
import { SectionAudioEditor } from "./SectionAudioEditor";
import { SpeechSections } from "./SpeechSections";
import { findCurrentSectionArtifact, getReadyTakeProvenance, isReadySectionTake, isSectionTake } from "./generationPayload";

import { AudioStudioSession, useAudioStudioSession } from "./AudioStudioSession";
import { RouteLeavePrompt } from "@/entries/shared/route-leave-prompt";

const { Text } = Typography;

const WORKFLOW_IDS = new Set<AudioStudioWorkflow>(
  AUDIO_STUDIO_WORKFLOWS.map((workflow) => workflow.id),
);

const getWorkflowFromSearch = (search: string): AudioStudioWorkflow | null => {
  const workflow = new URLSearchParams(search).get("workflow");
  return WORKFLOW_IDS.has(workflow as AudioStudioWorkflow)
    ? (workflow as AudioStudioWorkflow)
    : null;
};

type AudioStudioPageProps = { sectionEditorUrl?: string };

const AudioStudioContent: React.FC<AudioStudioPageProps> = ({ sectionEditorUrl }) => {
  const session = useAudioStudioSession();
  const location = useLocation();
  const navigate = useNavigate();
  const params = new URLSearchParams(location.search);
  const requestedProject = params.get("project");
  const archiveVisible = Boolean(sectionEditorUrl && params.has("archived"));
  const activeWorkflow = useAudioStudioStore((state) => state.activeWorkflow);
  const activeProject = useAudioStudioStore((state) => state.activeProject);
  const [editing, setEditing] = React.useState<{ projectId: string; section: AudioStudioSection }>();
  const returnSection = React.useRef<string | null>(null);
  const projectsQuery = useAudioStudioProjects({
    workflow: activeWorkflow,
    includeArchived: false,
  });
  const detailQuery = useAudioStudioProjectDetail(archiveVisible ? null : requestedProject ?? activeProject?.project_id ?? null);
  const hasDrafts = useAudioStudioStore((state) => Object.keys(state.dirtyProjectIds).length > 0);
  const dirty = useAudioStudioStore((state) => activeProject ? Boolean(state.dirtyProjectIds[activeProject.project_id]) : false);
  const conflict = useAudioStudioStore((state) => activeProject ? state.revisionConflicts[activeProject.project_id] : undefined);
  const artifactsQuery = useAudioStudioArtifacts(
    archiveVisible ? null : activeProject?.project_id ?? null,
  );
  const projectId = activeProject?.project_id;
  const artifacts = artifactsQuery.data ?? [];
  const mixes = artifacts.filter((artifact) => artifact.artifact_type === "section_audio_mix");
  const legacyTimeline = Boolean(activeProject?.tracks.length || activeProject?.clips.length);
  const savedProject = detailQuery.data?.project_id === projectId ? detailQuery.data : undefined;
  const canOpenEditor = Boolean(sectionEditorUrl && session && !session.readOnlyReason &&
    savedProject?.section_editing_enabled && savedProject.project_id === projectId);
  const waitingForTakes = canOpenEditor && (!artifactsQuery.isFetched || artifactsQuery.isError);

  useEffect(() => {
    const workflow = getWorkflowFromSearch(location.search);
    const store = useAudioStudioStore.getState();
    if (workflow) store.setActiveWorkflow(workflow);
    if (requestedProject && store.projects.some((project) => project.project_id === requestedProject)) store.setActiveProjectId(requestedProject);
  }, [location.search, requestedProject]);

  useEffect(() => {
    if (requestedProject && detailQuery.data?.project_id === requestedProject) {
      const store = useAudioStudioStore.getState();
      store.setActiveWorkflow(detailQuery.data.workflow);
      store.setActiveProjectId(requestedProject);
    }
  }, [requestedProject, detailQuery.data]);

  useEffect(() => {
    // A permitted navigation (including browser Back) retires the editor.
    setEditing(undefined);
  }, [location.pathname, location.search]);

  useEffect(() => {
    if (editing || !returnSection.current) return;
    const button = Array.from(document.querySelectorAll<HTMLElement>("[data-section-action]"))
      .find((element) => element.dataset.sectionAction === returnSection.current);
    button?.focus();
    returnSection.current = null;
  }, [editing]);

  function openEditor(section: AudioStudioSection, button: HTMLElement) {
    const saved = savedProject?.sections?.find((item) => item.section_id === section.section_id);
    if (!projectId || !canOpenEditor || !saved || hasDrafts || waitingForTakes) return;
    returnSection.current = button.dataset.sectionAction ?? null;
    setEditing({ projectId, section: saved });
  }

  function showArchive(id?: string) {
    navigate(`?workflow=${activeWorkflow}&archived=${id ? encodeURIComponent(id) : ""}`);
  }

  if (archiveVisible) return (
    <PageShell maxWidthClassName="max-w-7xl" className="py-4">
      <ArchivedAudioStudioProjects selectedId={params.get("archived")} onSelect={showArchive}
        onBack={() => navigate(`?workflow=${activeWorkflow}`)} />
    </PageShell>
  );

  if (editing && editing.projectId === projectId && activeProject && sectionEditorUrl && session) {
    const { section } = editing;
    const takes = artifacts.filter((artifact) => isSectionTake(artifact, section.section_id))
      .sort((a, b) => b.created_at.localeCompare(a.created_at));
    return (
      <PageShell maxWidthClassName="max-w-7xl" className="py-4">
        <SectionAudioEditor
          key={JSON.stringify([session.ownerKey, projectId, section.section_id])}
          frameUrl={sectionEditorUrl}
          projectId={editing.projectId}
          projectTitle={activeProject.title}
          sectionId={section.section_id}
          sectionTitle={section.title}
          ownerKey={session.ownerKey}
          options={session.options}
          matchingTake={findCurrentSectionArtifact(activeProject, section, takes)}
          takes={takes}
          readyEnabled={savedProject?.ready_export_enabled}
          readyTakes={artifacts.filter((artifact) => isReadySectionTake(artifact, section.section_id))
            .sort((a, b) => b.created_at.localeCompare(a.created_at))}
          takeProvenance={(take) => getReadyTakeProvenance(activeProject, section, take)}
          mixes={mixes.filter((mix) => mix.source_resource_id === section.section_id)}
          onArtifactsChanged={() => { void artifactsQuery.refetch(); void detailQuery.refetch(); }}
          onClose={() => setEditing(undefined)}
        />
      </PageShell>
    );
  }

  return (
    <PageShell maxWidthClassName="max-w-7xl" className="py-4">
      <div className="space-y-4">
        <RouteLeavePrompt when={hasDrafts} message="Leave Audio Studio with unsaved changes?" />
        <ProjectHeader />
        {sectionEditorUrl && session && !session.readOnlyReason && !hasDrafts && savedProject?.project_id === projectId &&
          (savedProject?.section_editing_enabled || savedProject?.has_section_audio) &&
          <ArchiveProjectButton key={savedProject.project_id} project={savedProject} onArchived={showArchive} />}
        {dirty ? <p role="status">Unsaved changes. Save before generating or leaving.</p> : null}
        {conflict ? <p role="alert">The server revision changed; your draft is retained. <Button onClick={() => {
          if (!window.confirm("Discard your local draft and load the server revision?")) return;
          const store = useAudioStudioStore.getState();
          store.markProjectClean(conflict.incoming.project_id); store.upsertProjectFromServer(conflict.incoming);
        }}>Discard local edits and reload</Button></p> : null}
        <WorkflowSwitcher
          activeWorkflow={activeWorkflow}
          onChange={(workflow) => { if (!hasDrafts) useAudioStudioStore.getState().setActiveWorkflow(workflow); navigate(`?workflow=${workflow}`); }}
        />
        {projectsQuery.isLoading ? (
          <Text type="secondary" className="block text-xs">
            Loading Audio Studio projects...
          </Text>
        ) : null}
        {projectsQuery.isError ? (
          <Text type="danger" className="block text-xs">
            Audio Studio projects could not load.
          </Text>
        ) : null}
        <MigrationBanner />
        <div className="grid gap-4 lg:grid-cols-[280px_minmax(0,1fr)_320px]">
          <ProjectSidebar onShowArchive={sectionEditorUrl ? () => showArchive() : undefined} />
          <div
            id="audio-studio-workflow-panel"
            role="tabpanel"
            aria-labelledby={`audio-studio-workflow-tab-${activeWorkflow}`}
          >
            {canOpenEditor && legacyTimeline && !savedProject?.has_section_audio &&
              <p className="pb-2 text-sm text-text-muted">
                This project has a saved timeline. <a className="text-primary underline" href="#audio-studio-legacy-timeline">Open legacy timeline</a>
              </p>}
            {canOpenEditor && artifactsQuery.isError && <p role="alert" className="pb-2 text-sm text-danger">
              Audio takes could not load. <Button onClick={() => void artifactsQuery.refetch()}>Retry loading takes</Button>
            </p>}
            {detailQuery.isError ? <p role="alert">Project details could not load. <Button onClick={() => void detailQuery.refetch()}>Reload project</Button></p>
              : detailQuery.isLoading ? <p role="status">Loading saved sections…</p>
              : activeWorkflow === "music" ? <MusicWorkflow key={projectId ?? activeWorkflow} />
              : <SpeechSections key={projectId ?? activeWorkflow}
                  onEditAudio={canOpenEditor ? openEditor : undefined}
                  savedProject={sectionEditorUrl ? savedProject : undefined}
                  editDisabled={hasDrafts || waitingForTakes}
                  artifacts={artifacts}
                />}
          </div>
          <div className="space-y-4">
            <GenerationPanel />
            <RenderExportPanel showReadyExport={Boolean(sectionEditorUrl)} />
          </div>
        </div>
        {(activeProject?.workflow === 'music' || legacyTimeline) &&
          <div id="audio-studio-legacy-timeline"><TimelineEditor artifacts={artifacts} /></div>}
      </div>
    </PageShell>
  );
};

export const AudioStudioPage: React.FC<AudioStudioPageProps> = (props) =>
  <AudioStudioSession><AudioStudioContent {...props} /></AudioStudioSession>;
