import React from 'react';
import { Button, Modal, Select } from 'antd';
import { UNSAFE_DataRouterContext, useBlocker } from 'react-router-dom';
import type { AudioStudioArtifact, ReadyAudioProvenance } from '@/services/audio-studio';
import { SectionReadyAudio } from './SectionReadyAudio';
import { useSectionAudioEditor } from './useSectionAudioEditor';

type SectionAudioEditorProps = Parameters<typeof useSectionAudioEditor>[0] & {
  projectTitle: string;
  sectionTitle: string;
  takes: AudioStudioArtifact[];
  readyTakes?: AudioStudioArtifact[];
  takeProvenance?: (take: AudioStudioArtifact) => ReadyAudioProvenance;
  readyEnabled?: boolean;
  mixes: AudioStudioArtifact[];
  onClose: () => void;
};

type BlockedNavigation = { leave: () => void; stay: () => void };

const usesNextRouter = (useBlocker as { tldwNextRouterShim?: boolean }).tldwNextRouterShim === true;

function SectionNavigationGuard({ when, onBlock }: {
  when: boolean;
  onBlock: (navigation: BlockedNavigation | null) => void;
}) {
  const blocker = useBlocker(when ? ({ currentLocation, nextLocation }) =>
    currentLocation.pathname !== nextLocation.pathname || currentLocation.search !== nextLocation.search
    : false);
  React.useEffect(() => {
    onBlock(blocker.state === 'blocked' ? { leave: blocker.proceed, stay: blocker.reset } : null);
  }, [blocker, onBlock]);
  return null;
}

export function SectionAudioEditor(props: SectionAudioEditorProps) {
  const { projectId, sectionId, sectionTitle, projectTitle, takes, matchingTake, mixes, onClose } = props;
  const editor = useSectionAudioEditor(props);
  const dataRouter = React.useContext(UNSAFE_DataRouterContext);
  const title = React.useRef<HTMLHeadingElement>(null);
  const fileInput = React.useRef<HTMLInputElement>(null);
  const [takeId, setTakeId] = React.useState(matchingTake?.artifact_id);
  const [closing, setClosing] = React.useState(false);
  const [savingToClose, setSavingToClose] = React.useState(false);
  const [savingReady, setSavingReady] = React.useState(false);
  const [navigation, setNavigation] = React.useState<BlockedNavigation | null>(null);
  const needsDecision = editor.dirty || editor.pending === 'save' || editor.capturing || editor.effectPending;
  const busy = Boolean(editor.operation) || savingReady;
  const canEdit = editor.ready && !busy && !editor.pending;
  const canSave = editor.ready && !busy && editor.pending !== 'mix';
  const canRender = editor.ready && !busy && !editor.dirty && editor.hasClips && Boolean(editor.editId)
    && editor.pending !== 'save' && editor.conflictVersion === undefined;
  const take = takes.find((item) => item.artifact_id === takeId) ?? takes[0];
  const takeOptions = takes.map((item, index) => ({
    value: item.artifact_id,
    label: `Take ${takes.length - index} · ${new Date(item.created_at).toLocaleString()} · ${item.artifact_id}`,
  }));

  React.useEffect(() => title.current?.focus(), []);
  React.useEffect(() => {
    if (!needsDecision) return;
    const prompt = (event: BeforeUnloadEvent) => {
      event.preventDefault();
      event.returnValue = '';
    };
    window.addEventListener('beforeunload', prompt);
    return () => window.removeEventListener('beforeunload', prompt);
  }, [needsDecision]);

  function close() {
    if (navigation) navigation.leave();
    else onClose();
  }

  function stay() {
    navigation?.stay();
    setClosing(false);
  }

  function reload() {
    if (needsDecision && !window.confirm('Discard local edits and open the current saved arrangement?')) return;
    editor.reload();
  }

  return (
    <section className="space-y-4 rounded-md border border-border bg-surface p-3 sm:p-4" aria-labelledby="section-audio-title">
      {(dataRouter || usesNextRouter) && <SectionNavigationGuard when={needsDecision} onBlock={setNavigation} />}
      <header className="flex flex-wrap items-start justify-between gap-3">
        <div className="min-w-0">
          <p className="m-0 text-sm text-text-muted">{projectTitle}</p>
          <h1 id="section-audio-title" ref={title} tabIndex={-1} className="m-0 break-words text-xl font-semibold text-text">
            {sectionTitle}
          </h1>
        </div>
        <Button onClick={() => needsDecision ? setClosing(true) : close()}>Close editor</Button>
      </header>
      <div className="flex flex-wrap items-center gap-2">
        {takes.length > 0 && <>
          <Select
            aria-label="Generated take" className="w-56 max-w-full"
            options={takeOptions} value={take?.artifact_id} onChange={setTakeId}
            disabled={!canEdit} popupMatchSelectWidth={false}
          />
          <Button disabled={!canEdit} onClick={() => take && void editor.addAudio(take)}>Add take</Button>
          <Button disabled={!canEdit} onClick={() => take && void editor.addAudio(take, true)}>Replace take</Button>
        </>}
        <input
          ref={fileInput} type="file" hidden accept=".wav,audio/wav,audio/x-wav"
          aria-label="Import WAV file"
          onChange={(event) => {
            const file = event.currentTarget.files?.[0];
            if (file) void editor.addAudio(file);
            event.currentTarget.value = '';
          }}
        />
        <Button disabled={!canEdit} onClick={() => fileInput.current?.click()}>Import WAV</Button>
        {editor.recording
          ? <>
              <Button onClick={editor.stopRecording}>Stop recording</Button>
              <output className="font-mono text-sm text-text-muted" aria-label="Recording duration" aria-live="off">
                {Math.floor(editor.recordingDurationMs / 1000)} s
              </output>
            </>
          : <Button disabled={!canEdit} onClick={() => void editor.recordTake()}>Record take</Button>}
      </div>
      <div className="flex flex-wrap items-center justify-between gap-3 border-y border-border py-2">
        <div className="min-w-0">
          <p className="m-0 break-words text-sm text-text-muted" role="status">
            {editor.operation || editor.status || (editor.dirty ? 'Unsaved edits' : '')}
          </p>
          {editor.error && <p className="m-0 break-words text-sm text-danger" role="alert">{editor.error}</p>}
        </div>
        <div className="flex flex-wrap gap-2">
          {editor.conflictVersion !== undefined
            ? <>
                <Button disabled={busy} onClick={reload}>Reload saved version</Button>
                {editor.dirty && <Button type="primary" disabled={!canSave} onClick={() => void editor.save(true)}>
                  Save over version {editor.conflictVersion}
                </Button>}
              </>
            : <Button type="primary" disabled={!canSave} onClick={() => void editor.save()}>
                {editor.pending === 'save' ? 'Retry save' : 'Save edits'}
              </Button>}
          <Button disabled={!canRender} onClick={() => void editor.renderMix()}>
            {editor.pending === 'mix' ? 'Retry render' : 'Render mix'}
          </Button>
          {!busy && !editor.ready && <Button onClick={reload}>Reload editor</Button>}
        </div>
      </div>
      <div ref={editor.host} hidden={!editor.ready} className="overflow-hidden rounded-md border border-border" />
      <SectionReadyAudio projectId={projectId} sectionId={sectionId} head={editor.readyState}
        takes={props.readyTakes ?? takes} mixes={mixes} latestMix={editor.mix ?? mixes[0]}
        preferredTakeId={matchingTake?.artifact_id} takeProvenance={props.takeProvenance}
        canChange={Boolean(props.readyEnabled)} disabled={!canEdit || editor.conflictVersion !== undefined}
        options={editor.readyOptions} onReadyChanged={editor.applyReadyState} onBusyChange={setSavingReady} />
      <Modal
        open={closing || navigation !== null}
        title="Leave section audio?"
        onCancel={savingToClose ? undefined : stay}
        closable={!savingToClose}
        keyboard={!savingToClose}
        footer={[
          <Button key="stay" disabled={savingToClose} onClick={stay}>Keep editing</Button>,
          <Button key="discard" danger disabled={savingToClose} onClick={close}>Discard</Button>,
          <Button key="save" type="primary" disabled={!canSave || editor.conflictVersion !== undefined} onClick={() => {
            setSavingToClose(true);
            void editor.save().then((saved) => { if (saved) close(); }).finally(() => setSavingToClose(false));
          }}>
            Save and close
          </Button>,
        ]}
      >
        <p>Save the section arrangement before leaving, or discard the edits in this editor.</p>
        {editor.operation && <p role="status">{editor.operation}</p>}
        {editor.error && <p role="alert" className="text-danger">{editor.error}</p>}
      </Modal>
    </section>
  );
}
