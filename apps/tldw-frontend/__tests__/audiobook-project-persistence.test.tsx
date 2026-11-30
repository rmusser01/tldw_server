import 'fake-indexeddb/auto';
import { Blob as NodeBlob, Buffer } from 'node:buffer';
import { QueryClient, QueryClientProvider } from '@tanstack/react-query';
import { act, renderHook } from '@testing-library/react';
import React from 'react';
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest';
import {
  AUDIOBOOK_STORAGE_CAP_BYTES,
  createEmptyProject,
  serializeChapters,
  serializeLegacyAudiobookProjectForMigration,
  storeChapterAudio,
} from '@/db/dexie/audiobook-projects';
import { db } from '@/db/dexie/schema';
import { useCurrentProject } from '@/hooks/useAudiobookProjects';
import { useAudiobookStudioStore, type AudioChapter } from '@/store/audiobook-studio';

// Use the real Dexie schema in place of the global test-suite table stubs.
vi.mock('@/db/dexie/schema', async (importActual) => await importActual());

const audio = (text: string) => new NodeBlob([text], { type: 'audio/mpeg' }) as unknown as Blob;

function chapter(id: string, text?: string): AudioChapter {
  return {
    id,
    title: id,
    content: 'Narration for ' + id,
    order: 0,
    voiceConfig: {},
    status: 'completed',
    audioDuration: 12,
    ...(text === undefined ? {} : { audioBlob: audio(text) }),
  };
}

function openProject(id: string | null, chapters: AudioChapter[]) {
  useAudiobookStudioStore.setState({
    currentProjectId: id,
    chapters,
    projectTitle: id ?? 'Untitled',
    projectAuthor: 'Author',
  });
  const client = new QueryClient();
  return renderHook(() => useCurrentProject(), {
    wrapper: ({ children }) => (
      <QueryClientProvider client={client}>{children}</QueryClientProvider>
    ),
  });
}

async function occupyBytes(sizeBytes: number) {
  // Blob parts share immutable storage, so the fixture has the real byte size at low memory cost.
  const block = new NodeBlob([new Uint8Array(1024 * 1024)]);
  const parts = Array<NodeBlob>(Math.floor(sizeBytes / block.size)).fill(block);
  parts.push(block.slice(0, sizeBytes % block.size));
  const blob = new NodeBlob(parts, { type: 'audio/mpeg' }) as unknown as Blob;
  await db.audiobookChapterAssets.put({
    id: 'other-asset',
    projectId: 'other-project',
    chapterId: 'other',
    createdAt: 1,
    mimeType: 'audio/mpeg',
    sizeBytes: blob.size,
    blob,
  });
}

async function savedAudio(id: string, chapterId: string) {
  const project = await db.audiobookProjects.get(id);
  const asset = await db.audiobookChapterAssets.get(project!.chapterAudioAssetIds[chapterId]);
  return asset?.blob.text();
}

describe('audiobook project persistence', () => {
  beforeEach(async () => {
    await Promise.all([db.audiobookProjects.clear(), db.audiobookChapterAssets.clear()]);
    useAudiobookStudioStore.setState({ currentProjectId: null, chapters: [] });
    vi.stubGlobal(
      'URL',
      class extends URL {
        static createObjectURL() {
          return 'blob:playable-chapter';
        }
        static revokeObjectURL() {}
      }
    );
  });
  afterEach(() => {
    vi.restoreAllMocks();
    vi.unstubAllGlobals();
  });

  it.each([3, 64])(
    'a title-only save writes and reads no audio bodies across %i restored chapters',
    async (count) => {
      const chapters = Array.from({ length: count }, (_, i) =>
        chapter('chapter-' + i, 'recording-' + i)
      );
      const view = openProject('book', chapters);
      await act(async () => {
        await view.result.current.saveProject();
        await view.result.current.loadProject('book');
      });
      const original = await db.audiobookProjects.get('book');
      const core = db.audiobookChapterAssets.core;
      const writes = vi.spyOn(core, 'mutate');
      const fetchRows = vi.spyOn(core, 'query');
      const fetchOne = vi.spyOn(core, 'get');
      const fetchMany = vi.spyOn(core, 'getMany');
      const fullScans = vi.spyOn(db.audiobookChapterAssets, 'toArray');
      act(() => useAudiobookStudioStore.getState().setProjectTitle('Edited title'));
      await act(async () => {
        await view.result.current.saveProject();
      });
      expect(writes.mock.calls).toHaveLength(0);
      expect(fullScans).not.toHaveBeenCalled();
      expect(fetchRows.mock.calls.filter(([request]) => request.values)).toHaveLength(0);
      expect(fetchOne).not.toHaveBeenCalled();
      expect(fetchMany).not.toHaveBeenCalled();
      expect((await db.audiobookProjects.get('book'))?.chapterAudioAssetIds).toEqual(
        original?.chapterAudioAssetIds
      );
      await act(async () => {
        await view.result.current.loadProject('book');
      });
      expect(
        await Promise.all(
          useAudiobookStudioStore.getState().chapters.map((item) => item.audioBlob!.text())
        )
      ).toEqual(chapters.map((_, i) => 'recording-' + i));
    }
  );
  it('writes just the replaced chapter once, including a replacement with the same byte length', async () => {
    const view = openProject('book', [
      chapter('one', 'one'),
      chapter('two', 'two'),
      chapter('three', 'three'),
    ]);
    await act(async () => {
      await view.result.current.saveProject();
      await view.result.current.loadProject('book');
    });
    const ids = (await db.audiobookProjects.get('book'))!.chapterAudioAssetIds;
    const writes = vi.spyOn(db.audiobookChapterAssets.core, 'mutate');
    act(() => useAudiobookStudioStore.getState().updateChapter('two', { audioBlob: audio('TWO') }));
    await act(async () => {
      await view.result.current.saveProject();
    });
    const rows = writes.mock.calls.flatMap(([r]) =>
      r.type === 'put' || r.type === 'add' ? r.values : []
    );
    expect(rows.map((row) => row.id)).toEqual([ids.two]);
    writes.mockClear();
    await act(async () => {
      await view.result.current.saveProject();
    });
    expect(writes).not.toHaveBeenCalled();
    await act(async () => {
      await view.result.current.loadProject('book');
    });
    expect(
      await Promise.all(useAudiobookStudioStore.getState().chapters.map((c) => c.audioBlob!.text()))
    ).toEqual(['one', 'TWO', 'three']);
  });
  it('repairs a vanished stored asset from the loaded audio without rewriting its neighbors', async () => {
    const view = openProject('book', [chapter('first', 'one'), chapter('second', 'two')]);
    await act(async () => {
      await view.result.current.saveProject();
      await view.result.current.loadProject('book');
    });
    const ids = (await db.audiobookProjects.get('book'))!.chapterAudioAssetIds;
    await db.audiobookChapterAssets.delete(ids.second);
    const writes = vi.spyOn(db.audiobookChapterAssets.core, 'mutate');
    await act(async () => {
      await view.result.current.saveProject();
    });
    const rows = writes.mock.calls.flatMap(([r]) =>
      r.type === 'put' || r.type === 'add' ? r.values : []
    );
    expect(rows.map((row) => row.chapterId)).toEqual(['second']);
    expect(await savedAudio('book', 'first')).toBe('one');
    expect(await savedAudio('book', 'second')).toBe('two');
  });

  it('keeps the independent replacement when a stale reader autosaves only project metadata', async () => {
    const view = openProject('book', [chapter('one', 'old')]);
    await act(async () => {
      await view.result.current.saveProject();
      await view.result.current.loadProject('book');
    });
    const original = (await db.audiobookProjects.get('book'))!.chapterAudioAssetIds.one;
    act(() => useAudiobookStudioStore.getState().setProjectTitle('Concurrent title'));
    await act(async () => {
      await Promise.all([
        storeChapterAudio('book', 'one', audio('NEW')),
        view.result.current.saveProject(),
      ]);
    });
    expect((await db.audiobookProjects.get('book'))?.chapterAudioAssetIds.one).toBe(original);
    expect(await savedAudio('book', 'one')).toBe('NEW');
  });
  it.each([undefined, null])(
    'opens legacy pending chapters with an absent (%s) asset map',
    async (map) => {
      const project = {
        ...createEmptyProject(),
        id: 'legacy-unlinked',
        chapters: [{ ...serializeChapters([chapter('one')])[0], status: 'pending' as const }],
      };
      if (map === undefined) delete (project as Partial<typeof project>).chapterAudioAssetIds;
      else Object.assign(project, { chapterAudioAssetIds: map });
      await db.audiobookProjects.put(project);
      const view = openProject(null, []);
      await act(async () => {
        expect(await view.result.current.loadProject(project.id)).toBe(true);
      });
      expect(useAudiobookStudioStore.getState().chapters[0]).toMatchObject({
        id: 'one',
        status: 'pending',
      });
      await act(async () => {
        await view.result.current.saveProject();
      });
      expect((await db.audiobookProjects.get(project.id))?.chapterAudioAssetIds).toEqual({});
    }
  );

  it('retains generated audio on quota failure and saves playable chapters after space is freed', async () => {
    await occupyBytes(AUDIOBOOK_STORAGE_CAP_BYTES - 3);
    const chapters = [chapter('first', 'one'), chapter('second', 'two')];
    const view = openProject('new', chapters);
    await expect(view.result.current.saveProject()).rejects.toThrow(
      /200 MiB|storage.*(cap|limit)/i
    );
    expect(await db.audiobookProjects.get('new')).toBeUndefined();
    expect(await db.audiobookChapterAssets.where('projectId').equals('new').count()).toBe(0);
    expect(useAudiobookStudioStore.getState().chapters[1].audioBlob).toBe(chapters[1].audioBlob);

    await db.audiobookChapterAssets.delete('other-asset');
    await act(async () => {
      expect(await view.result.current.saveProject()).toBe('new');
    });
    act(() => useAudiobookStudioStore.getState().setChapters([]));
    await act(async () => {
      expect(await view.result.current.loadProject('new')).toBe(true);
    });
    const restored = useAudiobookStudioStore.getState().chapters;
    expect(await Promise.all(restored.map((item) => item.audioBlob?.text()))).toEqual([
      'one',
      'two',
    ]);
    expect(restored.map((item) => item.audioUrl)).toEqual([
      'blob:playable-chapter',
      'blob:playable-chapter',
    ]);
  });

  it('rejects the first save at a full cap without assigning a project ID or dropping the audio', async () => {
    await occupyBytes(AUDIOBOOK_STORAGE_CAP_BYTES);
    const generated = chapter('one', 'recording');
    const view = openProject(null, [generated]);
    await expect(view.result.current.saveProject()).rejects.toMatchObject({
      name: 'QuotaExceededError',
    });
    expect(useAudiobookStudioStore.getState().currentProjectId).toBeNull();
    expect(useAudiobookStudioStore.getState().chapters[0].audioBlob).toBe(generated.audioBlob);
    expect(await db.audiobookProjects.count()).toBe(0);
    expect(await db.audiobookChapterAssets.count()).toBe(1);
  });

  it('replaces equal-size audio at capacity and keeps the last playable copy on a failed larger replacement', async () => {
    // A mono, 8 kHz PCM WAV header followed by four unsigned 8-bit samples.
    const header = Buffer.from(
      'UklGRigAAABXQVZFZm10IBAAAAABAAEAQB8AAEAfAAABAAgAZGF0YQQAAAA=',
      'base64'
    );
    const wav = (sample: number) =>
      new NodeBlob([header, Uint8Array.of(128, sample, 128, 116)], {
        type: 'audio/wav',
      }) as unknown as Blob;
    const original = wav(136);
    const replacement = wav(140);
    const view = openProject('book', [{ ...chapter('one'), audioBlob: original }]);
    await act(async () => {
      await view.result.current.saveProject();
    });
    await occupyBytes(AUDIOBOOK_STORAGE_CAP_BYTES - original.size);
    act(() =>
      useAudiobookStudioStore
        .getState()
        .setChapters([{ ...chapter('one'), audioBlob: replacement }])
    );
    await act(async () => {
      await view.result.current.saveProject();
    });
    act(() => {
      useAudiobookStudioStore.getState().setProjectTitle('Unsaved title');
      useAudiobookStudioStore
        .getState()
        .setChapters([chapter('one', 'x'.repeat(original.size + 1))]);
    });
    await expect(view.result.current.saveProject()).rejects.toThrow();
    expect((await db.audiobookProjects.get('book'))?.title).toBe('book');
    await act(async () => {
      await view.result.current.loadProject('book');
    });
    const [restored] = useAudiobookStudioStore.getState().chapters;
    expect(restored.status).toBe('completed');
    expect(restored.audioBlob?.type).toBe('audio/wav');
    expect(new Uint8Array(await restored.audioBlob!.arrayBuffer())).toEqual(
      new Uint8Array(await replacement.arrayBuffer())
    );
    expect(restored.audioUrl).toBe('blob:playable-chapter');
  });

  it('does not publish a completed chapter containing an empty audio blob', async () => {
    const view = openProject('empty', [chapter('one', '')]);
    await expect(view.result.current.saveProject()).rejects.toThrow(/regenerate/i);
    expect(await db.audiobookProjects.get('empty')).toBeUndefined();
    expect(await db.audiobookChapterAssets.count()).toBe(0);
  });

  it('keeps the chapter asset ID and playable bytes when a direct replacement cannot be stored', async () => {
    const first = await storeChapterAudio('book', 'one', audio('old'));
    await occupyBytes(AUDIOBOOK_STORAGE_CAP_BYTES - 3);
    expect(await storeChapterAudio('book', 'one', audio('new'))).toEqual(first);
    expect(await storeChapterAudio('book', 'one', audio('too large'))).toEqual({
      stored: false,
      assetId: null,
    });
    expect(await storeChapterAudio('book', 'one', audio(''))).toEqual({
      stored: false,
      assetId: null,
    });
    expect(await (await db.audiobookChapterAssets.get(first.assetId!))?.blob.text()).toBe('new');
  });

  it('keeps a durable chapter and its creation time when only its project metadata changes', async () => {
    const view = openProject('book', [chapter('one', 'audio')]);
    await act(async () => {
      await view.result.current.saveProject();
    });
    const before = await db.audiobookProjects.get('book');
    await occupyBytes(AUDIOBOOK_STORAGE_CAP_BYTES - 5);
    act(() => {
      useAudiobookStudioStore.getState().setProjectTitle('Edited title');
      useAudiobookStudioStore.getState().setChapters([chapter('one')]);
    });
    await act(async () => {
      await view.result.current.saveProject();
    });
    expect(await db.audiobookProjects.get('book')).toMatchObject({
      title: 'Edited title',
      createdAt: before!.createdAt,
      chapterAudioAssetIds: before!.chapterAudioAssetIds,
      status: 'completed',
    });
    expect(await savedAudio('book', 'one')).toBe('audio');
  });

  it('rolls back replacement bytes when saving the project row fails', async () => {
    const view = openProject('book', [chapter('one', 'original')]);
    await act(async () => {
      await view.result.current.saveProject();
    });
    act(() => useAudiobookStudioStore.getState().setChapters([chapter('one', 'replacement')]));
    vi.spyOn(db.audiobookProjects, 'put').mockRejectedValueOnce(
      new Error('IndexedDB write failed')
    );
    await expect(view.result.current.saveProject()).rejects.toThrow('IndexedDB write failed');
    expect(await savedAudio('book', 'one')).toBe('original');
    await act(async () => {
      await view.result.current.saveProject();
    });
    expect(await savedAudio('book', 'one')).toBe('replacement');
  });

  it('serializes concurrent saves against the shared capacity', async () => {
    await occupyBytes(AUDIOBOOK_STORAGE_CAP_BYTES - 3);
    const view = openProject('draft', [chapter('one', 'new')]);
    let results!: PromiseSettledResult<string>[];
    await act(async () => {
      results = await Promise.allSettled([
        view.result.current.saveProject('a'),
        view.result.current.saveProject('b'),
      ]);
    });
    expect(results.filter((result) => result.status === 'fulfilled')).toHaveLength(1);
    expect(await db.audiobookProjects.count()).toBe(1);
    expect(await db.audiobookChapterAssets.count()).toBe(2);
  });

  it('restores and migrates only playable completed chapters in legacy projects', async () => {
    const project = {
      ...createEmptyProject(),
      id: 'legacy',
      status: 'completed' as const,
      chapters: serializeChapters([chapter('valid'), chapter('dangling'), chapter('unlinked')]),
      chapterAudioAssetIds: { valid: 'audio-id', dangling: 'absent' },
      totalDuration: 36,
    };
    await db.audiobookProjects.put(project);
    await db.audiobookChapterAssets.put({
      id: 'audio-id',
      projectId: project.id,
      chapterId: 'valid',
      mimeType: 'audio/mpeg',
      sizeBytes: 3,
      blob: audio('old'),
      createdAt: 1,
    });
    const view = openProject('legacy', []);
    await act(async () => {
      expect(await view.result.current.loadProject('legacy')).toBe(true);
    });
    const restored = useAudiobookStudioStore.getState().chapters;
    expect(restored.map((item) => item.status)).toEqual(['completed', 'pending', 'pending']);
    expect(restored.map((item) => item.audioDuration)).toEqual([12, undefined, undefined]);
    const migration = await serializeLegacyAudiobookProjectForMigration('legacy');
    expect(migration.status).toBe('in_progress');
    expect(migration.total_duration).toBe(12);
    expect(migration.chapter_audio_asset_ids).toEqual({ valid: 'audio-id' });
    expect(migration.chapters.map((item) => item.status)).toEqual([
      'completed',
      'pending',
      'pending',
    ]);
  });
});
