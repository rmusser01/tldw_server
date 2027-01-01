import React from 'react';
import { fireEvent, render, screen, waitFor, within } from '@testing-library/react';
import { beforeEach, describe, expect, it, vi } from 'vitest';
import { PersonalCollections } from '../PersonalCollections';
import { bgRequest } from '@/services/background-proxy';
import { isServicePromptRequestPath } from '@/services/tldw/service-prompt-scope-error';
import type { PersonalCollection } from '@/services/tldw/personal-collections';

vi.mock('@/services/background-proxy', () => ({ bgRequest: vi.fn() }));

const scope = {
  config: { serverUrl: 'https://home.test', authMode: 'multi-user' as const },
  userId: 41,
};
const owner = {
  requestScope: scope,
  ownerKey: 'account-41',
  verificationState: 'ready',
  isCurrent: () => true,
};
let activeOwner = owner;
vi.mock('@/hooks/useChatDraftOwner', () => ({ useVerifiedChatOwner: () => activeOwner }));

const path = '/api/v1/personal-collections';
const id = '1efdc03a-ad7f-4044-9f45-b600650ff846';
let saved: PersonalCollection | undefined;

const click = (name: string) => fireEvent.click(screen.getByRole('button', { name }));
const fill = (label: string, value: string) =>
  fireEvent.change(screen.getByLabelText(label), { target: { value } });

beforeEach(() => {
  activeOwner = owner;
  saved = undefined;
  vi.mocked(bgRequest)
    .mockReset()
    .mockImplementation(async (request) => {
      expect(isServicePromptRequestPath(request.path, request.method)).toBe(true);
      expect(request.servicePromptConfig).toMatchObject({
        serverUrl: scope.config.serverUrl,
        expectedUserId: 41,
      });
      if (request.method === 'GET') {
        return request.path === path + '/' + id
          ? structuredClone(saved)
          : { total: saved ? 1 : 0, items: saved ? [structuredClone(saved)] : [] };
      }
      const body = request.body as {
        record: PersonalCollection['record'];
        expected_revision?: number;
      };
      if (request.method === 'PUT' && body.expected_revision !== saved?.revision) {
        throw Object.assign(new Error('Revision conflict'), { status: 409 });
      }
      saved = { id, revision: (saved?.revision ?? 0) + 1, record: structuredClone(body.record) };
      return structuredClone(saved);
    });
});

describe('Personal collections', () => {
  it('retries a lost create response with one draft UUID and allocates another UUID for a separate draft', async () => {
    const records = new Map<string, PersonalCollection>();
    const posts: { creation_id?: string; record: PersonalCollection['record'] }[] = [];
    vi.mocked(bgRequest).mockImplementation(async (request) => {
      if (request.method === 'GET') return { total: records.size, items: [...records.values()] };
      const body = request.body as (typeof posts)[number];
      posts.push(structuredClone(body));
      const key = body.creation_id ?? `unkeyed-${posts.length}`;
      if (!records.has(key))
        records.set(key, { id: key, revision: 1, record: structuredClone(body.record) });
      if (posts.length === 1) throw new Error('Connection lost after commit');
      return records.get(key);
    });
    render(<PersonalCollections />);
    await screen.findByText('No personal collections yet.');
    click('New collection');
    fill('Name', 'Fieldwork');
    click('Save collection');
    await screen.findByText('Couldn’t finish the request. Check your server connection.');
    click('Save collection');
    await screen.findByText('Collection saved.');
    expect(posts[0].creation_id).toMatch(/^[0-9a-f]{8}-[0-9a-f-]{27}$/);
    expect(posts[1]).toEqual(posts[0]);
    expect(records.size).toBe(1);

    click('New collection');
    fill('Name', 'Fieldwork');
    click('Save collection');
    await screen.findByText('Collection saved.');
    expect(posts[2].creation_id).toBeTruthy();
    expect(posts[2].creation_id).not.toBe(posts[0].creation_id);
    expect(records.size).toBe(2);
  });

  it('creates, reopens, reorders, removes and archives the same collection', async () => {
    render(<PersonalCollections />);
    await screen.findByText('No personal collections yet.');
    click('New collection');
    fill('Name', 'Fieldwork');
    fill('Description', 'Two sources');
    fill('Member label', 'Interview');
    click('Add member');
    fill('Source type', 'media');
    fill('Member label', 'Recording');
    click('Add member');
    click('Move Recording up');
    const members = within(screen.getByRole('list', { name: 'Members' })).getAllByRole('listitem');
    expect(members[0].textContent).toContain('Recording');
    expect(members[1].textContent).toContain('Interview');
    click('Save collection');
    await screen.findByRole('button', { name: 'Fieldwork' });
    expect(saved?.record.members.map((m) => m.title)).toEqual(['Recording', 'Interview']);
    expect(saved?.record.members.every((m) => m.target === null)).toBe(true);
    click('Fieldwork');
    await screen.findByDisplayValue('Fieldwork');
    const kept = saved?.record.members[1].id;
    fill('Name', 'Project notes');
    click('Remove Recording');
    click('Save collection');
    await screen.findByRole('button', { name: 'Project notes' });
    expect(saved?.record.members.map((m) => m.id)).toEqual([kept]);
    click('Project notes');
    await screen.findByDisplayValue('Project notes');
    click('Archive collection');
    await waitFor(() => expect(saved?.record.archived).toBe(true));
    click('Project notes');
    await screen.findByDisplayValue('Project notes');
    click('Restore collection');
    await waitFor(() => expect(saved?.record.archived).toBe(false));
  });

  it('retains draft edits on a stale save and reloads the current revision on request', async () => {
    saved = {
      id,
      revision: 1,
      record: {
        v: 1,
        name: 'Drafts',
        description: '',
        archived: false,
        created_at: '2026-12-01T00:00:00Z',
        members: [],
      },
    };
    render(<PersonalCollections />);
    fireEvent.click(await screen.findByRole('button', { name: 'Drafts' }));
    await screen.findByDisplayValue('Drafts');
    fill('Name', 'Local name');
    saved = { ...saved, revision: 2, record: { ...saved.record, name: 'Other device' } };
    click('Save collection');
    await screen.findByRole('button', { name: 'Reload latest' });
    expect(screen.getByLabelText<HTMLInputElement>('Name').value).toBe('Local name');
    expect(saved.record.name).toBe('Other device');
    click('Reload latest');
    await screen.findByDisplayValue('Other device');
  });

  it('opens the committed draft by its UUID when a changed create retry conflicts', async () => {
    let committed: PersonalCollection | undefined;
    vi.mocked(bgRequest).mockImplementation(async (request) => {
      if (request.method === 'GET') {
        if (committed && request.path === path + '/' + committed.id)
          return structuredClone(committed);
        return { total: 0, items: [] };
      }
      if (!committed) {
        const body = request.body as { creation_id: string; record: PersonalCollection['record'] };
        committed = { id: body.creation_id, revision: 1, record: structuredClone(body.record) };
        throw new Error('Connection lost after commit');
      }
      throw Object.assign(new Error('Creation conflict'), { status: 409 });
    });
    render(<PersonalCollections />);
    await screen.findByText('No personal collections yet.');
    click('New collection');
    fill('Name', 'First name');
    click('Save collection');
    await screen.findByText('Couldn’t finish the request. Check your server connection.');
    fill('Name', 'Changed after lost reply');
    click('Save collection');
    await screen.findByRole('button', { name: 'Reload latest' });
    expect(screen.getByDisplayValue('Changed after lost reply')).toBeTruthy();
    click('Reload latest');
    await screen.findByDisplayValue('First name');
  });

  it('clears a private draft and reads the new account after switching users', async () => {
    const { rerender } = render(<PersonalCollections />);
    await screen.findByText('No personal collections yet.');
    click('New collection');
    fill('Name', 'Private draft');
    activeOwner = { ...owner, ownerKey: 'account-42', requestScope: { ...scope, userId: 42 } };
    vi.mocked(bgRequest).mockResolvedValueOnce({ total: 0, items: [] });
    rerender(<PersonalCollections />);
    await screen.findByText('No personal collections yet.');
    expect(screen.queryByDisplayValue('Private draft')).toBeNull();
    expect(vi.mocked(bgRequest).mock.lastCall?.[0].servicePromptConfig?.expectedUserId).toBe(42);
  });

  it('advances by actual item counts and returns to each previous starting offset', async () => {
    const starts: number[] = [];
    const names = ['A', 'B', 'C', 'D'];
    vi.mocked(bgRequest).mockImplementation(async (request) => {
      const offset = Number(
        new URL(request.path, scope.config.serverUrl).searchParams.get('offset')
      );
      starts.push(offset);
      return {
        total: 4,
        items: names.slice(offset, offset + (offset === 0 ? 2 : 1)).map((name) => ({
          id: name,
          revision: 1,
          record: { name, description: '', members: [], archived: false },
        })),
      };
    });
    render(<PersonalCollections />);
    await screen.findByRole('button', { name: 'A' });
    for (const [button, row] of [
      ['Next page', 'C'],
      ['Next page', 'D'],
      ['Previous page', 'C'],
      ['Previous page', 'A'],
    ]) {
      click(button);
      await screen.findByRole('button', { name: row });
    }
    expect(starts).toEqual([0, 2, 3, 2, 0]);
  });
});
