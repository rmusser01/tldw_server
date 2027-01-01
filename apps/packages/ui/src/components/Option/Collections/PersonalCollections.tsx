import React, { useEffect, useRef, useState } from 'react';
import { Button, Input } from 'antd';
import { PageShell } from '@/components/Common/PageShell';
import { useVerifiedChatOwner } from '@/hooks/useChatDraftOwner';
import { readHttpStatus } from '@/services/notification-lifecycle';
import type { ServicePromptRequestScope } from '@/services/tldw/domains/service-prompts';
import {
  getPersonalCollection,
  listPersonalCollections,
  savePersonalCollection,
  type CollectionRecord,
  type MemberDomain,
  type PersonalCollection,
} from '@/services/tldw/personal-collections';
import { newUuid } from '@/utils/uuid';

const domains = new Map<string, MemberDomain>([
  ['note', 'notes.note'],
  ['media', 'media.item'],
  ['conversation', 'chat.conversation'],
  ['bookmark', 'reading.bookmark'],
  ['capture', 'reading.bookmark'],
]);

type EditorProps = {
  base: PersonalCollection | null;
  busy: boolean;
  stale: boolean;
  onSave: (record: CollectionRecord) => void;
  onCancel: () => void;
  onReload: () => void;
};

function CollectionForm({ base, busy, stale, onSave, onCancel, onReload }: EditorProps) {
  const [record, setRecord] = useState<CollectionRecord>(
    () =>
      base?.record ?? {
        v: 1,
        name: '',
        description: '',
        created_at: new Date().toISOString(),
        archived: false,
        members: [],
      }
  );
  const [title, setTitle] = useState('');
  const [kind, setKind] = useState('note');
  const [object, setObject] = useState('');
  const [error, setError] = useState('');

  const add = () => {
    const domain = domains.get(kind.trim().toLowerCase());
    if (!title.trim() || !kind.trim()) {
      setError('Enter a member label and source type.');
      return;
    }
    if (
      object.trim() &&
      (!domain || !/^[A-Za-z0-9][A-Za-z0-9._:@+-]{0,511}$/.test(object.trim()))
    ) {
      setError('Choose note, media, conversation or bookmark and enter a portable object ID.');
      return;
    }
    setRecord({
      ...record,
      members: [
        ...record.members,
        {
          id: newUuid(),
          source_type: kind.trim(),
          title,
          created_at: new Date().toISOString(),
          target: domain && object.trim() ? { domain, object: object.trim() } : null,
        },
      ],
    });
    setError('');
    setTitle('');
    setObject('');
  };
  const move = (index: number, by: number) => {
    const members = [...record.members];
    members.splice(index + by, 0, members.splice(index, 1)[0]);
    setRecord({ ...record, members });
  };
  const submit = (event: React.FormEvent) => {
    event.preventDefault();
    if (title || object) {
      setError('Add the pending member or clear its fields before saving.');
      return;
    }
    if (!record.name.trim()) {
      setError('Enter a collection name.');
      return;
    }
    setError('');
    onSave(record);
  };
  return (
    <form onSubmit={submit}>
      <fieldset disabled={busy} className="space-y-5">
        <legend className="mb-3 font-medium">{base ? 'Edit collection' : 'New collection'}</legend>
        <div>
          <label htmlFor="pc-name" className="mb-1 block font-medium">
            Name
          </label>
          <Input
            id="pc-name"
            value={record.name}
            onChange={(e) => setRecord({ ...record, name: e.target.value })}
            required
          />
        </div>
        <div>
          <label htmlFor="pc-description" className="mb-1 block font-medium">
            Description
          </label>
          <Input.TextArea
            id="pc-description"
            value={record.description}
            onChange={(e) => setRecord({ ...record, description: e.target.value })}
            autoSize={{ minRows: 2, maxRows: 8 }}
          />
        </div>
        <section aria-labelledby="pc-members-heading">
          <h2 id="pc-members-heading" className="text-lg font-semibold">
            Members
          </h2>
          {record.members.length === 0 ? (
            <p className="text-text-muted">No members yet.</p>
          ) : (
            <ol
              aria-label="Members"
              className="my-2 divide-y divide-border rounded-lg border border-border"
            >
              {record.members.map((m, i) => (
                <li key={m.id} className="flex flex-wrap items-start justify-between gap-2 p-3">
                  <div className="min-w-0 break-words">
                    <span className="font-medium">
                      {i + 1}. {m.title || 'Untitled member'}
                    </span>
                    <div className="text-sm text-text-muted">
                      {m.source_type} ·{' '}
                      {m.target ? `${m.target.domain} · ${m.target.object}` : 'Unresolved'}
                    </div>
                  </div>
                  <div className="flex flex-wrap gap-1">
                    <Button
                      size="small"
                      aria-label={`Move ${m.title} up`}
                      disabled={i === 0}
                      onClick={() => move(i, -1)}
                    >
                      Up
                    </Button>
                    <Button
                      size="small"
                      aria-label={`Move ${m.title} down`}
                      disabled={i + 1 === record.members.length}
                      onClick={() => move(i, 1)}
                    >
                      Down
                    </Button>
                    <Button
                      size="small"
                      aria-label={`Remove ${m.title}`}
                      onClick={() =>
                        setRecord({
                          ...record,
                          members: record.members.filter((item) => item.id !== m.id),
                        })
                      }
                    >
                      Remove
                    </Button>
                  </div>
                </li>
              ))}
            </ol>
          )}
          <div className="mt-3 grid gap-3 rounded-lg border border-border bg-surface p-3 sm:grid-cols-2">
            <div>
              <label htmlFor="pc-label" className="mb-1 block">
                Member label
              </label>
              <Input id="pc-label" value={title} onChange={(e) => setTitle(e.target.value)} />
            </div>
            <div>
              <label htmlFor="pc-type" className="mb-1 block">
                Source type
              </label>
              <Input
                id="pc-type"
                value={kind}
                list="pc-types"
                onChange={(e) => setKind(e.target.value)}
              />
              <datalist id="pc-types">
                {[...domains.keys()].map((value) => (
                  <option key={value} value={value} />
                ))}
              </datalist>
            </div>
            <div className="sm:col-span-2">
              <label htmlFor="pc-target" className="mb-1 block">
                Portable object ID in your personal home (optional)
              </label>
              <Input id="pc-target" value={object} onChange={(e) => setObject(e.target.value)} />
            </div>
            <div>
              <Button onClick={add}>Add member</Button>
            </div>
          </div>
        </section>
        {error && (
          <p role="alert" className="text-danger">
            {error}
          </p>
        )}
        <div className="flex flex-wrap gap-2">
          <Button type="primary" htmlType="submit" disabled={stale}>
            Save collection
          </Button>
          {stale && <Button onClick={onReload}>Reload latest</Button>}
          <Button onClick={onCancel}>Discard edits</Button>
          {base && (
            <Button
              disabled={stale || record !== base.record || Boolean(title || object)}
              onClick={() => onSave({ ...base.record, archived: !base.record.archived })}
            >
              {base.record.archived ? 'Restore collection' : 'Archive collection'}
            </Button>
          )}
        </div>
      </fieldset>
    </form>
  );
}

function CollectionBrowser({
  scope,
  isCurrent,
}: {
  scope: ServicePromptRequestScope;
  isCurrent: () => boolean;
}) {
  const [page, setPage] = useState<Awaited<ReturnType<typeof listPersonalCollections>> | null>(
    null
  );
  const [offsets, setOffsets] = useState([0]);
  const offset = offsets[offsets.length - 1];
  const [refresh, setRefresh] = useState(0);
  const [editTarget, setEditTarget] = useState<PersonalCollection | string>();
  const base = typeof editTarget === 'object' ? editTarget : null;
  const [busy, setBusy] = useState(false);
  const [stale, setStale] = useState(false);
  const [notice, setNotice] = useState('');
  const acting = useRef(false);
  const browsing = editTarget === undefined;

  useEffect(() => {
    if (!browsing) return;
    const controller = new AbortController();
    setPage(null);
    listPersonalCollections(scope, offset, controller.signal)
      .then((result) => {
        if (isCurrent() && !controller.signal.aborted) setPage(result);
      })
      .catch(() => {
        if (isCurrent() && !controller.signal.aborted)
          setNotice('Couldn’t load personal collections. Choose Refresh to retry.');
      });
    return () => controller.abort();
  }, [scope, isCurrent, offset, refresh, browsing]);

  const run = async (operation: () => Promise<void>) => {
    if (acting.current || !isCurrent()) return;
    acting.current = true;
    setBusy(true);
    setNotice('');
    try {
      await operation();
    } catch (e) {
      if (!isCurrent()) return;
      const status = readHttpStatus(e);
      if (status === 409) {
        setStale(true);
        setNotice(
          typeof editTarget === 'string'
            ? 'This draft ID already has a saved collection. Reload it to review the current version.'
            : 'Another edit was saved. Your draft is here. Reload the latest version to continue.'
        );
      } else if (status === 404) {
        setNotice('This collection is no longer available.');
      } else if (status === 422) {
        setNotice(
          'The server could not accept these collection fields. Check their values and sizes.'
        );
      } else {
        setNotice('Couldn’t finish the request. Check your server connection.');
      }
    } finally {
      acting.current = false;
      if (isCurrent()) setBusy(false);
    }
  };
  const open = (id: string) =>
    run(async () => {
      const result = await getPersonalCollection(scope, id);
      if (isCurrent()) {
        setEditTarget(result);
        setStale(false);
      }
    });
  const save = (record: CollectionRecord) =>
    run(async () => {
      if (editTarget === undefined) return;
      await savePersonalCollection(scope, editTarget, record);
      if (isCurrent()) {
        setEditTarget(undefined);
        setNotice('Collection saved.');
      }
    });
  return (
    <>
      {notice && (
        <p role="status" className="mb-3 text-sm">
          {notice}
        </p>
      )}
      {browsing ? (
        <section aria-label="Collection list">
          <div className="mb-4 flex flex-wrap gap-2">
            <Button
              type="primary"
              disabled={busy}
              onClick={() => {
                setNotice('');
                setStale(false);
                setEditTarget(newUuid());
              }}
            >
              New collection
            </Button>
            <Button
              disabled={busy}
              onClick={() => {
                setNotice('');
                setRefresh((n) => n + 1);
              }}
            >
              Refresh
            </Button>
          </div>
          {!page && !notice && <p role="status">Loading collections…</p>}
          {page && !page.total && <p className="text-text-muted">No personal collections yet.</p>}
          <ul className="divide-y divide-border">
            {page?.items.map((row) => (
              <li key={row.id} className="py-3">
                <button
                  type="button"
                  disabled={busy}
                  className="break-words text-left font-semibold text-primary hover:underline"
                  onClick={() => open(row.id)}
                >
                  {row.record.name}
                </button>
                <p className="text-sm text-text-muted">
                  {row.record.archived ? 'Archived' : 'Active'} · {row.record.members.length}{' '}
                  {row.record.members.length === 1 ? 'member' : 'members'}
                </p>
                {row.record.description && (
                  <p className="line-clamp-2 whitespace-pre-wrap break-words">
                    {row.record.description}
                  </p>
                )}
              </li>
            ))}
          </ul>
          {page && (offset + page.items.length < page.total || offset > 0) && (
            <div className="mt-4 flex items-center gap-2">
              <Button disabled={busy || !offset} onClick={() => setOffsets(offsets.slice(0, -1))}>
                Previous page
              </Button>
              <span>
                {offset + 1}–{offset + page.items.length} of {page.total}
              </span>
              <Button
                disabled={busy || !page.items.length || offset + page.items.length >= page.total}
                onClick={() => setOffsets([...offsets, offset + page.items.length])}
              >
                Next page
              </Button>
            </div>
          )}
        </section>
      ) : (
        <CollectionForm
          key={base?.revision ?? 'new'}
          base={base}
          busy={busy}
          stale={stale}
          onSave={save}
          onReload={() => open(typeof editTarget === 'string' ? editTarget : editTarget.id)}
          onCancel={() => {
            setEditTarget(undefined);
            setNotice('');
          }}
        />
      )}
    </>
  );
}

export function PersonalCollections() {
  const owner = useVerifiedChatOwner({ verifyBrowserPrincipal: true });
  return (
    <PageShell className="py-6" maxWidthClassName="max-w-3xl">
      <h1 className="mb-5 text-2xl font-semibold text-text">Personal collections</h1>
      {owner.requestScope ? (
        <CollectionBrowser
          key={owner.ownerKey}
          scope={owner.requestScope}
          isCurrent={owner.isCurrent}
        />
      ) : owner.verificationState === 'error' ? (
        <Button onClick={owner.retryVerification}>Retry account verification</Button>
      ) : (
        <p role="status">Checking your account…</p>
      )}
    </PageShell>
  );
}
