import React, { useEffect, useId, useState } from 'react';
import { Button } from '@web/components/ui/Button';
import type { useVNGenerationRecovery } from '@web/hooks/useVNGenerationRecovery';
import { ApiError } from '@web/lib/api';
import { getVNAssetOperations } from '@web/lib/api/vnAssets';
import type { VNAssetOperations } from '@web/types/vn-assets';

type Props = Pick<ReturnType<typeof useVNGenerationRecovery>, 'captureCurrent' | 'isCurrent'>;

function OperationsTable({ caption, headings, rows }: {
  caption: string;
  headings: string[];
  rows: Array<Array<string | number>>;
}) {
  return (
    <div className="overflow-x-auto">
      <table className="w-full whitespace-nowrap text-left tabular-nums [&_td]:p-2 [&_th]:p-2">
        <caption className="text-left font-semibold">{caption}</caption>
        <thead><tr>{headings.map((title) => <th key={title} scope="col">{title}</th>)}</tr></thead>
        <tbody>
          {rows.map((row) => (
            <tr key={row[0]} className="border-t border-border">
              {row.map((cell, index) => <td key={headings[index]}>{cell}</td>)}
            </tr>
          ))}
        </tbody>
      </table>
    </div>
  );
}

function OperationsSummary({ data }: { data: VNAssetOperations }) {
  return (
    <>
      <p>Local workers are {data.local_workers_enabled ? 'enabled' : 'disabled'}. This setting does not indicate queue health.</p>
      <OperationsTable
        caption="Server-wide VN queues"
        headings={['Queue', 'Health', 'Queued', 'Active', 'Failed', 'Diagnostic']}
        rows={data.queues.map((q) => [
          q.queue, q.health, q.queued, q.active, q.failed, q.diagnostic?.replace(/_/g, ' ') ?? '—',
        ])}
      />
      <OperationsTable
        caption="Storage for your account, including retained packs"
        headings={['Review status', 'Files', 'Registered bytes']}
        rows={[
          ...Object.entries(data.by_review_status).map(([status, usage]) => [
            status, usage.file_count, usage.registered_bytes,
          ]),
          ['Total', data.file_count, data.registered_bytes],
        ]}
      />
      {data.cleanup_history.length ? (
        <OperationsTable
          caption="Recent cleanups for your account (up to 20)"
          headings={['Audit', 'Pack', 'Updated', 'Status', 'Files deleted', 'Bytes reclaimed', 'Blocked']}
          rows={data.cleanup_history.map((entry) => [
            entry.audit_id, entry.pack_id, entry.updated_at, entry.status.replace(/_/g, ' '),
            entry.files_deleted, entry.reclaimed_bytes, entry.blocked_count,
          ])}
        />
      ) : <p>No cleanup history for your account.</p>}
    </>
  );
}

export default function OperationsPanel({ captureCurrent, isCurrent }: Props) {
  const id = useId();
  const [expanded, setExpanded] = useState(false);
  const [revision, setRevision] = useState(0);
  const [result, setResult] = useState<VNAssetOperations | string | null>(null);

  useEffect(() => {
    if (!expanded) return;
    const capture = captureCurrent();
    if (!capture) {
      setResult('Verify your account before loading operations.');
      return;
    }
    const controller = new AbortController();
    const current = () => !controller.signal.aborted && isCurrent(capture);
    getVNAssetOperations({ signal: controller.signal }).then((snapshot) => {
      if (current()) setResult(snapshot);
    }).catch((error: unknown) => {
      if (!current()) return;
      setResult(error instanceof ApiError && error.status === 403
        ? 'Administrator access is required to view operations.'
        : 'Could not load operations. Try reloading.');
    });
    return () => controller.abort();
  }, [captureCurrent, expanded, isCurrent, revision]);

  return (
    <section className="rounded-md border border-border bg-surface p-3 text-sm">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <Button type="button" size="sm" variant="secondary" aria-expanded={expanded} aria-controls={id}
          onClick={() => { setResult(null); setExpanded(!expanded); }}>
          {expanded ? 'Hide' : 'Show'} operator panel (admin)
        </Button>
        {expanded && (
          <Button type="button" size="sm" variant="secondary" disabled={result === null}
            onClick={() => { setResult(null); setRevision((value) => value + 1); }}>
            Reload operations
          </Button>
        )}
      </div>
      <div id={id} hidden={!expanded}>
        {expanded && (
          <div className="mt-3 grid gap-4">
            {result === null ? <p role="status">Loading operations…</p>
              : typeof result === 'string' ? <p role="alert">{result}</p>
              : <OperationsSummary data={result} />}
          </div>
        )}
      </div>
    </section>
  );
}
