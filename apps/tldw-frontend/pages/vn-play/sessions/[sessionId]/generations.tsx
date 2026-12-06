import dynamic from 'next/dynamic';
import Link from 'next/link';
import { useRouter } from 'next/router';

const VNPlayWorkspace = dynamic(() => import('@web/components/vn-play/VNPlayWorkspace'), { ssr: false });

export default function VNPlayGenerationInspectorRoute() {
  const router = useRouter();
  if (!router.isReady) return <p role="status">Loading session...</p>;

  const raw = router.query.sessionId;
  const sessionId = typeof raw === 'string' && /^\d+$/.test(raw) ? Number(raw) : 0;
  if (!Number.isSafeInteger(sessionId) || sessionId < 1) {
    return (
      <main className="space-y-3 p-6">
        <p role="status">Invalid session ID.</p>
        <Link className="text-primary hover:underline" href="/vn-play">Back to sessions</Link>
      </main>
    );
  }

  return (
    <VNPlayWorkspace
      key={sessionId}
      generationInspectorRoute
      initialSessionId={sessionId}
      onInspectSession={(id) => { void router.push(`/vn-play/sessions/${id}/generations`); }}
    />
  );
}
