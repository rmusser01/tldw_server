import Link from "next/link"

export default function AgentChatPage() {
  return (
    <section className="mx-auto max-w-xl space-y-4 p-6">
      <h1 className="text-xl font-semibold text-text">Agent Chat</h1>
      <p className="text-sm text-text-muted">
        Open ACP Playground to start an agent session on a server that supports ACP.
        Local workspace chat runs in the tldw browser extension’s side panel.
      </p>
      <Link
        href="/acp-playground"
        className="inline-flex rounded-md bg-primary px-4 py-2 text-sm font-medium text-white focus-visible:outline focus-visible:outline-2"
      >
        Open ACP Playground
      </Link>
    </section>
  )
}
