import { skipToken, useQuery } from "@tanstack/react-query"
import { Button, Card, Modal, Spin } from "antd"
import { useState } from "react"
import { Alert } from "@/components/ui/primitives/Alert"
import { sharingKeys } from "@/hooks/useSharing"
import { listLinkedChatbooks, readLinkedChatbook } from "@/services/linked-chatbooks"

const libraryKey = [...sharingKeys.sharedWithMe(), "chatbooks"] as const

export function LinkedChatbooks() {
  const [selectedId, setSelectedId] = useState<number | null>(null)

  const library = useQuery({
    queryKey: libraryKey,
    queryFn: ({ signal }) => listLinkedChatbooks(signal),
    gcTime: 0
  })
  const selection = library.data?.items.find((item) => item.link_id === selectedId)
  const preview = useQuery({
    queryKey: [...libraryKey, selection?.link_id, "preview"],
    queryFn: selection ? ({ signal }) => readLinkedChatbook(selection.link_id, signal) : skipToken,
    gcTime: 0,
    retry: false
  })
  if (library.isError) return <Alert variant="error" title={library.error.message} />
  if (!library.data?.items.length) return null
  return (
    <Card title="Shared Chatbooks">
      <ul aria-label="Shared Chatbooks" className="m-0 list-none divide-y divide-border p-0">
        {library.data.items.map((item) => (
          <li key={item.link_id} className="flex items-center justify-between gap-3 py-2">
            <span>{item.name}</span>
            <Button aria-label={`Preview ${item.name}`} onClick={() => setSelectedId(item.link_id)}>Preview</Button>
          </li>
        ))}
      </ul>
      {selection && (
        <Modal open title={selection.name} onCancel={() => setSelectedId(null)} footer={
          <Button onClick={() => setSelectedId(null)}>Close preview</Button>
        }>
          {preview.isFetching ? <Spin aria-label="Loading Chatbook preview" /> : preview.isError ? (
            <Alert variant="error" title={preview.error.message} />
          ) : preview.data ? (
            <>
              {preview.data.name !== selection.name && <h3>{preview.data.name}</h3>}
              {preview.data.description && <p>{preview.data.description}</p>}
              <ul>{Object.entries(preview.data.content_counts).map(([kind, count]) => (
                <li key={kind}>{kind}: {count}</li>
              ))}</ul>
            </>
          ) : null}
        </Modal>
      )}
    </Card>
  )
}
