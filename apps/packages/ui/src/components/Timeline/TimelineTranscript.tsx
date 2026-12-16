import React from 'react'
import { useTranslation } from 'react-i18next'
import { ChatTranscriptLog, ChatTranscriptTurn } from '@/components/Common/ChatTranscriptLog'
import { MarkdownPreview } from '@/components/Common/MarkdownPreview'
import { useChatTurnSizes } from '@/hooks/useChatTurnSizes'
import type { TimelineGraph, TimelineNode } from '@/services/timeline'
import { useTimelineStore } from '@/store/timeline'
import { formatChatMessageAuthorName } from '@/utils/chat-model-label'
import { useTimelineHighlights } from './useTimelineHighlights'
import { TimelineMessageActions } from './NodeInfoPanel'

function MessageActions({ node }: { node: TimelineNode }) {
  const { t } = useTranslation('common')
  const [open, setOpen] = React.useState(false)
  const trigger = React.useRef<HTMLButtonElement>(null)
  return (
    <div
      className="mt-2 max-w-xs"
      onKeyDown={event => {
        if (!open || event.key !== 'Escape' || event.defaultPrevented || event.nativeEvent.isComposing) return
        event.preventDefault()
        event.stopPropagation()
        setOpen(false)
        trigger.current?.focus()
      }}
    >
      <button
        ref={trigger}
        type="button"
        aria-expanded={open}
        className="min-h-8 rounded-lg border border-border px-2 text-sm focus-visible:ring-2 focus-visible:ring-focus"
        onClick={() => setOpen(current => !current)}
      >
        {t('common:timeline.actions', { defaultValue: 'Message actions' })}
      </button>
      {open && <TimelineMessageActions node={node} />}
    </div>
  )
}

export const TimelineTranscript = React.memo(function TimelineTranscript({ graph }: { graph: TimelineGraph }) {
  const { t } = useTranslation('common')
  const sizes = useChatTurnSizes()
  const matches = useTimelineHighlights()
  const filtering = useTimelineStore(state => Boolean(state.searchQuery.trim()))
  // Keep chronological order, including replies collapsed in the graph.
  const turns = React.useMemo(() => graph.nodes.filter(node =>
    node.type !== 'root' && (!filtering || matches.has(node.id))
  ), [graph, filtering, matches])

  return (
    <ChatTranscriptLog
      messages={turns}
      label={t('common:timeline.transcript', { defaultValue: 'Timeline messages' })}
      isStreaming={false}
      stored
      className="h-full space-y-4 overflow-y-auto p-3"
    >
      {turns.map((node, index) => {
        const role = t(`common:chatSidebar.local.roles.${node.role}`, {
          defaultValue: node.role === 'user' ? 'You' : node.role === 'assistant' ? 'Assistant' : 'System'
        })
        const model = node.role === 'assistant' ? formatChatMessageAuthorName(node.model) : ''
        const name = node.role === 'assistant' ? formatChatMessageAuthorName(node.sender_name) : node.sender_name
        const speaker = [...new Set([role, name, model].filter(Boolean))].join(', ')
        const size = node.role === 'system' ? undefined : sizes[node.role]
        return (
          <ChatTranscriptTurn
            key={node.id}
            position={index + 1}
            total={turns.length}
            message={{ speaker, timestamp: node.timestamp }}
            className="min-w-0 border-b border-border pb-3 [overflow-wrap:anywhere]"
          >
            <p aria-hidden="true" className="text-sm font-semibold">{speaker}</p>
            {node.is_swipe && (
              <p className="text-xs text-text-muted">
                {t('common:timeline.alternative', { defaultValue: 'Alternative reply' })}
              </p>
            )}
            <MarkdownPreview
              content={node.content}
              searchQuery={matches.get(node.id)}
              nestHeadings
              size={size ? 'base' : 'sm'}
              className={size}
              allowExternalImages={false}
            />
            <MessageActions node={node} />
          </ChatTranscriptTurn>
        )
      })}
    </ChatTranscriptLog>
  )
})
