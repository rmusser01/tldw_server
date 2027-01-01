import { IMAGE_GENERATION_USER_MESSAGE_TYPE } from "@/utils/image-generation-chat"

type TimelineMessage = {
  messageType?: string
  message_type?: string
  clusterId?: string
}

type TimelineBlock =
  | { kind: "single"; index: number }
  | { kind: "compare"; clusterId: string; userIndex: number; assistantIndices: number[] }

export const resolveTimelineMessageType = (message: TimelineMessage) =>
  message.messageType ?? message.message_type

export function buildChatTimelineBlocks(
  messages: readonly TimelineMessage[],
  surface: "chat" | "model-playground"
): TimelineBlock[] {
  const blocks: TimelineBlock[] = []
  const groups = new Map<string, { hasParent: boolean; assistantIndices: number[] }>()

  messages.forEach((message, index) => {
    const type = surface === "chat" ? resolveTimelineMessageType(message) : message.messageType
    if (surface === "chat" && type === IMAGE_GENERATION_USER_MESSAGE_TYPE) return

    const id = message.clusterId
    let group = id ? groups.get(id) : undefined
    if (id && (type === "compare:user" || type === "compare:reply")) {
      if (!group) {
        group = { hasParent: false, assistantIndices: [] }
        groups.set(id, group)
      }
      if (type === "compare:reply") {
        group.assistantIndices.push(index)
      } else if (!group.hasParent) {
        group.hasParent = true
        // Later replies append to this block's array during the same traversal.
        blocks.push({
          kind: "compare",
          clusterId: id,
          userIndex: index,
          assistantIndices: group.assistantIndices
        })
      }
    }
    // Legacy rows before the first parent stay visible at their original position.
    if (!group?.hasParent) blocks.push({ kind: "single", index })
  })

  return blocks
}
