/**
 * Timeline Graph Builder Service
 *
 * Builds a directed acyclic graph (DAG) from chat conversation data
 * for visualization in the timeline view.
 *
 * Key concepts:
 * - Nodes represent messages in conversations
 * - Edges represent parent-child relationships
 * - Corresponding turns shared across conversation branches merge into single nodes
 * - Swipes (multiple AI responses to same parent) shown as expandable node groups
 */

import { isReasoningStarted, removeReasoning } from '@/libs/reasoning'
import { resolveStoredReplyModel } from '@/utils/chat-model-label'
import { Message, HistoryInfo } from '@/db/dexie/types'
import { db } from '@/db/dexie/schema'

// ============================================================================
// Types
// ============================================================================

export type TimelineNodeType = 'root' | 'message' | 'swipe'

export type TimelineNode = {
  id: string
  type: TimelineNodeType
  depth: number
  content: string
  role: 'user' | 'assistant' | 'system'
  timestamp: number
  history_ids: string[]       // Which conversations contain this node
  message_ids: string[]       // Original message IDs (can be multiple if merged)
  is_current: boolean         // Is this the currently viewed message
  sender_name?: string
  model?: string
  has_swipes: boolean         // Does this node have alternative responses
  swipe_count: number         // Number of swipes/alternatives
  is_swipe: boolean           // Is this node itself a swipe (not primary path)
  parent_message_id?: string  // For building tree structure
}

export type TimelineEdge = {
  id: string
  source: string             // Source node ID
  target: string             // Target node ID
  history_ids: string[]      // Which conversations this edge belongs to
  is_swipe_edge: boolean     // Is this edge to a swipe node
}

export type TimelineGraph = {
  nodes: TimelineNode[]
  edges: TimelineEdge[]
  root_id: string            // The conversation tree root ID
  current_history_id: string // Currently viewed conversation
}

export type SwipeGroup = {
  parent_message_id: string
  messages: Message[]        // All messages sharing same parent
  active_index: number       // Currently displayed swipe (0 = primary)
}

// ============================================================================
// Graph Builder Class
// ============================================================================

export class TimelineGraphBuilder {
  /**
   * Build graph for current conversation and all its branches (same root_id)
   * This is the primary method - scoped to current conversation tree only
   */
  async buildGraphForConversation(historyId: string): Promise<TimelineGraph> {
    // 1. Get the current conversation to find its root_id
    const currentHistory = await db.chatHistories.get(historyId)
    if (!currentHistory) {
      throw new Error(`Conversation ${historyId} not found`)
    }

    // Use root_id if available, otherwise this conversation is the root
    const rootId = currentHistory.root_id || historyId

    // 2. Get all conversations in this tree (same root_id)
    const relatedHistories = await this.getConversationTree(rootId)

    // 3. Get all messages from all related conversations
    const allMessages = await this.getAllMessagesFromHistories(
      relatedHistories.map(h => h.id)
    )

    // 4. Build the graph structure
    const graph = this.buildGraph(
      allMessages,
      relatedHistories,
      rootId,
      historyId
    )

    return graph
  }

  /**
   * Get all conversations that share the same root_id
   */
  private async getConversationTree(rootId: string): Promise<HistoryInfo[]> {
    // Get conversations where root_id matches
    const byRootId = await db.chatHistories
      .where('root_id')
      .equals(rootId)
      .toArray()

    // Also get the root conversation itself (may have root_id === id)
    const rootConv = await db.chatHistories.get(rootId)

    const conversations = [...byRootId]
    if (rootConv && !conversations.find(c => c.id === rootConv.id)) {
      conversations.push(rootConv)
    }

    return conversations
  }

  /**
   * Get all messages from multiple conversation histories
   */
  private async getAllMessagesFromHistories(
    historyIds: string[]
  ): Promise<Message[]> {
    const messageArrays = await Promise.all(
      historyIds.map((historyId) =>
        db.messages
          .where("history_id")
          .equals(historyId)
          .toArray()
      )
    )
    const allMessages: Message[] = messageArrays.flat()

    // Sort by timestamp to maintain order
    return allMessages.sort((a, b) => a.createdAt - b.createdAt)
  }

  /**
   * Build the graph from messages and conversations
   */
  private buildGraph(
    messages: Message[],
    histories: HistoryInfo[],
    rootId: string,
    currentHistoryId: string
  ): TimelineGraph {
    const nodes: TimelineNode[] = []
    const edges: TimelineEdge[] = []

    // Track node ID -> node for O(1) lookups
    const nodeById = new Map<string, TimelineNode>()

    // Track message ID -> node ID mapping (for deduplication)
    const messageToNodeMap = new Map<string, string>()

    const sharedTurns = new Map<string, {
      nodes: TimelineNode[]
      occurrences: Map<string, number>
    }>()

    // Pre-build a map for O(1) parent lookups when computing depth
    const messageById = new Map<string, Message>()
    for (const msg of messages) {
      messageById.set(msg.id, msg)
    }

    // Create root node
    const rootNode: TimelineNode = {
      id: 'root',
      type: 'root',
      depth: 0,
      content: '',
      role: 'system',
      timestamp: messages.length > 0 ? Math.min(...messages.map(m => m.createdAt)) : Date.now(),
      history_ids: histories.map(h => h.id),
      message_ids: [],
      is_current: false,
      sender_name: 'Conversation Start',
      has_swipes: false,
      swipe_count: 0,
      is_swipe: false
    }
    nodes.push(rootNode)
    nodeById.set(rootNode.id, rootNode)

    // Group messages by parent_message_id to identify swipes
    const swipeGroups = this.identifySwipeGroups(messages)

    // Process messages to build nodes
    for (const message of messages) {
      // Compute depth (distance from root)
      const depth = this.computeDepth(message, messageById) + 1

      const model = message.role === 'assistant'
        ? resolveStoredReplyModel(message)
        : message.modelName || message.modelId
      // Match the nth copy in each branch. Two turns from one history need
      // separate keyboard stops and action targets even if their text matches.
      const key = JSON.stringify([depth, message.role, message.name, model, message.content.trim()])
      let group = sharedTurns.get(key)
      if (!group) {
        group = { nodes: [], occurrences: new Map() }
        sharedTurns.set(key, group)
      }
      const occurrence = group.occurrences.get(message.history_id) ?? 0
      group.occurrences.set(message.history_id, occurrence + 1)
      const existingNode = group.nodes[occurrence]
      if (existingNode) {
        existingNode.message_ids.push(message.id)
        existingNode.history_ids.push(message.history_id)
        existingNode.is_current ||= message.history_id === currentHistoryId
        messageToNodeMap.set(message.id, existingNode.id)
        continue
      }

      // Check if this is a swipe (non-primary response to same parent)
      const isSwipe = this.isSwipeMessage(message, swipeGroups)

      // Create new node
      const nodeId = `node-${message.id}`
      const node: TimelineNode = {
        id: nodeId,
        type: isSwipe ? 'swipe' : 'message',
        depth,
        content: message.role === 'assistant' && isReasoningStarted(message.content)
          ? removeReasoning(message.content)
          : message.content,
        role: message.role as 'user' | 'assistant' | 'system',
        timestamp: message.createdAt,
        history_ids: [message.history_id],
        message_ids: [message.id],
        is_current: message.history_id === currentHistoryId,
        sender_name: message.name,
        model,
        has_swipes: this.hasSwipes(message.id, swipeGroups),
        swipe_count: this.getSwipeCount(message.id, swipeGroups),
        is_swipe: isSwipe,
        parent_message_id: message.parent_message_id || undefined
      }

      nodes.push(node)
      nodeById.set(nodeId, node)
      messageToNodeMap.set(message.id, nodeId)
      group.nodes.push(node)
    }

    // Track edge ID -> edge for O(1) lookups
    const edgeById = new Map<string, TimelineEdge>()

    // Build edges
    for (const message of messages) {
      const targetNodeId = messageToNodeMap.get(message.id)
      if (!targetNodeId) continue

      let sourceNodeId: string

      if (message.parent_message_id) {
        // Edge from parent message
        sourceNodeId = messageToNodeMap.get(message.parent_message_id) || 'root'
      } else {
        // No parent - connect to root
        sourceNodeId = 'root'
      }

      // Check if edge already exists (from merged nodes)
      const edgeId = `edge-${sourceNodeId}-${targetNodeId}`
      const existingEdge = edgeById.get(edgeId)

      if (!existingEdge) {
        const targetNode = nodeById.get(targetNodeId)
        const edge: TimelineEdge = {
          id: edgeId,
          source: sourceNodeId,
          target: targetNodeId,
          history_ids: [message.history_id],
          is_swipe_edge: targetNode?.is_swipe || false
        }
        edges.push(edge)
        edgeById.set(edgeId, edge)
        continue
      }

      // Add history_id to existing edge
      if (!existingEdge.history_ids.includes(message.history_id)) {
        existingEdge.history_ids.push(message.history_id)
      }
    }

    return {
      nodes,
      edges,
      root_id: rootId,
      current_history_id: currentHistoryId
    }
  }

  /**
   * Compute the depth of a message in the conversation tree
   */
  private computeDepth(
    message: Message,
    messageById: Map<string, Message>
  ): number {
    let depth = 0
    let currentMsg = message
    const visited = new Set<string>()

    while (currentMsg.parent_message_id) {
      if (visited.has(currentMsg.id)) {
        console.warn('Cycle detected in message chain:', currentMsg.id)
        break
      }
      visited.add(currentMsg.id)
      const parent = currentMsg.parent_message_id
        ? messageById.get(currentMsg.parent_message_id)
        : undefined
      if (!parent) break
      depth++
      currentMsg = parent
    }

    return depth
  }

  /**
   * Identify groups of messages that are swipes (same parent, different responses)
   */
  private identifySwipeGroups(messages: Message[]): Map<string, SwipeGroup> {
    const groups = new Map<string, SwipeGroup>()

    // Group messages by parent_message_id
    for (const message of messages) {
      const parentId = message.parent_message_id || 'root'

      if (!groups.has(parentId)) {
        groups.set(parentId, {
          parent_message_id: parentId,
          messages: [],
          active_index: 0
        })
      }

      groups.get(parentId)!.messages.push(message)
    }

    // Only keep groups with multiple messages (actual swipes)
    for (const [key, group] of groups.entries()) {
      if (group.messages.length <= 1) {
        groups.delete(key)
      } else {
        // Sort by timestamp - first one is "primary"
        group.messages.sort((a, b) => a.createdAt - b.createdAt)
      }
    }

    return groups
  }

  /**
   * Check if a message is a swipe (not the primary response to its parent)
   */
  private isSwipeMessage(
    message: Message,
    swipeGroups: Map<string, SwipeGroup>
  ): boolean {
    const parentId = message.parent_message_id || 'root'
    const group = swipeGroups.get(parentId)

    if (!group || group.messages.length <= 1) {
      return false
    }

    // First message in group (by timestamp) is primary, rest are swipes
    return group.messages[0].id !== message.id
  }

  /**
   * Check if a message has swipes (alternative responses)
   */
  private hasSwipes(
    messageId: string,
    swipeGroups: Map<string, SwipeGroup>
  ): boolean {
    const group = swipeGroups.get(messageId)
    return group ? group.messages.length > 1 : false
  }

  /**
   * Get the number of swipes for a message
   */
  private getSwipeCount(
    messageId: string,
    swipeGroups: Map<string, SwipeGroup>
  ): number {
    const group = swipeGroups.get(messageId)
    return group ? group.messages.length - 1 : 0  // -1 because first is primary
  }
}

// ============================================================================
// Singleton Export
// ============================================================================

export const timelineGraphBuilder = new TimelineGraphBuilder()
