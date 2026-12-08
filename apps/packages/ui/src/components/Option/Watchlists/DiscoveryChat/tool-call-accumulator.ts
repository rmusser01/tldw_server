import type { ChatCompletionToolCall } from "@/services/tldw/TldwApiClient"
import { preserveGoogleToolCallSignature } from "@/utils/chat-tools"

export type AccumulatedToolCall = {
  id: string
  chatName: string
  rawArguments: string
  parsedArguments: Record<string, unknown> | null
  parseError: string | null
  assistantToolCall: ChatCompletionToolCall
}

type InternalToolCallSlot = {
  index: number
  call: ChatCompletionToolCall
  rawArguments: string
  seededFromAnthropicInput: boolean
}

const isRecord = (value: unknown): value is Record<string, unknown> =>
  typeof value === "object" && value !== null && !Array.isArray(value)

const readGoogleThoughtSignature = (
  source: Record<string, unknown> | null | undefined
): unknown => {
  if (!source) return undefined
  const extraContent = isRecord(source.extra_content)
    ? source.extra_content
    : undefined
  const google = isRecord(extraContent?.google) ? extraContent.google : undefined
  return (
    google?.thought_signature ??
    google?.thoughtSignature ??
    source.thought_signature ??
    source.thoughtSignature
  )
}

const parseToolArguments = (
  rawArguments: string
): { parsedArguments: Record<string, unknown> | null; parseError: string | null } => {
  const trimmed = rawArguments.trim()
  if (trimmed.length === 0) {
    return { parsedArguments: {}, parseError: null }
  }
  try {
    const decoded: unknown = JSON.parse(rawArguments)
    if (!isRecord(decoded)) {
      return {
        parsedArguments: null,
        parseError: "Tool arguments must decode to a JSON object"
      }
    }
    return { parsedArguments: decoded, parseError: null }
  } catch (error) {
    return {
      parsedArguments: null,
      parseError:
        error instanceof Error ? error.message : "Invalid JSON tool arguments"
    }
  }
}

export class ToolCallDeltaAccumulator {
  private readonly slots = new Map<number, InternalToolCallSlot>()
  private readonly idToSlot = new Map<string, number>()
  private nextSequentialIndex = 0

  private getOrCreateSlot(options: {
    index?: unknown
    id?: unknown
    fallbackIndex?: number
  }): InternalToolCallSlot {
    const cleanId =
      typeof options.id === "string" && options.id.trim().length > 0
        ? options.id.trim()
        : null

    let slotIndex: number
    if (
      typeof options.index === "number" &&
      Number.isInteger(options.index) &&
      options.index >= 0
    ) {
      slotIndex = options.index
    } else if (cleanId && this.idToSlot.has(cleanId)) {
      slotIndex = this.idToSlot.get(cleanId)!
    } else if (
      typeof options.fallbackIndex === "number" &&
      Number.isInteger(options.fallbackIndex) &&
      options.fallbackIndex >= 0 &&
      !this.slots.has(options.fallbackIndex)
    ) {
      slotIndex = options.fallbackIndex
    } else {
      while (this.slots.has(this.nextSequentialIndex)) {
        this.nextSequentialIndex += 1
      }
      slotIndex = this.nextSequentialIndex
      this.nextSequentialIndex += 1
    }

    if (slotIndex >= this.nextSequentialIndex) {
      this.nextSequentialIndex = slotIndex + 1
    }

    let slot = this.slots.get(slotIndex)
    if (!slot) {
      slot = {
        index: slotIndex,
        call: {
          id: cleanId ?? "",
          type: "function",
          function: {
            name: "",
            arguments: ""
          }
        },
        rawArguments: "",
        seededFromAnthropicInput: false
      }
      this.slots.set(slotIndex, slot)
    }

    if (cleanId) {
      slot.call.id = cleanId
      this.idToSlot.set(cleanId, slotIndex)
    }

    return slot
  }

  private applyOpenAiDeltaCalls(deltas: unknown[]): void {
    deltas.forEach((entry, fallbackIndex) => {
      if (!isRecord(entry)) return
      const slot = this.getOrCreateSlot({
        index: entry.index,
        id: entry.id,
        fallbackIndex
      })

      preserveGoogleToolCallSignature(
        slot.call,
        readGoogleThoughtSignature(entry)
      )

      const fn = isRecord(entry.function) ? entry.function : null
      if (!fn) return

      preserveGoogleToolCallSignature(slot.call, readGoogleThoughtSignature(fn))

      if (typeof fn.name === "string") {
        slot.call.function.name += fn.name
      }
      if (typeof fn.arguments === "string") {
        slot.rawArguments += fn.arguments
      } else if (isRecord(fn.arguments)) {
        slot.rawArguments = JSON.stringify(fn.arguments)
      }
    })
  }

  private applyCompleteOpenAiCalls(calls: unknown[]): void {
    calls.forEach((entry, arrayIndex) => {
      if (!isRecord(entry)) return
      const slot = this.getOrCreateSlot({
        index: entry.index,
        id: entry.id,
        fallbackIndex: arrayIndex
      })

      preserveGoogleToolCallSignature(
        slot.call,
        readGoogleThoughtSignature(entry)
      )

      const fn = isRecord(entry.function) ? entry.function : null
      if (!fn) return

      preserveGoogleToolCallSignature(slot.call, readGoogleThoughtSignature(fn))

      if (typeof fn.name === "string" && fn.name.trim().length > 0) {
        slot.call.function.name = fn.name
      }
      if (typeof fn.arguments === "string") {
        slot.rawArguments = fn.arguments
      } else if (isRecord(fn.arguments)) {
        slot.rawArguments = JSON.stringify(fn.arguments)
      }
    })
  }

  private applyAnthropicChunk(record: Record<string, unknown>): void {
    if (
      record.type === "content_block_start" &&
      isRecord(record.content_block) &&
      record.content_block.type === "tool_use"
    ) {
      const block = record.content_block
      const slot = this.getOrCreateSlot({
        index: record.index,
        id: block.id
      })
      if (typeof block.name === "string") {
        slot.call.function.name = block.name
      }
      preserveGoogleToolCallSignature(
        slot.call,
        readGoogleThoughtSignature(block) ?? readGoogleThoughtSignature(record)
      )
      if (isRecord(block.input) && Object.keys(block.input).length > 0) {
        slot.rawArguments = JSON.stringify(block.input)
        slot.seededFromAnthropicInput = true
      }
      return
    }

    if (
      record.type === "content_block_delta" &&
      isRecord(record.delta) &&
      record.delta.type === "input_json_delta" &&
      typeof record.delta.partial_json === "string"
    ) {
      const slot = this.getOrCreateSlot({ index: record.index })
      if (slot.seededFromAnthropicInput) {
        slot.rawArguments = ""
        slot.seededFromAnthropicInput = false
      }
      slot.rawArguments += record.delta.partial_json
      return
    }

    if (Array.isArray(record.content)) {
      for (const block of record.content) {
        if (!isRecord(block) || block.type !== "tool_use") continue
        const slot = this.getOrCreateSlot({ id: block.id })
        if (typeof block.name === "string" && block.name.trim().length > 0) {
          slot.call.function.name = block.name
        }
        preserveGoogleToolCallSignature(
          slot.call,
          readGoogleThoughtSignature(block)
        )
        if (isRecord(block.input)) {
          slot.rawArguments =
            Object.keys(block.input).length > 0
              ? JSON.stringify(block.input)
              : ""
        } else if (typeof block.input === "string") {
          slot.rawArguments = block.input
        }
      }
    }
  }

  private applyGeminiCandidateParts(parts: unknown[]): void {
    for (const part of parts) {
      if (!isRecord(part) || !isRecord(part.functionCall)) continue
      const fnCall = part.functionCall
      const slot = this.getOrCreateSlot({ id: fnCall.id })

      preserveGoogleToolCallSignature(
        slot.call,
        readGoogleThoughtSignature(part) ?? readGoogleThoughtSignature(fnCall)
      )

      if (typeof fnCall.name === "string" && fnCall.name.trim().length > 0) {
        slot.call.function.name = fnCall.name
      }
      if (typeof fnCall.args === "string") {
        slot.rawArguments = fnCall.args
      } else if (isRecord(fnCall.args)) {
        slot.rawArguments = JSON.stringify(fnCall.args)
      }
    }
  }

  feedChunk(chunk: unknown): void {
    if (!isRecord(chunk)) return

    const firstChoice =
      Array.isArray(chunk.choices) && isRecord(chunk.choices[0])
        ? chunk.choices[0]
        : null
    if (firstChoice) {
      if (
        isRecord(firstChoice.delta) &&
        Array.isArray(firstChoice.delta.tool_calls)
      ) {
        this.applyOpenAiDeltaCalls(firstChoice.delta.tool_calls)
      }
      if (
        isRecord(firstChoice.message) &&
        Array.isArray(firstChoice.message.tool_calls)
      ) {
        this.applyCompleteOpenAiCalls(firstChoice.message.tool_calls)
      }
    }

    this.applyAnthropicChunk(chunk)

    const firstCandidate =
      Array.isArray(chunk.candidates) && isRecord(chunk.candidates[0])
        ? chunk.candidates[0]
        : null
    const candidateContent = isRecord(firstCandidate?.content)
      ? firstCandidate.content
      : null
    if (candidateContent && Array.isArray(candidateContent.parts)) {
      this.applyGeminiCandidateParts(candidateContent.parts)
    }
  }

  hasCalls(): boolean {
    for (const slot of this.slots.values()) {
      if (slot.call.function.name.trim().length > 0) {
        return true
      }
    }
    return false
  }

  finalize(): AccumulatedToolCall[] {
    const orderedSlots = [...this.slots.values()]
      .filter((slot) => slot.call.function.name.trim().length > 0)
      .sort((left, right) => left.index - right.index)

    return orderedSlots.map((slot) => {
      const id =
        typeof slot.call.id === "string" && slot.call.id.trim().length > 0
          ? slot.call.id.trim()
          : `call_${slot.index}`
      const chatName = slot.call.function.name.trim()
      const rawArguments = slot.rawArguments
      const { parsedArguments, parseError } = parseToolArguments(rawArguments)

      const assistantToolCall: ChatCompletionToolCall = {
        id,
        type: "function",
        function: {
          name: chatName,
          arguments: rawArguments.trim().length > 0 ? rawArguments : "{}"
        },
        ...(slot.call.extra_content
          ? { extra_content: slot.call.extra_content }
          : {})
      }

      return {
        id,
        chatName,
        rawArguments,
        parsedArguments,
        parseError,
        assistantToolCall
      }
    })
  }
}
