import { getTutorialsForRoute } from "@/tutorials"
import type { GuidePoint } from "@/store/tutorials"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { normalizeChatModelId } from "@/utils/chat-model-availability"
import {
  parseProviderQualifiedModelSelection,
  resolveApiProviderForModel
} from "@/utils/resolve-api-provider"
import { isElementAvailable, resolveTargetElement } from "./tutorial-target"

type Question = {
  pathname: string
  completedTutorialIds: string[]
  model: string
  question: string
  translate: (key: string, fallback: string) => string
  signal: AbortSignal
}

/** Only authored strings and request-local codes leave the browser. */
export async function askGuide({
  pathname,
  completedTutorialIds,
  model,
  question,
  translate,
  signal
}: Question) {
  const targets = getTutorialsForRoute(pathname, { completedTutorialIds }).flatMap(
    (tutorial) =>
      tutorial.steps.flatMap((step, stepIndex) => {
        const element = resolveTargetElement(step.target)
        if (!element || !isElementAvailable(element)) return []
        return [{ tutorialId: tutorial.id, stepIndex, step, element }]
      })
  )
  if (!targets.length) throw new Error("No visible guide targets")
  const choices = targets.map(({ step }, index) => ({
    id: "t" + (index + 1),
    title: translate(step.titleKey, step.titleFallback),
    help: translate(step.contentKey, step.contentFallback)
  }))
  const provider = await resolveApiProviderForModel({ modelId: model })
  signal.throwIfAborted()
  const response = await tldwClient.createChatCompletion(
    {
      model: normalizeChatModelId(parseProviderQualifiedModelSelection(model).modelId),
      api_provider: provider,
      stream: false,
      save_to_db: false,
      tool_choice: "none",
      max_tokens: 350,
      messages: [
        {
          role: "system",
          content: [
            "You are a friendly page guide. Answer in the user's language using only the supplied controls.",
            "Return one JSON object with target (one offered id, or null if none fits), message (plain text up to 420 characters), and expression (happy, thinking or explaining).",
            "Give one helpful next step. Never invent controls, links or actions. You cannot operate the page.",
            JSON.stringify(choices)
          ].join("\n")
        },
        { role: "user", content: question }
      ]
    },
    { signal, timeoutMs: 45000 }
  )
  const data = await response.json()
  signal.throwIfAborted()
  const raw: unknown = data?.choices?.[0]?.message?.content
  if (typeof raw !== "string" || raw.length > 2048)
    throw new Error("Invalid guide reply")
  const reply = JSON.parse(
    raw.trim().replace(/^```(?:json)?\s*([\s\S]*?)\s*```$/i, "$1")
  )
  if (
    !reply ||
    typeof reply.message !== "string" ||
    !reply.message.trim() ||
    reply.message.length > 420 ||
    !["happy", "thinking", "explaining"].includes(reply.expression)
  ) {
    throw new Error("Invalid guide message")
  }
  const message: string = reply.message.trim()
  if (reply.target === null) return { message }
  const selected = targets[choices.findIndex((choice) => choice.id === reply.target)]
  if (
    !selected ||
    !isElementAvailable(selected.element) ||
    resolveTargetElement(selected.step.target) !== selected.element
  ) {
    throw new Error("Guide target unavailable")
  }
  const point: GuidePoint = {
    element: selected.element,
    stepIndex: selected.stepIndex,
    message,
    expression: reply.expression
  }
  return { message, point, tutorialId: selected.tutorialId }
}
