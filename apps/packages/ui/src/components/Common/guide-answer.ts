import { getTutorialsForRoute } from "@/tutorials"
import type { GuidePoint } from "@/store/tutorials"
import { tldwClient } from "@/services/tldw/TldwApiClient"
import { resolveServicePromptScope } from "@/services/service-prompts"
import { normalizeChatModelId } from "@/utils/chat-model-availability"
import {
  parseProviderQualifiedModelSelection,
  resolveApiProviderForModel
} from "@/utils/resolve-api-provider"
import { resolveGuideTarget } from "./tutorial-target"

type Question = {
  pathname: string
  completedTutorialIds: string[]
  model: string
  question: string
  translate: (key: string, fallback: string) => string
  signal: AbortSignal
}

/** llama.cpp blocks tool_choice and accepts GBNF through extra_body.
 * Quote each JSON string again as a grammar literal. Never interpolate a question.
 */
function guideGrammar(labels: string[]) {
  const alternatives = labels.map((label) => JSON.stringify(JSON.stringify(label)))
  return [
    'root ::= "{\\"target\\": " target ", \\"message\\": " message ", \\"expression\\": " expression "}"',
    "target ::= " + [...alternatives, '"null"'].join(" | "),
    'message ::= "\\"" ([^"\\\\\\x00-\\x1f] | "\\\\" ["\\\\/bfnrt])+ "\\""',
    'expression ::= "\\"happy\\"" | "\\"thinking\\"" | "\\"explaining\\""'
  ].join("\n")
}

/** Only authored strings and request-local codes accompany the question. */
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
        const element = resolveGuideTarget(step)
        if (!element) return []
        return [{ tutorialId: tutorial.id, stepIndex, step, element }]
      })
  )
  if (!targets.length) throw new Error("No visible guide targets")
  const choices = targets.map(({ step }, index) => ({
    id: "t" + (index + 1),
    title: translate(step.titleKey, step.titleFallback),
    help: step.pointHelp
      ? translate(step.pointHelp.key, step.pointHelp.fallback)
      : translate(step.contentKey, step.contentFallback)
  }))
  const requestScope = await resolveServicePromptScope({ signal })
  const provider = await resolveApiProviderForModel({ modelId: model })
  signal.throwIfAborted()
  const llama = provider === "llama.cpp"
  // Small models match descriptive labels better than arbitrary codes. Keep
  // them unique even if two different tutorials use the same title.
  const unique = new Set(choices.map((choice) => choice.title)).size === choices.length
  const labels = choices.map(({ title, id }) =>
    llama ? (unique ? title : id + " " + title) : id
  )
  const prompt = llama
    ? [
        "You are a page guide. Select the control that best matches the user request. Return its exact title as target or null if unrelated. Write a short answer in the user's language explaining how to use that control. Never invent controls or actions.",
        ...choices.map(({ help }, index) => labels[index] + ": " + help)
      ]
    : [
        "You are a friendly page guide. Answer in the user's language using only the supplied controls.",
        "Return one JSON object with target (one offered id, or null if none fits), message (plain text up to 420 characters), and expression (happy, thinking or explaining).",
        "Give one helpful next step. Never invent controls, links or actions. You cannot operate the page.",
        JSON.stringify(choices)
      ]
  const response = await tldwClient.createChatCompletion(
    {
      model: normalizeChatModelId(parseProviderQualifiedModelSelection(model).modelId),
      api_provider: provider,
      stream: false,
      save_to_db: false,
      ...(llama
        ? {
            extra_body: {
              grammar: guideGrammar(labels),
              // Thinking templates can consume the constrained JSON as reasoning,
              // leaving message.content empty. Only guide requests opt out.
              chat_template_kwargs: { enable_thinking: false }
            },
            temperature: 0
          }
        : {}),
      max_tokens: 350,
      messages: [
        { role: "system", content: prompt.join("\n") },
        { role: "user", content: `Question: ${question}` }
      ]
    },
    { signal, timeoutMs: 45000, requestScope }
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
  const selected = targets[labels.indexOf(reply.target)]
  if (!selected || resolveGuideTarget(selected.step) !== selected.element) {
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
