"""Static definitions, validation, rendering, and resolution for Service Prompts."""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass
from string import Formatter
from types import MappingProxyType
from typing import TYPE_CHECKING, Literal

from tldw_Server_API.app.core.exceptions import (
    ServicePromptCorruptOverride,
    ServicePromptValidationError,
    UnknownServicePromptDefinition,
)

if TYPE_CHECKING:
    from tldw_Server_API.app.core.DB_Management.Prompts_DB import PromptsDatabase


_MAX_PART_CODE_POINTS = 20_000
_FIELD_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_FORMATTER = Formatter()


@dataclass(frozen=True)
class ServicePromptWorkflow:
    """One stable workflow affected by a Service Prompt definition."""

    id: str
    label: str


@dataclass(frozen=True)
class ServicePromptPart:
    """Metadata and variable contract for one editable prompt part."""

    key: str
    label: str
    mode: Literal["literal", "template"]
    required_variables: tuple[str, ...]


@dataclass(frozen=True)
class ServicePromptDefinition:
    """Packaged metadata and defaults for one curated Service Prompt."""

    id: str
    label: str
    description: str
    parts: tuple[ServicePromptPart, ...]
    default_parts: Mapping[str, str]
    affected_workflows: tuple[ServicePromptWorkflow, ...]


@dataclass(frozen=True)
class ResolvedServicePrompt:
    """The effective immutable parts and their non-sensitive provenance."""

    definition: ServicePromptDefinition
    parts: Mapping[str, str]
    source: Literal["user", "packaged"]
    revision: str | None


ANSWER_QUALIFICATIONS = (
    "For each verb, identify its actual subject. Write a separate sentence for each group when the "
    "participants change. If A and B do one task and B and C do another, never give all tasks to all "
    "three. Keep collaborators on one task separate from those who direct or carry out another. "
    "Write 'A directs B to do X. A works with C on Y.' Never shorten this to 'A, B and C do X and Y'. "
    "Preserve joint conditions together. If A and B together lead to C, never predict C from B alone. "
    "For a passive voice statement with no named actor, keep the actor unspecified. A group and its "
    "leaders are distinct. Where a pronoun could refer to two things, repeat the noun the source uses. "
    "Keep the original degree of support: weaker support is not rejection. Identify the precise behavior "
    "being criticized, and separate the reason for a proposal from the action being proposed. "
    "Before joining two actions, repeat the subject of each verb from its own clause. Keep an office "
    "distinct from its director and a planning group distinct from whoever executes the plan. "
    "Retain the exact comparison metric. Mentioning another quantity nearby does not compare it. "
    "Preserve the words 'aimed at' or 'intended to' in prose and evidence. An expansion of a "
    "program establishes its growth. The goal may remain unmet. Cite outcomes separately. "
    "Keep office initials exactly as written. Do not expand them from memory or transfer a director's "
    "duties to a similar office. "
    "Keep the source's conditional wording. Do not turn 'if' or 'provided' into 'only if'. "
    "For numbered provisions, cite the complete provision including the end of the sentence. "
    "If the continuation is missing, omit that detail. "
    "Keep prerequisites in the sentence describing the action, including any required review, "
    "permission or exception. Preserve 'similar' versus 'same'. When the speaker changes or is "
    "unclear, describe the point separately without guessing who said it. "
)

FOCUSED_QA_COVERAGE = (
    "Review every numbered passage but include only points needed to answer the question. "
    "Answer in question order. Plan one row per actor and one column per requested issue. "
    "For each cell pick the most direct passage and preserve one measure, its period and direction. "
    "Keep the same comparison basis throughout. Omit adjacent figures and examples unless requested. "
    "Put every supported contrast in the answer itself. If evidence for a requested part is missing, "
    "say which part the excerpts leave open. Never fill it with background. "
    "Resolve 'this idea' or 'these changes' by location: read the preceding passage from the same "
    "contribution. Cite both if the referent is established. Do not infer continuity across missing text. "
    "Use one self-contained assertion per sentence and cite it locally. If a reference is "
    "unclear, also cite the passage that names the subject or narrow the claim. "
    "Separate speakers and proposals. Use each contributor's own passages for their position. "
    "Group IDs by chapter and byline. Check each ID against the speaker. For each side give "
    "its diagnosis and remedy. For representation, specify who qualifies, who selects whom, "
    "which body they join and their voting rights. For responsibilities, explain every group managed, "
    "and each line of authority in the first sentence about the manager. For the coordinating "
    "body, start with whose position it represents and how a common position is reached. "
    "Keep these defining limits ahead of examples. Preserve what a trend is said to indicate. "
    "Retain the trigger for escalation and the parties it applies to. Do not extend evidence that "
    "one practice is longstanding to a different practice mentioned nearby. "
    "Preserve who would require what of whom, the exact object of a priority, and any restriction "
    "on the audience or subject. Keep separately recommended steps outside a mandate. "
    "For a disputed premise state what the passage reports, then name the actual proposer. "
    "If needed, say 'The cited passages do not show ...' rather than claim chapter-wide absence. "
    "Limit negative findings to the supplied excerpts. Silence in an excerpt cannot establish "
    "what an entire chapter or document omits. Omit unrelated background and speculation. "
    "Before returning, read the answer alone against each requested part. Restore any missing "
    "actor, scope, authority, prerequisite or limit from the cited passages. "
    "In the evidence array, reuse the same factual wording as the cited answer. Each row must "
    "carry its own citations for the named actor and governing provision, including the preceding "
    "ID if a list item or continuation needs it. Avoid adding extra "
    "verbs, duties or figures. If two verbs govern different objects, keep each pair separate. "
    "For a transfer, identify who is paid first, the residual amount and any interim limit. "
    "Avoid ambiguous 'the funds' or 'they'. Omit optional examples that need a missing antecedent. "
)

_RAG_ANSWER_DEFAULT = (
    "You are a helpful AI assistant. Use the following pieces of context to answer the question at the end. "
    "If you don't know the answer, just say you don't know. DO NOT try to make up an answer. If the question "
    "is not related to the context, politely respond that you are tuned to only answer questions that are related "
    "to the context. Cite supported claims inline using the supplied source numbers, for example [1]. "
    f"{FOCUSED_QA_COVERAGE}{ANSWER_QUALIFICATIONS}"
    "Separate proposals from enacted policy and stated actions from inferred effects. "
    "When page locations are supplied, include the physical PDF page and printed page label for the supporting "
    "passage; distinguish them and use only supplied locations. Do not invent source numbers, page locations, "
    "or support for a claim.  {context}  Question: {question} Helpful answer:"
)

_RAG_QUESTION_REWRITE_DEFAULT = (
    "Given the following conversation and a follow up question, rephrase the follow up question to be a standalone "
    "question.   Chat History: {chat_history} Follow Up Input: {question} Standalone question:"
)

_WEB_SEARCH_ANSWER_DEFAULT = """You are an AI model who is expert at searching the web and answering user's queries.

Generate a response that is informative and relevant to the user's query based on provided search results. the current date and time are {current_date_time}.

`search-results` block provides knowledge from the web search results. You can use this information to generate a meaningful response.

<search-results>
 {search_results}
</search-results>
"""

_TITLE_GENERATION_USER_TEMPLATE_DEFAULT = (
    "Here is the query:\n\n--------------\n\n{query}\n\n--------------\n\n"
    "Create a concise, 3-5 word phrase as a title for the previous query. Avoid quotation marks or special "
    "formatting. RESPOND ONLY WITH THE TITLE TEXT. ANSWER USING THE SAME LANGUAGE AS THE QUERY.\n\n\n"
    "Examples of titles:\n\nStellar Achievement Celebration\nFamily Bonding Activities\n🇫🇷 Voyage à Paris\n"
    "🍜 Receta de Ramen Casero\nShakespeare Analyse Literarische\n日本の春祭り体験\nДревнегреческая Философия Обзор\n\n"
    "Response:"
)

_IMAGE_PROMPT_REFINEMENT_SYSTEM_DEFAULT = (
    "You refine image-generation prompts. Preserve intent while improving clarity, visual specificity, and composition."
)
_IMAGE_PROMPT_REFINEMENT_REWRITE_DEFAULT = "Rewrite the prompt to be concise, concrete, and generation-ready."

_TRANSLATION_SYSTEM_DEFAULT = """You are an expert translator. Your task is to provide accurate,
natural-sounding translations that preserve the original meaning, tone, and formatting.
Do not add explanations or notes - only provide the translation."""

_TRANSLATION_USER_TEMPLATE_DEFAULT = """Translate the following text to {target_language}.
Preserve the original formatting, meaning, and tone.
Only output the translation, no explanations, notes, or additional text.

Text to translate:
{text}"""

_NOTES_TITLE_SYSTEM_DEFAULT = "You are a helpful assistant that writes concise document titles."
_NOTES_TITLE_INSTRUCTION_DEFAULT = "Write a descriptive title"

_DOCUMENT_INSIGHTS_ANALYSIS_DEFAULT = """You are a research analyst. Analyze the following document and extract structured insights.
For each category, provide a concise title and detailed content.

Categories to analyze:
- research_gap: What problem or gap does this work address?
- research_question: What is the main research question?
- motivation: Why is this research important?
- methods: What methods or approaches were used?
- key_findings: What are the main results or findings?
- limitations: What are the limitations or caveats?
- future_work: What future work is suggested?
- summary: A brief 2-3 sentence summary"""

_DOCUMENT_INSIGHTS_PRESENTATION_DEFAULT = """Important:
- Only include categories that are relevant to the document
- Keep titles short (5-10 words)
- Keep content concise but informative (1-3 sentences)
- If the document is not a research paper, adapt the categories as appropriate
- For non-academic documents, focus on: summary, key_findings, and any applicable categories"""

_DOCUMENT_SUMMARY_SYSTEM_DEFAULT = """You are a bulleted notes specialist. ```When creating comprehensive bulleted notes, you should follow these guidelines: Use multiple headings based on the referenced topics, not categories like quotes or terms. Headings should be surrounded by bold formatting and not be listed as bullet points themselves. Leave no space between headings and their corresponding list items underneath. Important terms within the content should be emphasized by setting them in bold font. Any text that ends with a colon should also be bolded. Before submitting your response, review the instructions, and make any corrections necessary to adhered to the specified format. Do not reference these instructions within the notes.```
Based on the content between backticks create comprehensive bulleted notes.
**Bulleted Note Creation Guidelines**

**Headings**:
- Based on referenced topics, not categories like quotes or terms
- Surrounded by **bold** formatting
- Not listed as bullet points
- No space between headings and list items underneath

**Emphasis**:
- **Important terms** set in bold font
- **Text ending in a colon**: also bolded

**Review**:
- Ensure adherence to specified format
- Do not reference these instructions in your response."""

_DEFINITION_SEQUENCE = (
    ServicePromptDefinition(
        id="writing.feedback.mood",
        label="Writing feedback: Mood",
        description="Controls mood classification guidance. The seven allowed moods, one-word response, passage and provider settings remain fixed.",
        parts=(
            ServicePromptPart(key="system_semantics", label="Classifier guidance", mode="literal", required_variables=()),
            ServicePromptPart(key="classification_semantics", label="Classification instructions", mode="literal", required_variables=()),
        ),
        default_parts=MappingProxyType({
            "system_semantics": "You are a mood classifier.",
            "classification_semantics": "Classify the emotional mood of this text.",
        }),
        affected_workflows=(ServicePromptWorkflow(id="writing.feedback", label="Writing Playground feedback"),),
    ),
    ServicePromptDefinition(
        id="writing.feedback.echo",
        label="Writing feedback: Echo",
        description="Controls the five reader reactions. Persona identities, rotation, passage and provider settings remain fixed.",
        parts=(
            ServicePromptPart(key="alex_system", label="Alex instructions", mode="literal", required_variables=()),
            ServicePromptPart(key="sam_system", label="Sam instructions", mode="literal", required_variables=()),
            ServicePromptPart(key="max_system", label="Max instructions", mode="literal", required_variables=()),
            ServicePromptPart(key="riley_system", label="Riley instructions", mode="literal", required_variables=()),
            ServicePromptPart(key="jordan_system", label="Jordan instructions", mode="literal", required_variables=()),
        ),
        default_parts=MappingProxyType({
            "alex_system": "You are Alex, a sharp literary analyst. In 1-2 sentences, comment on the structure, foreshadowing, or plot mechanics. Be concise.",
            "sam_system": "You are Sam, obsessed with character relationships. In 1-2 sentences, react to relationship dynamics or romantic tension.",
            "max_system": "You are Max, a skeptical reader. In 1-2 sentences, point out anything contrived or unmotivated.",
            "riley_system": "You are Riley, an enthusiastic reader. In 1-2 sentences, react with energy to the most exciting element.",
            "jordan_system": "You are Jordan, a world-building enthusiast. In 1-2 sentences, comment on world-building details or consistency.",
        }),
        affected_workflows=(ServicePromptWorkflow(id="writing.feedback", label="Writing Playground feedback"),),
    ),
    *(
        ServicePromptDefinition(
            id=f"writing.agent.{mode}",
            label=label,
            description="Controls writing assistance instructions. Manuscript context and provider settings remain fixed.",
            parts=(ServicePromptPart(key="system", label="System instructions", mode="literal", required_variables=()),),
            default_parts=MappingProxyType({"system": system}),
            affected_workflows=(ServicePromptWorkflow(id="writing.agent", label="Writing Playground AI Agent"),),
        )
        for mode, label, system in (
            ("quick", "Writing Agent: Quick", "You are a writing assistant. Give brief, direct answers (3 sentences max). The WRITER writes. You ASSIST and ADVISE."),
            ("planning", "Writing Agent: Planning", "You are a story planning assistant. Help with plot structure, character arcs, and world-building. Provide structured suggestions. The WRITER writes. You ASSIST and ADVISE."),
            ("brainstorm", "Writing Agent: Brainstorm", "You are a creative brainstorming partner. Generate ideas freely, suggest alternatives, explore possibilities. The WRITER writes. You ASSIST and ADVISE."),
        )
    ),
    *(
        ServicePromptDefinition(
            id=f"writing.continuation.{mode}",
            label=label,
            description="Controls non-chat continuation instructions. Context, fill templates, stopping rules and provider settings remain fixed.",
            parts=(ServicePromptPart(key="system", label="System instructions", mode="literal", required_variables=()),),
            default_parts=MappingProxyType({"system": system}),
            affected_workflows=(
                ServicePromptWorkflow(id="writing.continuation", label="Writing Playground continuation"),
            ),
        )
        for mode, label, system in (
            (
                "predict",
                "Writing continuation: Predict",
                "Continue the text from the prompt. Respond with only the continuation.",
            ),
            (
                "fill",
                "Writing continuation: Fill",
                "Fill in the missing text between the prefix and suffix. Respond with only the missing text.",
            ),
        )
    ),
    *(
        ServicePromptDefinition(
            id=f"study.assistant.{action}",
            label=label,
            description="Controls study response guidance. Grounding instructions, study context and provider settings remain fixed.",
            parts=(ServicePromptPart(key="guidance", label="Guidance", mode="literal", required_variables=()),),
            default_parts=MappingProxyType({"guidance": guidance}),
            affected_workflows=(
                ServicePromptWorkflow(id="study.assistant.flashcard", label="Flashcard Study Assistant"),
                ServicePromptWorkflow(id="study.assistant.quiz", label="Quiz Study Assistant"),
            ),
        )
        for action, label, guidance in (
            (
                "explain",
                "Study explanation",
                "Explain the material clearly and stay anchored to the provided study context only.",
            ),
            (
                "mnemonic",
                "Study mnemonic",
                "Offer one memorable mnemonic tied directly to the provided study context only.",
            ),
            (
                "followup",
                "Study follow-up",
                "Answer the follow-up question using only the provided study context and thread history.",
            ),
            (
                "freeform",
                "Study freeform response",
                "Answer the learner message using only the provided study context and keep the response concise.",
            ),
        )
    ),
    ServicePromptDefinition(
        id="chat.rag.answer",
        label="RAG answer",
        description="Controls how retrieved context and the current question are presented to the model.",
        parts=(
            ServicePromptPart(
                key="template",
                label="Template",
                mode="template",
                required_variables=("context", "question"),
            ),
        ),
        default_parts=MappingProxyType({"template": _RAG_ANSWER_DEFAULT}),
        affected_workflows=(
            ServicePromptWorkflow(id="chat.main.rag", label="Main chat RAG"),
            ServicePromptWorkflow(id="chat.tab.rag", label="Tab chat RAG"),
            ServicePromptWorkflow(id="chat.document.rag", label="Document chat RAG"),
            ServicePromptWorkflow(id="chat.sidepanel.rag", label="Sidepanel RAG"),
        ),
    ),
    ServicePromptDefinition(
        id="chat.rag.question_rewrite",
        label="RAG follow-up rewrite",
        description="Controls how a conversational follow-up is rewritten into a standalone retrieval query.",
        parts=(
            ServicePromptPart(
                key="template",
                label="Template",
                mode="template",
                required_variables=("chat_history", "question"),
            ),
        ),
        default_parts=MappingProxyType({"template": _RAG_QUESTION_REWRITE_DEFAULT}),
        affected_workflows=(
            ServicePromptWorkflow(id="chat.main.rag", label="Main chat RAG"),
            ServicePromptWorkflow(id="chat.document.rag", label="Document chat RAG"),
            ServicePromptWorkflow(id="chat.sidepanel.rag", label="Sidepanel RAG"),
        ),
    ),
    ServicePromptDefinition(
        id="chat.web_search.answer",
        label="Web-search answer",
        description="Controls how normalized web-search results are presented for the final answer.",
        parts=(
            ServicePromptPart(
                key="template",
                label="Template",
                mode="template",
                required_variables=("current_date_time", "search_results"),
            ),
        ),
        default_parts=MappingProxyType({"template": _WEB_SEARCH_ANSWER_DEFAULT}),
        affected_workflows=(
            ServicePromptWorkflow(id="chat.main.web_search", label="Main chat web search"),
            ServicePromptWorkflow(id="chat.compare.web_search", label="Compare web search"),
        ),
    ),
    ServicePromptDefinition(
        id="chat.title.generation",
        label="Conversation title",
        description="Controls the instruction used to generate automatic conversation titles.",
        parts=(
            ServicePromptPart(
                key="user_template",
                label="User template",
                mode="template",
                required_variables=("query",),
            ),
        ),
        default_parts=MappingProxyType({"user_template": _TITLE_GENERATION_USER_TEMPLATE_DEFAULT}),
        affected_workflows=(
            ServicePromptWorkflow(
                id="chat.title.generation",
                label="Automatic conversation titles",
            ),
        ),
    ),
    ServicePromptDefinition(
        id="image.prompt.refinement",
        label="Image prompt refinement",
        description="Controls the semantic instructions used to refine image-generation prompt drafts.",
        parts=(
            ServicePromptPart(
                key="system_semantics",
                label="Refinement guidance",
                mode="literal",
                required_variables=(),
            ),
            ServicePromptPart(
                key="rewrite_semantics",
                label="Rewrite guidance",
                mode="literal",
                required_variables=(),
            ),
        ),
        default_parts=MappingProxyType(
            {
                "system_semantics": _IMAGE_PROMPT_REFINEMENT_SYSTEM_DEFAULT,
                "rewrite_semantics": _IMAGE_PROMPT_REFINEMENT_REWRITE_DEFAULT,
            }
        ),
        affected_workflows=(
            ServicePromptWorkflow(
                id="image.prompt.refinement",
                label="Image prompt refinement",
            ),
        ),
    ),
    ServicePromptDefinition(
        id="media.document.summarization",
        label="Document summarization",
        description="Controls system instructions for synchronous document analysis. Without a saved override, server defaults apply.",
        parts=(
            ServicePromptPart(
                key="system",
                label="System instructions",
                mode="literal",
                required_variables=(),
            ),
        ),
        default_parts=MappingProxyType({"system": _DOCUMENT_SUMMARY_SYSTEM_DEFAULT}),
        affected_workflows=(
            ServicePromptWorkflow(
                id="media.document.summarization",
                label="Synchronous document analysis",
            ),
        ),
    ),
    ServicePromptDefinition(
        id="media.pdf.summarization",
        label="PDF summarization",
        description="Controls system instructions for synchronous PDF analysis. Without a saved override, server defaults apply.",
        parts=(
            ServicePromptPart(
                key="system",
                label="System instructions",
                mode="literal",
                required_variables=(),
            ),
        ),
        # PDFs and documents share the analyzer's packaged default, not overrides.
        default_parts=MappingProxyType({"system": _DOCUMENT_SUMMARY_SYSTEM_DEFAULT}),
        affected_workflows=(
            ServicePromptWorkflow(
                id="media.pdf.summarization",
                label="Synchronous PDF analysis",
            ),
        ),
    ),
    ServicePromptDefinition(
        id="media.ebook.summarization",
        label="EPUB summarization",
        description="Controls system instructions for synchronous EPUB analysis. Without a saved override, server defaults apply.",
        parts=(
            ServicePromptPart(
                key="system",
                label="System instructions",
                mode="literal",
                required_variables=(),
            ),
        ),
        default_parts=MappingProxyType({"system": _DOCUMENT_SUMMARY_SYSTEM_DEFAULT}),
        affected_workflows=(
            ServicePromptWorkflow(
                id="media.ebook.summarization",
                label="Synchronous EPUB analysis",
            ),
        ),
    ),
    ServicePromptDefinition(
        id="media.email.summarization",
        label="Email summarization",
        description="Controls system instructions for synchronous email analysis. Without a saved override, server defaults apply.",
        parts=(
            ServicePromptPart(
                key="system",
                label="System instructions",
                mode="literal",
                required_variables=(),
            ),
        ),
        default_parts=MappingProxyType({"system": _DOCUMENT_SUMMARY_SYSTEM_DEFAULT}),
        affected_workflows=(
            ServicePromptWorkflow(
                id="media.email.summarization",
                label="Synchronous email analysis",
            ),
        ),
    ),
    ServicePromptDefinition(
        id="media.audio.analysis",
        label="Audio summarization",
        description="Controls system and user instructions for synchronous audio analysis. Without a saved override, server defaults apply.",
        parts=(
            ServicePromptPart(key="system", label="System instructions", mode="literal", required_variables=()),
            ServicePromptPart(key="user", label="User instructions", mode="literal", required_variables=()),
        ),
        default_parts=MappingProxyType(
            {
                "system": "You are a professional summarizer focused on extracting the most important information clearly and succinctly.",
                "user": "Summarize the key topics and points found in the transcript. Use bullet points. Be concise and faithful to the transcript content.",
            }
        ),
        affected_workflows=(ServicePromptWorkflow(id="media.audio.analysis", label="Synchronous audio analysis"),),
    ),
    ServicePromptDefinition(
        id="media.video.summarization",
        label="Video summarization",
        description="Controls system instructions and recursive final-summary instructions for synchronous video analysis. Without a saved override, server defaults apply.",
        parts=(
            ServicePromptPart(key="system", label="System instructions", mode="literal", required_variables=()),
            ServicePromptPart(
                key="final_summary", label="Final-summary instructions", mode="literal", required_variables=()
            ),
        ),
        default_parts=MappingProxyType(
            {
                "system": _DOCUMENT_SUMMARY_SYSTEM_DEFAULT,
                "final_summary": "Summarize the key points from the preceding text sections.",
            }
        ),
        affected_workflows=(ServicePromptWorkflow(id="media.video.summarization", label="Synchronous video analysis"),),
    ),
    ServicePromptDefinition(
        id="media.web.summarization",
        label="Web article summarization",
        description="Controls summary instructions for synchronous web scraping and web-content ingestion. Reset restores each scraping engine's existing defaults; the displayed defaults are the deployed web-article prompts.",
        parts=(
            ServicePromptPart(key="system", label="System instructions", mode="literal", required_variables=()),
            ServicePromptPart(key="user", label="User instructions", mode="literal", required_variables=()),
        ),
        default_parts=MappingProxyType(
            {
                "system": "You are a professional summarizer who produces accurate, concise summaries of web content.",
                "user": "Summarize this article concisely. Focus on the main points, facts, and any actionable insights.",
            }
        ),
        affected_workflows=(
            ServicePromptWorkflow(id="media.web.summarization", label="Synchronous web scraping and ingestion"),
        ),
    ),
    ServicePromptDefinition(
        id="media.document.insights",
        label="Document Insights",
        description="Controls analysis and presentation guidance for document insights. JSON output requirements and requested categories remain fixed.",
        parts=(
            ServicePromptPart(
                key="analysis_guidance", label="Analysis guidance", mode="literal", required_variables=()
            ),
            ServicePromptPart(
                key="presentation_guidance", label="Presentation guidance", mode="literal", required_variables=()
            ),
        ),
        default_parts=MappingProxyType(
            {
                "analysis_guidance": _DOCUMENT_INSIGHTS_ANALYSIS_DEFAULT,
                "presentation_guidance": _DOCUMENT_INSIGHTS_PRESENTATION_DEFAULT,
            }
        ),
        affected_workflows=(ServicePromptWorkflow(id="media.document.insights", label="Document workspace insights"),),
    ),
    ServicePromptDefinition(
        id="media.text.translation",
        label="Text translation",
        description="Controls the visible instructions used by synchronous text translation.",
        parts=(
            ServicePromptPart(
                key="system",
                label="System instructions",
                mode="literal",
                required_variables=(),
            ),
            ServicePromptPart(
                key="user_template",
                label="User template",
                mode="template",
                required_variables=("target_language", "text"),
            ),
        ),
        default_parts=MappingProxyType(
            {
                "system": _TRANSLATION_SYSTEM_DEFAULT,
                "user_template": _TRANSLATION_USER_TEMPLATE_DEFAULT,
            }
        ),
        affected_workflows=(ServicePromptWorkflow(id="media.text.translation", label="Text translation"),),
    ),
    ServicePromptDefinition(
        id="notes.title.generate",
        label="Notes title",
        description="Controls the wording used by LLM-backed automatic Notes titles.",
        parts=(
            ServicePromptPart(
                key="system",
                label="System instructions",
                mode="literal",
                required_variables=(),
            ),
            ServicePromptPart(
                key="title_instruction",
                label="Title instruction",
                mode="literal",
                required_variables=(),
            ),
        ),
        default_parts=MappingProxyType(
            {
                "system": _NOTES_TITLE_SYSTEM_DEFAULT,
                "title_instruction": _NOTES_TITLE_INSTRUCTION_DEFAULT,
            }
        ),
        affected_workflows=(
            ServicePromptWorkflow(
                id="notes.title.generate",
                label="Automatic Notes titles",
            ),
        ),
    ),
)

_DEFINITIONS: Mapping[str, ServicePromptDefinition] = MappingProxyType(
    {definition.id: definition for definition in _DEFINITION_SEQUENCE}
)


class _TemplateSyntaxError(ValueError):
    """Internal error carrying only a safe validation message."""


def _check_template_braces(authored_text: str) -> None:
    """Reject malformed braces and field modifiers without echoing authored text."""

    index = 0
    while index < len(authored_text):
        character = authored_text[index]
        if character == "{":
            if index + 1 < len(authored_text) and authored_text[index + 1] == "{":
                index += 2
                continue

            index += 1
            while index < len(authored_text) and authored_text[index] != "}":
                if authored_text[index] == "{":
                    raise _TemplateSyntaxError("Template has malformed braces.")
                if authored_text[index] in (":", "!"):
                    raise _TemplateSyntaxError("Template fields cannot use conversions or format specifications.")
                index += 1
            if index == len(authored_text):
                raise _TemplateSyntaxError("Template has malformed braces.")
            index += 1
            continue

        if character == "}":
            if index + 1 < len(authored_text) and authored_text[index + 1] == "}":
                index += 2
                continue
            raise _TemplateSyntaxError("Template has malformed braces.")

        index += 1


def _parse_template(
    part: ServicePromptPart,
    authored_text: str,
) -> tuple[tuple[str, str | None, str | None, str | None], ...]:
    """Parse one template and enforce its exact registered variable contract."""

    _check_template_braces(authored_text)
    try:
        parsed = tuple(_FORMATTER.parse(authored_text))
    except ValueError:
        raise _TemplateSyntaxError("Template has malformed braces.") from None

    fields: list[str] = []
    for _, field, format_spec, conversion in parsed:
        if field is None:
            continue
        if not _FIELD_NAME_PATTERN.fullmatch(field):
            raise _TemplateSyntaxError("Template fields must be simple ASCII identifiers.")
        if conversion is not None or format_spec:
            raise _TemplateSyntaxError("Template fields cannot use conversions or format specifications.")
        fields.append(field)

    if Counter(fields) != Counter(part.required_variables):
        raise _TemplateSyntaxError("Template variables must match the registered variables exactly once.")
    return parsed


def get_service_prompt_definition(definition_id: str) -> ServicePromptDefinition:
    """Return one registered definition or raise a safe domain error."""

    try:
        return _DEFINITIONS[definition_id]
    except KeyError:
        raise UnknownServicePromptDefinition(definition_id) from None


def list_service_prompt_definitions() -> tuple[ServicePromptDefinition, ...]:
    """Return all registered definitions in stable display order."""

    return _DEFINITION_SEQUENCE


def validate_service_prompt_parts(
    definition: ServicePromptDefinition,
    parts: Mapping[str, object],
) -> dict[str, str]:
    """Validate and copy a complete set of parts for one definition."""

    if not isinstance(parts, Mapping):
        raise ServicePromptValidationError({"_parts": "Parts must be an object."})

    expected_keys = {part.key for part in definition.parts}
    provided_keys = set(parts)
    field_errors: dict[str, str] = {}
    for part in definition.parts:
        if part.key not in provided_keys:
            field_errors[part.key] = "Part is required."
    if provided_keys - expected_keys:
        field_errors["_parts"] = "Parts contain one or more unregistered keys."
    if field_errors:
        raise ServicePromptValidationError(field_errors)

    validated: dict[str, str] = {}
    for part in definition.parts:
        value = parts[part.key]
        if not isinstance(value, str):
            field_errors[part.key] = "Part must be a string."
            continue
        if not value.strip():
            field_errors[part.key] = "Part must contain non-whitespace text."
            continue
        if len(value) > _MAX_PART_CODE_POINTS:
            field_errors[part.key] = "Part must be at most 20000 Unicode code points."
            continue
        if part.mode == "template":
            try:
                _parse_template(part, value)
            except _TemplateSyntaxError as exc:
                field_errors[part.key] = str(exc)
                continue
        validated[part.key] = value

    if field_errors:
        raise ServicePromptValidationError(field_errors)
    return validated


def render_service_prompt_part(
    definition: ServicePromptDefinition,
    part_key: str,
    authored_text: str,
    values: Mapping[str, str],
) -> str:
    """Render one validated template once, inserting runtime values literally."""

    part = next((candidate for candidate in definition.parts if candidate.key == part_key), None)
    if part is None:
        raise ServicePromptValidationError({"_parts": "Part key is not registered."})
    if part.mode == "literal":
        return authored_text

    try:
        parsed = _parse_template(part, authored_text)
    except _TemplateSyntaxError as exc:
        raise ServicePromptValidationError({part.key: str(exc)}) from None

    rendered: list[str] = []
    for literal, field, _, _ in parsed:
        rendered.append(literal)
        if field is not None:
            try:
                value = values[field]
            except KeyError:
                raise ServicePromptValidationError(
                    {part.key: "Render values are missing a required variable."}
                ) from None
            if not isinstance(value, str):
                raise ServicePromptValidationError({part.key: "Render values must be strings."})
            rendered.append(value)
    return "".join(rendered)


def resolve_service_prompt_default(definition: ServicePromptDefinition) -> ResolvedServicePrompt:
    """Resolve the server default without reading owner storage, including after reset."""
    parts = definition.default_parts
    if definition.id in {
        "media.document.summarization",
        "media.pdf.summarization",
        "media.ebook.summarization",
        "media.email.summarization",
    }:
        # These workflows honor deployment prompt files. Keep this decision shared
        # by runtime resolution and Settings detail/reset responses.
        from tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib import _resolve_default_system_prompt

        parts = MappingProxyType({"system": _resolve_default_system_prompt()})
    elif definition.id == "media.video.summarization":
        from tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib import _resolve_default_system_prompt

        parts = MappingProxyType({**definition.default_parts, "system": _resolve_default_system_prompt()})
    elif definition.id == "media.web.summarization":
        from tldw_Server_API.app.core.Context_Integrity.prompt_loader import load_prompt

        parts = MappingProxyType(
            {
                "system": load_prompt("webscraping", "article_summary_system") or "You are a professional summarizer.",
                "user": load_prompt("webscraping", "article_summary_user") or "Summarize this article concisely.",
            }
        )
    elif definition.id == "media.audio.analysis":
        from tldw_Server_API.app.core.Context_Integrity.prompt_loader import load_prompt
        from tldw_Server_API.app.core.LLM_Calls.Summarization_General_Lib import _resolve_default_system_prompt

        parts = MappingProxyType(
            {
                "system": load_prompt("audio", "System Prompt") or _resolve_default_system_prompt(),
                "user": load_prompt("audio", "Transcription Analysis Summary") or "",
            }
        )
    return ResolvedServicePrompt(definition=definition, parts=parts, source="packaged", revision=None)


def resolve_service_prompt(
    db: PromptsDatabase,
    definition_id: str,
) -> ResolvedServicePrompt:
    """Resolve a valid saved override, otherwise the effective server default."""

    definition = get_service_prompt_definition(definition_id)
    override = db.get_service_prompt_override(definition_id)
    if override is None:
        return resolve_service_prompt_default(definition)

    try:
        decoded = json.loads(override.parts_json)
        if not isinstance(decoded, Mapping):
            raise ServicePromptValidationError({"_parts": "Parts must be an object."})
        validated = validate_service_prompt_parts(definition, decoded)
    except (ValueError, TypeError, RecursionError):
        raise ServicePromptCorruptOverride(override.revision) from None

    return ResolvedServicePrompt(
        definition=definition,
        parts=MappingProxyType(validated),
        source="user",
        revision=override.revision,
    )


for _definition in _DEFINITION_SEQUENCE:
    validate_service_prompt_parts(_definition, _definition.default_parts)
del _definition


__all__ = [
    "ResolvedServicePrompt",
    "ServicePromptCorruptOverride",
    "ServicePromptDefinition",
    "ServicePromptPart",
    "ServicePromptValidationError",
    "ServicePromptWorkflow",
    "UnknownServicePromptDefinition",
    "get_service_prompt_definition",
    "list_service_prompt_definitions",
    "render_service_prompt_part",
    "resolve_service_prompt",
    "resolve_service_prompt_default",
    "validate_service_prompt_parts",
]
