/**
 * Playground Tutorial Definitions
 * Tutorials for the Playground/Chat page, split into focused bite-sized tutorials
 */

import { MessageSquare, Wrench, Mic } from "lucide-react"
import type { TutorialDefinition } from "../registry"

/**
 * Playground Basics Tutorial
 * Covers: Model selection, sending messages, basic chat features
 */
const playgroundBasics: TutorialDefinition = {
  id: "playground-basics",
  routePattern: "/chat",
  labelKey: "tutorials:playground.basics.label",
  labelFallback: "Chat Basics",
  descriptionKey: "tutorials:playground.basics.description",
  descriptionFallback: "Learn how to select models and send your first message",
  icon: MessageSquare,
  priority: 1,
  steps: [
    {
      target: '[data-testid="model-selector"], [data-testid="chat-input"]',
      pointTarget: '[data-testid="model-selector"]',
      titleKey: "tutorials:playground.basics.modelTitle",
      titleFallback: "Choose a Model",
      contentKey: "tutorials:playground.basics.modelContent",
      contentFallback:
        "Select an AI model to chat with. Different models have different capabilities - look for tags like 'Vision' or 'Fast'. Star your favorites for quick access.",
      placement: "bottom",
      disableBeacon: true
    },
    {
      target: '[data-testid="chat-input"]',
      titleKey: "tutorials:playground.basics.inputTitle",
      titleFallback: "Start a Conversation",
      contentKey: "tutorials:playground.basics.inputContent",
      contentFallback:
        "Type your message here and press Enter to send. You can ask questions, request help with tasks, or have a conversation.",
      placement: "top"
    },
    {
      target: '[data-testid="chat-input"]',
      titleKey: "tutorials:playground.basics.slashTitle",
      titleFallback: "Slash Commands",
      contentKey: "tutorials:playground.basics.slashContent",
      contentFallback:
        "Type / to see available commands. Try /search to find content in your knowledge base, or /web to search the internet.",
      placement: "top"
    },
    {
      target:
        '[data-testid="composer-options-toggle"], [data-testid="chat-input"]',
      pointTarget: '[data-testid="composer-options-toggle"]',
      titleKey: "tutorials:playground.basics.customizeTitle",
      titleFallback: "Customize Responses",
      contentKey: "tutorials:playground.basics.customizeContent",
      contentFallback:
        "Tools holds what this chat uses: Sources, Web search, Instructions, Character, Style and Model tools, plus Interactive answer for your next message. Create reusable instructions in the Prompts workspace.",
      placement: "bottom"
    },
    {
      target: '[data-testid="chat-input"]',
      pointTarget:
        '[data-testid="new-chat-button"], [data-testid="chat-sidebar-new-chat"]',
      pointHelp: { key: "common:shortcuts.newChat", fallback: "Start new chat" },
      titleKey: "tutorials:playground.basics.newChatTitle",
      titleFallback: "Start Fresh",
      contentKey: "tutorials:playground.basics.newChatContentV2",
      contentFallback:
        "Start a new conversation from the sidebar or with the New chat shortcut listed in keyboard help. Saved conversations can be reopened with Find conversations. A Temporary conversation asks before you discard it.",
      placement: "bottom"
    }
  ]
}

/**
 * Playground Tools Tutorial
 * Covers: RAG/knowledge search, web search, file uploads, MCP tools
 */
const playgroundTools: TutorialDefinition = {
  id: "playground-tools",
  routePattern: "/chat",
  labelKey: "tutorials:playground.tools.label",
  labelFallback: "Tools & Attachments",
  descriptionKey: "tutorials:playground.tools.description",
  descriptionFallback:
    "Discover Search & Context, file uploads, and advanced tools",
  icon: Wrench,
  priority: 2,
  prerequisites: ["playground-basics"],
  steps: [
    {
      target: '[data-testid="tools-button"]',
      titleKey: "tutorials:playground.tools.toolsButtonTitle",
      titleFallback: "More tools",
      contentKey: "tutorials:playground.tools.toolsButtonContent",
      contentFallback:
        "More tools holds image generation, OCR for attached images, web search settings, voice settings and the raw chat view.",
      placement: "top",
      disableBeacon: true
    },
    {
      target: '[data-testid="knowledge-search-toggle"]',
      titleKey: "tutorials:playground.tools.knowledgeTitle",
      titleFallback: "Search & Context",
      contentKey: "tutorials:playground.tools.knowledgeContent",
      contentFallback:
        "Search your documents, notes and media, and add what you find to the chat as context. Great for research and fact-checking.",
      placement: "top"
    },
    {
      target: '[data-testid="web-search-toggle"]',
      titleKey: "tutorials:playground.tools.webSearchTitle",
      titleFallback: "Web search",
      contentKey: "tutorials:playground.tools.webSearchContent",
      contentFallback:
        "Toggle web search to let the AI search the internet for current information. Perfect for recent news or topics not in your knowledge base.",
      placement: "top"
    },
    {
      target: '[data-testid="attachment-button"]',
      titleKey: "tutorials:playground.tools.uploadTitle",
      titleFallback: "Attach Files",
      contentKey: "tutorials:playground.tools.uploadContent",
      contentFallback:
        "Upload images or documents to discuss them with the AI. Vision-capable models can analyze images directly.",
      placement: "top"
    },
    {
      target: '[data-testid="mcp-tools-toggle"]',
      titleKey: "tutorials:playground.tools.mcpTitle",
      titleFallback: "Model tools",
      contentKey: "tutorials:playground.tools.mcpContent",
      contentFallback:
        "Model tools let the model call tools from your connected MCP servers. Choose Off, Auto or Always.",
      placement: "top"
    }
  ]
}

/**
 * Playground Voice Tutorial
 * Covers: Voice chat, dictation
 */
const playgroundVoice: TutorialDefinition = {
  id: "playground-voice",
  routePattern: "/chat",
  labelKey: "tutorials:playground.voice.label",
  labelFallback: "Voice Chat",
  descriptionKey: "tutorials:playground.voice.description",
  descriptionFallback:
    "Learn to use voice input and have spoken conversations",
  icon: Mic,
  priority: 3,
  prerequisites: ["playground-basics"],
  steps: [
    {
      target: '[data-testid="voice-chat-button"]',
      titleKey: "tutorials:playground.voice.voiceChatTitle",
      titleFallback: "Voice Chat",
      contentKey: "tutorials:playground.voice.voiceChatContent",
      contentFallback:
        "Start a hands-free voice conversation. Speak naturally and hear AI responses aloud.",
      placement: "top",
      isFixed: true,
      disableBeacon: true
    },
    {
      target: '[data-testid="dictation-button"]',
      titleKey: "tutorials:playground.voice.dictationTitle",
      titleFallback: "Dictation",
      contentKey: "tutorials:playground.voice.dictationContent",
      contentFallback:
        "Use dictation to speak your messages instead of typing. Great for longer inputs or when your hands are busy.",
      placement: "top"
    }
  ]
}

/**
 * Export all playground tutorials
 */
export const playgroundTutorials: TutorialDefinition[] = [
  playgroundBasics,
  playgroundTools,
  playgroundVoice
]
