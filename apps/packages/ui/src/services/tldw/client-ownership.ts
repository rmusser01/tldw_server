export const WAVE5_IN_SCOPE_SLICES = [
  "admin",
  "workspace-api",
  "presentations"
] as const

export const DEFERRED_OVERLAP_DOMAINS = [
  "models-audio",
  "characters",
  "collections",
  "media",
  "chat-rag"
] as const

/**
 * Names defined on both `TldwApiClientBase` and a domain mixin. One row per
 * mixin the composition root applies. The ownership guard
 * (`tldw-api-client.ownership-guard.test.ts`) fails when this list and the
 * code disagree, and checks that it watches every mixin that is applied.
 *
 * One name is left, and it is a keep. `createChatCompletion` is on the base
 * class and on the chat-rag mixin, and the composition root pins the composed
 * client back to the base copy after the mixins are applied. For this one
 * name the base copy is the implementation that runs.
 *
 * Every other base copy that shared a name with a mixin has been deleted
 * (TASK-13526). A method on both always ran the mixin's copy; the base copy
 * only decided what callers saw.
 *
 * The October note that `getCharacter` was "not safely shadowed" came from
 * the tests, not the method: three suites ran each case through a `base`
 * adapter that called `TldwApiClientBase.prototype` directly. Its base copy
 * never ran on the composed client either.
 */
export const TRANSITIONAL_DOMAIN_OVERLAPS = {
  "admin": [],
  "workspace-api": [],
  "presentations": [],
  "models-audio": [],
  "characters": [],
  "collections": [],
  "media": [],
  "chat-rag": [
    "createChatCompletion"
  ],
  "prototype-workspace": [],
  "setup-onboarding": [],
  "web-clipper": [],
  "visual-identity": [],
  "service-prompt": [],
  "personal-context": []
} as const

export type TransitionalOverlapDomain = keyof typeof TRANSITIONAL_DOMAIN_OVERLAPS
