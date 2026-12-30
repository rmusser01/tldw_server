import type { DefaultNamespace, Namespace } from "i18next"

declare module "i18next" {
  // i18next 26 types t(key, fallback) and t(key, fallback, options) separately, so t no longer
  // fits a helper that takes (key, fallback, options?). It still accepts both at runtime.
  interface TFunction<
    // Both names must match the upstream declaration for interface merging.
    // eslint-disable-next-line @typescript-eslint/no-unused-vars
    Ns extends Namespace = DefaultNamespace,
    // eslint-disable-next-line @typescript-eslint/no-unused-vars
    KPrefix = undefined
  > {
    (key: string | string[], defaultValue: string, options?: Record<string, unknown>): string
  }
}
