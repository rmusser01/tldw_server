/** The shared UI source directory, `packages/ui/src`. */
export const uiSource: string

/** The shared UI source, under the two spellings every config resolves. */
export const uiSourceAliases: Record<string, string>

/** The same, plus the package name the WebUI imports it under. */
export const sharedUiAliases: Record<string, string>

/** A package that is installed once, under the WebUI. */
export function webUiPackage(name: string): string

/** Alias entries for packages that are installed once, under the WebUI. */
export function webUiPackageAliases(
  names: readonly string[]
): Record<string, string>

/** The WebUI's stand-ins for packages that only exist inside an extension. */
export const webUiShimAliases: Record<string, string>

/** The shared UI's test files, as seen from the WebUI's directory. */
export const sharedUiTestFiles: readonly string[]

/** v8 coverage with no thresholds, reported even when a test fails (audit F4). */
export function reportOnlyCoverage(
  include: string[],
  exclude: string[]
): {
  provider: "v8"
  reporter: string[]
  include: string[]
  exclude: string[]
  reportOnFailure: true
}
