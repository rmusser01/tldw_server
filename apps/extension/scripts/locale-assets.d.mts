/** True for a path under `_locales`, whichever separator WXT used. */
export function isLocaleAsset(relativeDest: string): boolean

/** True for the one file Chrome reads: `_locales/<lang>/messages.json`. */
export function isShippedLocaleAsset(relativeDest: string): boolean

/** Removes, from WXT's list of public files, every `_locales` file Chrome cannot read. */
export function removeUnshippedLocaleAssets<T extends { relativeDest: string }>(
  files: T[]
): T[]
