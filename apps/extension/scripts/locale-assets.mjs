/**
 * Which files under _locales the extension package ships.
 *
 * Chrome reads one file per language, _locales/<lang>/messages.json. Every other string
 * reaches the extension from the bundled assets/locale catalogs, so the flattened copies
 * that packages/ui/src/public/_locales also holds are copied into the package and nothing
 * reads them (Docs/ADR/348). wxt.config.ts applies this from WXT's build:publicAssets hook,
 * which hands over the list of public files before any of them is copied.
 */

const CHROME_CATALOG = 'messages.json'
const LOCALES_DIR = '_locales'

/** True for a path under _locales, whichever separator WXT used. */
export const isLocaleAsset = relativeDest =>
  String(relativeDest).split(/[\\/]+/)[0] === LOCALES_DIR

/** True for the one file Chrome reads: _locales/<lang>/messages.json. */
export const isShippedLocaleAsset = relativeDest => {
  const segments = String(relativeDest).split(/[\\/]+/)
  return (
    segments.length === 3 &&
    segments[0] === LOCALES_DIR &&
    segments[1] !== '' &&
    segments[1] !== '.' &&
    segments[1] !== '..' &&
    segments[2] === CHROME_CATALOG
  )
}

/** Removes, from WXT's list of public files, every _locales file Chrome cannot read. */
export function removeUnshippedLocaleAssets(files) {
  for (let index = files.length - 1; index >= 0; index -= 1) {
    const { relativeDest } = files[index]
    if (isLocaleAsset(relativeDest) && !isShippedLocaleAsset(relativeDest)) {
      files.splice(index, 1)
    }
  }
  return files
}
