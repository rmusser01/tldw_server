/** Write literal text and propagate the browser's clipboard result to the caller. */
export async function writeClipboardText(text: string): Promise<void> {
  const clipboard = globalThis.navigator?.clipboard
  if (typeof clipboard?.writeText !== "function") {
    throw new Error("Clipboard access is not supported in this browser context")
  }
  await clipboard.writeText(text)
}
