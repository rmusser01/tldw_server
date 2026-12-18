const DISPLAY_NAME_PLACEHOLDER_REGEX =
  /\{\{\s*(user|username|user_name|you|me|char|character)\s*\}\}/gi;

export const replaceUserDisplayNamePlaceholders = (
  content: string,
  userDisplayName: string,
  characterDisplayName = "",
): string => {
  const user = userDisplayName.trim() || "User";
  const character = characterDisplayName.trim();
  return content.replace(
    DISPLAY_NAME_PLACEHOLDER_REGEX,
    (placeholder, kind: string) =>
      (["char", "character"].includes(kind.toLowerCase()) ? character : user) ||
      placeholder,
  );
};

/** Use the immutable name for this turn, even after a different player takes over. */
export const playerDisplayName = (
  metadata: Record<string, unknown> | undefined,
  fallback: string,
): string => {
  const name = metadata?.roleplayPlayerName;
  return typeof name === "string" && name.trim() ? name.trim() : fallback;
};
