/**
 * Memoir the graph page should show. Keeps the user's choice while it is in
 * the directory; once the directory has loaded and the choice is gone (the
 * memoir was deleted), falls back to the first memoir, or to none.
 */
export function nextSelectedMemoir(
  current: string,
  names: string[],
  directoryLoaded: boolean,
): string {
  if (current && (!directoryLoaded || names.includes(current))) return current;
  if (!current && names.length === 0) return current;
  return names[0] ?? '';
}
