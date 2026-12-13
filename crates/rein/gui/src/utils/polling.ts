const POLLING_KEY = 'rein_polling_interval';
const DEFAULT_POLLING_SECONDS = 5;

/**
 * Read the user's polling cadence in whole seconds. Falls back to 5 when the
 * stored value is missing, not a positive number, or storage is unavailable
 * (some privacy modes throw on any localStorage access).
 */
export function readPollingSeconds(): number {
  let saved: string | null = null;
  try {
    saved = localStorage.getItem(POLLING_KEY);
  } catch {
    return DEFAULT_POLLING_SECONDS;
  }
  const seconds = saved ? parseInt(saved, 10) : DEFAULT_POLLING_SECONDS;
  return Number.isFinite(seconds) && seconds > 0 ? seconds : DEFAULT_POLLING_SECONDS;
}

/** Persist the polling cadence; a storage failure keeps the in-memory value. */
export function savePollingSeconds(seconds: number): void {
  try {
    localStorage.setItem(POLLING_KEY, String(seconds));
  } catch {
    // Storage unavailable or full: the setting lasts for this page only.
  }
}

/**
 * Read the user's polling cadence (seconds) from localStorage and return the
 * value in milliseconds. Centralized so Brain.tsx, Graph.tsx, and the
 * `useApi.ts` react-query hooks all read the same setting (changeable from
 * the Settings page) without each page rolling its own copy.
 *
 * Falls back to 5000ms when the value is missing, NaN, or non-positive.
 */
export function getPollingIntervalMs(): number {
  return readPollingSeconds() * 1000;
}
