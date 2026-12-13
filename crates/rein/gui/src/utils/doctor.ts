import type { QueryClient } from '@tanstack/react-query';
import type { DoctorCheck, DoctorReport } from '../api/types';

export const CATEGORY_LABELS: Record<DoctorCheck['category'], string> = {
  configuration: 'Configuration',
  runtime: 'Runtime',
  storage: 'Storage',
  index: 'Index',
  queue: 'Queue',
  network: 'Network',
  architecture: 'Architecture',
};

/**
 * Label for a doctor check category. A category the GUI does not know yet
 * (a newer server) is shown as-is instead of as an empty badge.
 */
export function categoryLabel(category: string): string {
  return (CATEGORY_LABELS as Record<string, string>)[category] ?? category;
}

/**
 * Repairs to list under "Fixes Applied". The report returned by the
 * `POST /api/doctor` fix run carries them; the read-only `GET` report that is
 * fetched afterwards does not, so the fix-run report wins when present.
 */
export function fixesToShow(
  fixReport: DoctorReport | null | undefined,
  doctor: DoctorReport | null | undefined,
): string[] {
  return fixReport?.fixes_applied ?? doctor?.fixes_applied ?? [];
}

/**
 * Bring the query cache in line with a browser-session change. Applying a
 * token re-runs every query (earlier ones may hold auth errors). Clearing the
 * session drops all cached data and refetches what is on screen, so data
 * loaded under the old session is not shown afterwards.
 */
export async function syncCacheAfterSessionChange(
  queryClient: QueryClient,
  change: 'applied' | 'cleared',
): Promise<void> {
  if (change === 'applied') {
    await queryClient.invalidateQueries();
  } else {
    await queryClient.resetQueries();
  }
}
