import { describe, expect, it } from 'vitest';
import { QueryClient } from '@tanstack/react-query';
import { categoryLabel, fixesToShow, syncCacheAfterSessionChange } from './doctor';
import type { DoctorReport } from '../api/types';

describe('doctor helpers', () => {
  it('labels the architecture category and passes unknown ones through', () => {
    expect(categoryLabel('architecture')).toBe('Architecture');
    expect(categoryLabel('runtime')).toBe('Runtime');
    expect(categoryLabel('something_new')).toBe('something_new');
  });

  it('shows the fixes from the fix-run report, not the later read-only report', () => {
    const fixRun: DoctorReport = { status: 'healthy', checks: [], fixes_applied: ['rebuilt index'] };
    const reread: DoctorReport = { status: 'healthy', checks: [] };
    expect(fixesToShow(fixRun, reread)).toEqual(['rebuilt index']);
    expect(fixesToShow(null, reread)).toEqual([]);
    expect(fixesToShow(null, undefined)).toEqual([]);
  });

  it('clearing the session drops cached data; applying marks queries stale', async () => {
    const qc = new QueryClient();
    qc.setQueryData(['memories'], { rows: [1] });
    await syncCacheAfterSessionChange(qc, 'applied');
    expect(qc.getQueryState(['memories'])?.isInvalidated).toBe(true);
    await syncCacheAfterSessionChange(qc, 'cleared');
    expect(qc.getQueryData(['memories'])).toBeUndefined();
    qc.clear();
  });
});
