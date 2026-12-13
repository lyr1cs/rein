import { afterEach, describe, expect, it, vi } from 'vitest';
import { RevealTimers } from './revealTimers';

afterEach(() => {
  vi.useRealTimers();
});

describe('RevealTimers', () => {
  it('allows one reveal in flight per credential', () => {
    const t = new RevealTimers();
    expect(t.begin('a')).toBe(true);
    expect(t.begin('a')).toBe(false);
    expect(t.begin('b')).toBe(true);
    t.end('a');
    expect(t.begin('a')).toBe(true);
  });

  it('re-arming replaces the earlier timer so it cannot hide early', () => {
    vi.useFakeTimers();
    const t = new RevealTimers();
    const hide = vi.fn();
    t.arm('a', 1000, hide);
    vi.advanceTimersByTime(600);
    t.arm('a', 1000, hide);
    vi.advanceTimersByTime(600);
    expect(hide).not.toHaveBeenCalled();
    vi.advanceTimersByTime(400);
    expect(hide).toHaveBeenCalledTimes(1);
  });

  it('schedules nothing after dispose until activated again', () => {
    vi.useFakeTimers();
    const t = new RevealTimers();
    const hide = vi.fn();
    t.arm('a', 1000, hide);
    t.dispose();
    expect(t.begin('b')).toBe(false);
    t.arm('b', 1000, hide);
    vi.advanceTimersByTime(5000);
    expect(hide).not.toHaveBeenCalled();
    t.activate();
    expect(t.begin('b')).toBe(true);
  });
});
