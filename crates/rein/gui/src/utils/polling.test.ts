import { afterEach, describe, expect, it, vi } from 'vitest';
import { getPollingIntervalMs, readPollingSeconds, savePollingSeconds } from './polling';

function stubStorage(store: Record<string, string>, throws = false) {
  vi.stubGlobal('localStorage', {
    getItem: (k: string) => {
      if (throws) throw new Error('denied');
      return store[k] ?? null;
    },
    setItem: (k: string, v: string) => {
      if (throws) throw new Error('denied');
      store[k] = v;
    },
  });
}

afterEach(() => {
  vi.unstubAllGlobals();
});

describe('polling setting', () => {
  it('falls back to 5 s for a missing or non-numeric value', () => {
    stubStorage({});
    expect(readPollingSeconds()).toBe(5);
    stubStorage({ rein_polling_interval: 'abc' });
    expect(readPollingSeconds()).toBe(5);
    stubStorage({ rein_polling_interval: '0' });
    expect(readPollingSeconds()).toBe(5);
    stubStorage({ rein_polling_interval: '12' });
    expect(readPollingSeconds()).toBe(12);
    expect(getPollingIntervalMs()).toBe(12_000);
  });

  it('does not throw when storage access fails', () => {
    stubStorage({}, true);
    expect(readPollingSeconds()).toBe(5);
    expect(() => savePollingSeconds(7)).not.toThrow();
  });

  it('round-trips a saved value', () => {
    const store: Record<string, string> = {};
    stubStorage(store);
    savePollingSeconds(30);
    expect(readPollingSeconds()).toBe(30);
  });
});
