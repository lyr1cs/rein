import { describe, expect, it } from 'vitest';
import { nextSelectedMemoir } from './memoirSelection';

describe('nextSelectedMemoir', () => {
  it('auto-selects the first memoir when none is chosen', () => {
    expect(nextSelectedMemoir('', ['a', 'b'], true)).toBe('a');
    expect(nextSelectedMemoir('', [], true)).toBe('');
  });

  it('keeps a choice that is still listed, or while the list is loading', () => {
    expect(nextSelectedMemoir('b', ['a', 'b'], true)).toBe('b');
    expect(nextSelectedMemoir('b', [], false)).toBe('b');
  });

  it('moves off a memoir that disappeared from the directory', () => {
    expect(nextSelectedMemoir('gone', ['a'], true)).toBe('a');
    expect(nextSelectedMemoir('gone', [], true)).toBe('');
  });
});
