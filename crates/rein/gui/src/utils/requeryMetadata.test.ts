import { describe, expect, it } from 'vitest';
import { requeryMetadata } from './requeryMetadata';

describe('requeryMetadata', () => {
  it('carries every latched field of the synthesis being left', () => {
    expect(
      requeryMetadata({ sourceCount: 4, synthesisChars: 812, queryType: 'factual', clusterId: 3 }),
    ).toEqual({ source_count: 4, synthesis_chars: 812, query_type: 'factual', cluster_id: 3 });
  });

  it('omits unknown fields and returns undefined when nothing is latched', () => {
    expect(requeryMetadata({ sourceCount: 2, clusterId: null })).toEqual({ source_count: 2 });
    expect(requeryMetadata({})).toBeUndefined();
  });
});
