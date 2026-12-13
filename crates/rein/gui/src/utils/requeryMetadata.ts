import type { SynthesisMetadata } from '../api/types';

/** Facts about the synthesis in scope, latched when it arrived. */
export interface LatchedSynthesis {
  sourceCount?: number;
  synthesisChars?: number;
  queryType?: string;
  clusterId?: number | null;
}

/**
 * Metadata for an `immediate_requery` event. Every field comes from the
 * synthesis the user is leaving (latched on its arrival), never from the
 * response to the new query, which may be absent or belong to another
 * synthesis. Returns undefined when nothing is known.
 */
export function requeryMetadata(latched: LatchedSynthesis): SynthesisMetadata | undefined {
  const meta: SynthesisMetadata = {};
  if (typeof latched.sourceCount === 'number') meta.source_count = latched.sourceCount;
  if (typeof latched.synthesisChars === 'number') meta.synthesis_chars = latched.synthesisChars;
  if (typeof latched.queryType === 'string') meta.query_type = latched.queryType;
  if (typeof latched.clusterId === 'number') meta.cluster_id = latched.clusterId;
  return Object.keys(meta).length > 0 ? meta : undefined;
}
