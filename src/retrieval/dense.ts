import { pipeline, type FeatureExtractionPipeline } from "@huggingface/transformers";
import { loadIndex, searchTopK, type SearchResult } from "./search.js";

export interface DenseSearcher {
  search: (query: string, topK?: number) => Promise<SearchResult[]>;
}

function l2Normalize(vec: Float32Array): Float32Array {
  let normSq = 0;
  for (let i = 0; i < vec.length; i++) {
    normSq += vec[i] * vec[i];
  }
  const invNorm = normSq > 0 ? 1 / Math.sqrt(normSq) : 0;
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) {
    out[i] = vec[i] * invNorm;
  }
  return out;
}

export async function createDenseSearcher(): Promise<DenseSearcher> {
  const { manifest, vectors, metadata } = await loadIndex();
  const extractor = (await pipeline("feature-extraction", manifest.model, {
    dtype: "fp32",
  })) as unknown as FeatureExtractionPipeline;

  return {
    async search(query: string, topK = 5): Promise<SearchResult[]> {
      const output = await extractor(query, {
        pooling: "mean",
        normalize: true,
      });
      const dim = output.dims[output.dims.length - 1];
      const queryVec = l2Normalize((output.data as Float32Array).subarray(0, dim));
      return searchTopK(queryVec, vectors, metadata, dim, topK);
    },
  };
}
