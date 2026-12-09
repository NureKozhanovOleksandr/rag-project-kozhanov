import { createDenseSearcher, type DenseSearcher } from "./dense.js";
import { createBm25Searcher, type Bm25Searcher } from "./bm25.js";
import type { SearchResult } from "./search.js";

export interface HybridSearchResult extends SearchResult {
  rrfScore: number;
  denseRank: number | null;
  bm25Rank: number | null;
}

export interface HybridSearcher {
  search: (query: string, topK?: number) => Promise<HybridSearchResult[]>;
}

export async function createHybridSearcher(rrfK = 60, candidatePoolSize = 20): Promise<HybridSearcher> {
  const dense: DenseSearcher = await createDenseSearcher();
  const bm25: Bm25Searcher = await createBm25Searcher();

  return {
    async search(query: string, topK = 5): Promise<HybridSearchResult[]> {
      const denseResults = await dense.search(query, candidatePoolSize);
      const bm25Results = bm25.search(query, candidatePoolSize);

      const fused = new Map<
        string,
        {
          item: SearchResult;
          rrfScore: number;
          denseRank: number | null;
          bm25Rank: number | null;
        }
      >();

      for (const res of denseResults) {
        const contribution = 1 / (rrfK + res.rank);
        fused.set(res.chunkId, {
          item: res,
          rrfScore: contribution,
          denseRank: res.rank,
          bm25Rank: null,
        });
      }

      for (const res of bm25Results) {
        const contribution = 1 / (rrfK + res.rank);
        const existing = fused.get(res.chunkId);
        if (existing) {
          existing.rrfScore += contribution;
          existing.bm25Rank = res.rank;
        } else {
          fused.set(res.chunkId, {
            item: res,
            rrfScore: contribution,
            denseRank: null,
            bm25Rank: res.rank,
          });
        }
      }

      const ranked = Array.from(fused.values()).sort((a, b) => b.rrfScore - a.rrfScore);

      return ranked.slice(0, topK).map((entry, idx) => ({
        ...entry.item,
        rank: idx + 1,
        score: Number(entry.rrfScore.toFixed(6)),
        rrfScore: Number(entry.rrfScore.toFixed(6)),
        denseRank: entry.denseRank,
        bm25Rank: entry.bm25Rank,
      }));
    },
  };
}
