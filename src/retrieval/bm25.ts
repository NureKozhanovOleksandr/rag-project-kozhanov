import { loadIndex, type SearchResult } from "./search.js";

const STOP_WORDS = new Set([
  "a", "an", "and", "are", "as", "at", "be", "by", "for", "from",
  "has", "he", "in", "is", "it", "its", "of", "on", "that", "the",
  "to", "was", "were", "will", "with", "what", "which", "who", "when", "where", "how",
]);

export interface Bm25Searcher {
  search: (query: string, topK?: number) => SearchResult[];
}

function tokenize(text: string): string[] {
  return text
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, " ")
    .trim()
    .split(/\s+/)
    .filter((token) => token.length > 1 && !STOP_WORDS.has(token));
}

export async function createBm25Searcher(k1 = 1.5, b = 0.75): Promise<Bm25Searcher> {
  const { metadata } = await loadIndex();
  const docCount = metadata.length;

  const docTermFreqs: Map<string, number>[] = [];
  const docLengths: number[] = [];
  const docFreq = new Map<string, number>();

  let totalLength = 0;

  for (const item of metadata) {
    const tokens = tokenize(`${item.title} ${item.text}`);
    docLengths.push(tokens.length);
    totalLength += tokens.length;

    const tf = new Map<string, number>();
    for (const token of tokens) {
      tf.set(token, (tf.get(token) ?? 0) + 1);
    }
    docTermFreqs.push(tf);

    for (const uniqueToken of tf.keys()) {
      docFreq.set(uniqueToken, (docFreq.get(uniqueToken) ?? 0) + 1);
    }
  }

  const avgDocLength = docCount > 0 ? totalLength / docCount : 1;

  const idf = new Map<string, number>();
  for (const [term, df] of docFreq.entries()) {
    // Standard Robertson-Sparck Jones IDF with +1 smoothing
    const score = Math.log(1 + (docCount - df + 0.5) / (df + 0.5));
    idf.set(term, score);
  }

  return {
    search(query: string, topK = 5): SearchResult[] {
      const queryTokens = tokenize(query);
      if (queryTokens.length === 0) return [];

      const scored: { idx: number; score: number }[] = [];

      for (let i = 0; i < docCount; i++) {
        const tfMap = docTermFreqs[i];
        const dl = docLengths[i];
        let docScore = 0;

        for (const qToken of queryTokens) {
          const termIdf = idf.get(qToken);
          if (termIdf === undefined) continue;

          const tf = tfMap.get(qToken) ?? 0;
          if (tf === 0) continue;

          const numerator = tf * (k1 + 1);
          const denominator = tf + k1 * (1 - b + b * (dl / avgDocLength));
          docScore += termIdf * (numerator / denominator);
        }

        if (docScore > 0) {
          scored.push({ idx: i, score: docScore });
        }
      }

      scored.sort((a, b) => b.score - a.score);

      return scored.slice(0, topK).map((entry, rankIdx) => {
        const meta = metadata[entry.idx];
        return {
          rank: rankIdx + 1,
          chunkId: meta.chunkId,
          docId: meta.docId,
          chunkIndex: meta.chunkIndex,
          title: meta.title,
          url: meta.url,
          score: Number(entry.score.toFixed(4)),
          text: meta.text,
        };
      });
    },
  };
}
