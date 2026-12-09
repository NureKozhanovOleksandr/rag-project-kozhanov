import fs from "node:fs";
import path from "node:path";
import { pipeline, type FeatureExtractionPipeline } from "@huggingface/transformers";
import { loadIndex } from "./search.js";

interface EvalItem {
  id: string;
  query: string;
  relevant_chunk_ids: string[];
}

type MetricType = "cosine" | "dot" | "euclidean";

function l2Normalize(vec: Float32Array): Float32Array {
  let normSq = 0;
  for (let i = 0; i < vec.length; i++) normSq += vec[i] * vec[i];
  const invNorm = normSq > 0 ? 1 / Math.sqrt(normSq) : 0;
  const out = new Float32Array(vec.length);
  for (let i = 0; i < vec.length; i++) out[i] = vec[i] * invNorm;
  return out;
}

function rankChunks(
  queryVec: Float32Array,
  vectors: Float32Array,
  chunkIds: string[],
  dim: number,
  metric: MetricType,
  minScore = -Infinity
): string[] {
  const scored: { chunkId: string; score: number }[] = [];

  for (let i = 0; i < chunkIds.length; i++) {
    const offset = i * dim;
    let score = 0;

    if (metric === "euclidean") {
      let distSq = 0;
      for (let j = 0; j < dim; j++) {
        const diff = queryVec[j] - vectors[offset + j];
        distSq += diff * diff;
      }
      score = -Math.sqrt(distSq);
    } else {
      for (let j = 0; j < dim; j++) {
        score += queryVec[j] * vectors[offset + j];
      }
    }

    if (score >= minScore) {
      scored.push({ chunkId: chunkIds[i], score });
    }
  }

  scored.sort((a, b) => b.score - a.score);
  return scored.map((s) => s.chunkId);
}

function computeRecallAtK(retrievedIds: string[], relevantIds: string[], k: number): number {
  const topKSet = new Set(retrievedIds.slice(0, k));
  const hit = relevantIds.some((id) => topKSet.has(id));
  return hit ? 1 : 0;
}

async function main(): Promise<void> {
  const evalPath = path.resolve("tests/eval-set.jsonl");
  const evalItems: EvalItem[] = fs
    .readFileSync(evalPath, "utf-8")
    .trim()
    .split("\n")
    .filter(Boolean)
    .map((line) => JSON.parse(line) as EvalItem);

  const { manifest, vectors, metadata } = await loadIndex();
  const chunkIds = metadata.map((m) => m.chunkId);

  const extractor = (await pipeline("feature-extraction", manifest.model, {
    dtype: "fp32",
  })) as unknown as FeatureExtractionPipeline;

  const queryEmbeddings: { item: EvalItem; rawVec: Float32Array; normVec: Float32Array }[] = [];
  for (const item of evalItems) {
    const outRaw = await extractor(item.query, { pooling: "mean", normalize: false });
    const rawVec = new Float32Array((outRaw.data as Float32Array).subarray(0, manifest.dimension));
    const normVec = l2Normalize(rawVec);
    queryEmbeddings.push({ item, rawVec, normVec });
  }

  const experiments: { name: string; metric: MetricType; normalized: boolean; minScore: number }[] = [
    { name: "Cosine (L2-normalized, minScore=0.0)", metric: "cosine", normalized: true, minScore: 0.0 },
    { name: "Dot Product (unnormalized query)", metric: "dot", normalized: false, minScore: -Infinity },
    { name: "Euclidean Distance (L2-normalized)", metric: "euclidean", normalized: true, minScore: -Infinity },
    { name: "Cosine (minScore=0.35)", metric: "cosine", normalized: true, minScore: 0.35 },
    { name: "Cosine (minScore=0.50)", metric: "cosine", normalized: true, minScore: 0.50 },
  ];

  console.log(`\nMark on ${evalItems.length} queries from tests/eval-set.jsonl:\n`);

  for (const exp of experiments) {
    let hits5 = 0;
    let hits10 = 0;

    for (const { item, rawVec, normVec } of queryEmbeddings) {
      const qVec = exp.normalized ? normVec : rawVec;
      const rankedIds = rankChunks(
        qVec,
        vectors,
        chunkIds,
        manifest.dimension,
        exp.metric,
        exp.minScore
      );
      hits5 += computeRecallAtK(rankedIds, item.relevant_chunk_ids, 5);
      hits10 += computeRecallAtK(rankedIds, item.relevant_chunk_ids, 10);
    }

    const r5 = ((hits5 / evalItems.length) * 100).toFixed(1);
    const r10 = ((hits10 / evalItems.length) * 100).toFixed(1);
    console.log(
      `${exp.name.padEnd(40)} | Recall@5: ${r5}% (${hits5}/${evalItems.length}) | Recall@10: ${r10}% (${hits10}/${evalItems.length})`
    );
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
