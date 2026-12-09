import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";
import { pipeline, type FeatureExtractionPipeline } from "@huggingface/transformers";

interface IndexedMetadata {
  vectorIndex: number;
  chunkId: string;
  docId: string | number | null;
  chunkIndex: number | null;
  title: string;
  url: string;
  text: string;
}

interface IndexManifest {
  model: string;
  count: number;
  dimension: number;
  metric: string;
}

export interface SearchResult {
  rank: number;
  chunkId: string;
  docId: string | number | null;
  chunkIndex: number | null;
  title: string;
  url: string;
  score: number;
  text: string;
}

const INDEX_DIR = path.resolve("data/index");

export async function loadIndex(indexDir = INDEX_DIR) {
  const manifest = JSON.parse(
    fs.readFileSync(path.join(indexDir, "manifest.json"), "utf-8")
  ) as IndexManifest;

  const rawBuf = fs.readFileSync(path.join(indexDir, "vectors.f32"));
  const vectors = new Float32Array(
    rawBuf.buffer,
    rawBuf.byteOffset,
    manifest.count * manifest.dimension
  );

  const metadata: IndexedMetadata[] = [];
  const rl = readline.createInterface({
    input: fs.createReadStream(path.join(indexDir, "metadata.jsonl"), { encoding: "utf-8" }),
    crlfDelay: Infinity,
  });

  for await (const line of rl) {
    const trimmed = line.trim();
    if (trimmed) {
      metadata.push(JSON.parse(trimmed) as IndexedMetadata);
    }
  }

  return { manifest, vectors, metadata };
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

export function searchTopK(
  queryVec: Float32Array,
  vectors: Float32Array,
  metadata: IndexedMetadata[],
  dim: number,
  topK = 5
): SearchResult[] {
  const scores: { idx: number; score: number }[] = [];

  for (let i = 0; i < metadata.length; i++) {
    const offset = i * dim;
    let dot = 0;
    for (let j = 0; j < dim; j++) {
      dot += queryVec[j] * vectors[offset + j];
    }
    scores.push({ idx: i, score: dot });
  }

  scores.sort((a, b) => b.score - a.score);

  return scores.slice(0, topK).map((item, rankIdx) => {
    const meta = metadata[item.idx];
    return {
      rank: rankIdx + 1,
      chunkId: meta.chunkId,
      docId: meta.docId,
      chunkIndex: meta.chunkIndex,
      title: meta.title,
      url: meta.url,
      score: Number(item.score.toFixed(4)),
      text: meta.text,
    };
  });
}

async function runCli(): Promise<void> {
  const args = process.argv.slice(2);
  let topK = 5;
  const queryParts: string[] = [];

  for (let i = 0; i < args.length; i++) {
    if ((args[i] === "--k" || args[i] === "-k") && args[i + 1]) {
      topK = Number(args[i + 1]) || 5;
      i++;
    } else {
      queryParts.push(args[i]);
    }
  }

  const query = queryParts.join(" ").trim();
  if (!query) {
    console.error('Usage: npx tsx src/retrieval/search.ts "your query" [--k 5]');
    process.exit(1);
  }

  const { manifest, vectors, metadata } = await loadIndex();
  const extractor = (await pipeline("feature-extraction", manifest.model, {
    dtype: "fp32",
  })) as unknown as FeatureExtractionPipeline;

  const output = await extractor(query, {
    pooling: "mean",
    normalize: true,
  });
  const dim = output.dims[output.dims.length - 1];
  const queryVec = l2Normalize((output.data as Float32Array).subarray(0, dim));

  const results = searchTopK(queryVec, vectors, metadata, dim, topK);

  console.log(`\nQuery: "${query}" | Top-${topK}\n`);
  for (const r of results) {
    const preview = r.text.replace(/\s+/g, " ").slice(0, 180);
    console.log(
      `#${r.rank} | score: ${r.score} | chunk_id: ${r.chunkId} | title: "${r.title}"`
    );
    console.log(`   ${preview}${r.text.length > 180 ? "..." : ""}\n`);
  }
}

const isMain = process.argv[1]?.endsWith("search.ts") || process.argv[1]?.endsWith("search.js");
if (isMain) {
  runCli().catch((err) => {
    console.error(err);
    process.exit(1);
  });
}
