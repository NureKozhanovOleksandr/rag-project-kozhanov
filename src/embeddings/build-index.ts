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

interface SearchResult {
  rank: number;
  score: number;
  chunkId: string;
  docId: string | number | null;
  chunkIndex: number | null;
  title: string;
  snippet: string;
}

const INDEX_DIR = path.resolve("data/index");
const MODEL_NAME = "Xenova/all-MiniLM-L6-v2";
const TOP_K = 5;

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

async function loadMetadata(filePath: string): Promise<IndexedMetadata[]> {
  const items: IndexedMetadata[] = [];
  const stream = fs.createReadStream(filePath, { encoding: "utf-8" });
  const rl = readline.createInterface({ input: stream, crlfDelay: Infinity });

  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    items.push(JSON.parse(trimmed) as IndexedMetadata);
  }
  return items;
}

function dotProduct(a: Float32Array, flatVectors: Float32Array, offset: number, dim: number): number {
  let sum = 0;
  for (let i = 0; i < dim; i++) {
    sum += a[i] * flatVectors[offset + i];
  }
  return sum;
}

async function main(): Promise<void> {
  const query = process.argv.slice(2).join(" ").trim();
  if (!query) {
    console.error('Usage: npx tsx src/retrieval/search.ts "query"');
    process.exit(1);
  }

  const vectorsPath = path.join(INDEX_DIR, "vectors.f32");
  const metaPath = path.join(INDEX_DIR, "metadata.jsonl");

  const metadata = await loadMetadata(metaPath);
  const count = metadata.length;

  const rawBuf = fs.readFileSync(vectorsPath);
  const flatVectors = new Float32Array(
    rawBuf.buffer,
    rawBuf.byteOffset,
    rawBuf.byteLength / Float32Array.BYTES_PER_ELEMENT
  );

  const dim = Math.floor(flatVectors.length / count);

  const extractor = (await pipeline("feature-extraction", MODEL_NAME, {
    dtype: "fp32",
  })) as unknown as FeatureExtractionPipeline;

  const output = await extractor(query, {
    pooling: "mean",
    normalize: true,
  });

  const queryVec = l2Normalize(
    (output.data as Float32Array).subarray(0, dim)
  );

  const scored: { idx: number; score: number }[] = [];
  for (let i = 0; i < count; i++) {
    const score = dotProduct(queryVec, flatVectors, i * dim, dim);
    scored.push({ idx: i, score });
  }

  scored.sort((a, b) => b.score - a.score);

  const results: SearchResult[] = scored.slice(0, TOP_K).map((item, index) => {
    const meta = metadata[item.idx];
    const cleanText = meta.text.replace(/\s+/g, " ").trim();
    return {
      rank: index + 1,
      score: Number(item.score.toFixed(4)),
      chunkId: meta.chunkId,
      docId: meta.docId,
      chunkIndex: meta.chunkIndex,
      title: meta.title,
      snippet: cleanText.slice(0, 180) + (cleanText.length > 180 ? "..." : ""),
    };
  });

  console.log(`\nQuery: "${query}"\n`);
  for (const r of results) {
    console.log(
      `#${r.rank} | score: ${r.score} | chunk_id: ${r.chunkId} | title: "${r.title}"`
    );
    console.log(`   ${r.snippet}\n`);
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
