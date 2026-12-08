import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";

interface Config {
  chunking: {
    chunkSizeTokens: number;
    overlapRatio: number;
  };
  ingestion: {
    cleanedOutputPath?: string;
    chunksOutputPath?: string;
    minChunkTokens?: number;
  };
}

interface CleanedDocument {
  doc_id: string;
  title: string;
  url: string;
  text: string;
  char_count: number;
  source: string;
  license: string;
}

export interface ChunkRecord {
  chunk_id: string;
  doc_id: string;
  chunk_index: number;
  title: string;
  url: string;
  text: string;
  token_count: number;
  source: string;
  license: string;
}

function tokenizeWords(text: string): string[] {
  return text.trim().split(/\s+/).filter(Boolean);
}

export function chunkDocument(
  doc: CleanedDocument,
  chunkSize: number,
  overlapRatio: number,
  minChunkTokens: number
): ChunkRecord[] {
  const tokens = tokenizeWords(doc.text);
  if (tokens.length === 0) return [];

  const clampedOverlap = Math.min(0.4, Math.max(0, overlapRatio));
  const step = Math.max(1, Math.floor(chunkSize * (1 - clampedOverlap)));

  const chunks: ChunkRecord[] = [];
  let start = 0;
  let chunkIndex = 0;

  while (start < tokens.length) {
    const end = Math.min(start + chunkSize, tokens.length);
    const slice = tokens.slice(start, end);

    if (slice.length >= minChunkTokens || chunks.length === 0) {
      chunks.push({
        chunk_id: `${doc.doc_id}_c${chunkIndex}`,
        doc_id: doc.doc_id,
        chunk_index: chunkIndex,
        title: doc.title,
        url: doc.url,
        text: slice.join(" "),
        token_count: slice.length,
        source: doc.source,
        license: doc.license
      });
      chunkIndex += 1;
    }

    if (end >= tokens.length) break;
    start += step;
  }

  return chunks;
}

export async function main(): Promise<void> {
  const configPath = path.resolve("config/default.json");
  const cfg = JSON.parse(fs.readFileSync(configPath, "utf-8")) as Config;

  const cleanedRelPath = cfg.ingestion.cleanedOutputPath ?? "data/processed/spaceflight_cleaned.jsonl";
  const chunksRelPath = cfg.ingestion.chunksOutputPath ?? "data/processed/spaceflight_chunks.jsonl";
  const cleanedAbsPath = path.resolve(cleanedRelPath);
  const chunksAbsPath = path.resolve(chunksRelPath);

  const chunkSize = cfg.chunking.chunkSizeTokens;
  const overlapRatio = cfg.chunking.overlapRatio;
  const minChunkTokens = cfg.ingestion.minChunkTokens ?? 20;

  if (!fs.existsSync(cleanedAbsPath)) {
    console.error(`Cleaned file not found: ${cleanedAbsPath}`);
    process.exit(1);
  }

  fs.mkdirSync(path.dirname(chunksAbsPath), { recursive: true });
  const outStream = fs.createWriteStream(chunksAbsPath, { encoding: "utf-8" });

  const rl = readline.createInterface({
    input: fs.createReadStream(cleanedAbsPath, { encoding: "utf-8" }),
    crlfDelay: Infinity
  });

  let docCount = 0;
  let totalChunks = 0;
  let totalTokens = 0;

  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;

    docCount += 1;
    const doc = JSON.parse(trimmed) as CleanedDocument;
    const docChunks = chunkDocument(doc, chunkSize, overlapRatio, minChunkTokens);

    for (const chunk of docChunks) {
      outStream.write(`${JSON.stringify(chunk)}\n`);
      totalChunks += 1;
      totalTokens += chunk.token_count;
    }
  }

  await new Promise<void>((resolve, reject) => {
    outStream.end(() => resolve());
    outStream.on("error", reject);
  });

  const avgTokens = totalChunks > 0 ? (totalTokens / totalChunks).toFixed(1) : "0";
  const fileSizeMb = (fs.statSync(chunksAbsPath).size / (1024 * 1024)).toFixed(2);

  console.log("=== Chunking Summary ===");
  console.log(`Processed documents: ${docCount}`);
  console.log(`Total chunks:        ${totalChunks}`);
  console.log(`Avg chunk size:      ${avgTokens} tokens`);
  console.log(`Chunk size / overlap:${chunkSize} / ${Math.round(overlapRatio * 100)}%`);
  console.log(`Output file:         ${chunksRelPath} (${fileSizeMb} MB)`);
}

main().catch((err) => {
  console.error("Chunking failed:", err);
  process.exit(1);
});
