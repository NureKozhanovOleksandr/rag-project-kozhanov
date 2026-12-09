import fs from "node:fs";
import path from "node:path";

interface IndexedMetadata {
  vectorIndex: number;
  chunkId: string;
  docId: string | number | null;
  chunkIndex: number | null;
  title: string;
  url: string;
  text: string;
}

const META_PATH = path.resolve("data/index/metadata.jsonl");
const lines = fs.readFileSync(META_PATH, "utf-8").trim().split("\n");
const records: IndexedMetadata[] = lines.map((line) => JSON.parse(line));

const candidates = records.filter((r) => r.text.length >= 250);
const step = Math.floor(candidates.length / 25);

for (let i = 0; i < 25; i++) {
  const item = candidates[i * step];
  console.log(`=== [${i + 1}] chunk_id: ${item.chunkId} | title: "${item.title}" ===`);
  console.log(item.text.replace(/\s+/g, " ").slice(0, 320) + "...\n");
}
