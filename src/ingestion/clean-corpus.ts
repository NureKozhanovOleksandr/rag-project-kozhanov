import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";

interface Config {
  ingestion: {
    rawOutputPath: string;
    cleanedOutputPath?: string;
    minCleanedChars?: number;
    sampleCount?: number;
    sampleSeed?: number;
  };
}

interface RawDocument {
  doc_id: string;
  title: string;
  url: string;
  text: string;
  source: string;
  license: string;
}

export interface CleanedDocument {
  doc_id: string;
  title: string;
  url: string;
  text: string;
  char_count: number;
  source: string;
  license: string;
}

const HTML_ENTITIES: Record<string, string> = {
  "&amp;": "&",
  "&lt;": "<",
  "&gt;": ">",
  "&quot;": '"',
  "&#39;": "'",
  "&apos;": "'",
  "&nbsp;": " "
};

function decodeBasicEntities(input: string): string {
  return input
    .replace(/&(amp|lt|gt|quot|#39|apos|nbsp);/gi, (match) => {
      return HTML_ENTITIES[match.toLowerCase()] ?? match;
    })
    .replace(/&#(\d+);/g, (_, code) => {
      const num = Number(code);
      return Number.isFinite(num) ? String.fromCodePoint(num) : _;
    })
    .replace(/&#x([0-9a-f]+);/gi, (_, hex) => {
      const num = Number.parseInt(hex, 16);
      return Number.isFinite(num) ? String.fromCodePoint(num) : _;
    });
}

export function cleanText(rawText: string): string {
  let text = rawText.normalize("NFC").replace(/[\u0000-\u0008\u000B\u000C\u000E-\u001F\u007F]/g, "");

  text = text.replace(/<script[\s\S]*?<\/script>/gi, " ");
  text = text.replace(/<style[\s\S]*?<\/style>/gi, " ");
  text = text.replace(/<[^>]+>/g, " ");
  text = decodeBasicEntities(text);

  text = text
    .replace(/\r\n/g, "\n")
    .replace(/[ \t\f\v]+/g, " ")
    .replace(/ *\n */g, "\n")
    .replace(/\n{3,}/g, "\n\n")
    .trim();

  return text.normalize("NFC");
}

function createSeededRandom(seed: number): () => number {
  let state = seed >>> 0;
  return () => {
    state = (1664525 * state + 1013904223) >>> 0;
    return state / 0x100000000;
  };
}

function pickRandomSample<T>(items: T[], count: number, seed: number): T[] {
  if (items.length <= count) return [...items];
  const rand = createSeededRandom(seed);
  const copy = [...items];
  for (let i = copy.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1));
    [copy[i], copy[j]] = [copy[j], copy[i]];
  }
  return copy.slice(0, count);
}

export async function main(): Promise<void> {
  const configPath = path.resolve("config/default.json");
  const cfg = JSON.parse(fs.readFileSync(configPath, "utf-8")) as Config;

  const rawPath = path.resolve(cfg.ingestion.rawOutputPath);
  const cleanedRelPath = cfg.ingestion.cleanedOutputPath ?? "data/processed/spaceflight_cleaned.jsonl";
  const cleanedAbsPath = path.resolve(cleanedRelPath);
  const minChars = cfg.ingestion.minCleanedChars ?? 100;
  const sampleCount = cfg.ingestion.sampleCount ?? 10;
  const sampleSeed = cfg.ingestion.sampleSeed ?? 42;

  if (!fs.existsSync(rawPath)) {
    console.error(`Raw file not found: ${rawPath}`);
    process.exit(1);
  }

  fs.mkdirSync(path.dirname(cleanedAbsPath), { recursive: true });
  const outStream = fs.createWriteStream(cleanedAbsPath, { encoding: "utf-8" });

  const rl = readline.createInterface({
    input: fs.createReadStream(rawPath, { encoding: "utf-8" }),
    crlfDelay: Infinity
  });

  let totalRaw = 0;
  let droppedShort = 0;
  let totalCleaned = 0;
  const cleanedDocs: CleanedDocument[] = [];

  for await (const line of rl) {
    const trimmed = line.trim();
    if (!trimmed) continue;

    totalRaw += 1;
    const rawDoc = JSON.parse(trimmed) as RawDocument;
    const cleanedTitle = cleanText(rawDoc.title);
    const cleanedBody = cleanText(rawDoc.text);

    if (cleanedBody.length < minChars) {
      droppedShort += 1;
      continue;
    }

    const doc: CleanedDocument = {
      doc_id: rawDoc.doc_id,
      title: cleanedTitle,
      url: rawDoc.url,
      text: cleanedBody,
      char_count: cleanedBody.length,
      source: rawDoc.source,
      license: rawDoc.license
    };

    outStream.write(`${JSON.stringify(doc)}\n`);
    cleanedDocs.push(doc);
    totalCleaned += 1;
  }

  await new Promise<void>((resolve, reject) => {
    outStream.end(() => resolve());
    outStream.on("error", reject);
  });

  console.log("=== Cleaning Summary ===");
  console.log(`Raw documents:      ${totalRaw}`);
  console.log(`Dropped (<${minChars} ch): ${droppedShort}`);
  console.log(`Cleaned documents:  ${totalCleaned}`);
  console.log(`Saved to:           ${cleanedRelPath}\n`);

  const samples = pickRandomSample(cleanedDocs, sampleCount, sampleSeed);
  console.log(`=== Manual Inspection Sample (${samples.length} random cleaned docs, seed=${sampleSeed}) ===\n`);

  samples.forEach((doc, idx) => {
    const preview = doc.text.length > 350 ? `${doc.text.slice(0, 350)}...` : doc.text;
    console.log(`--- [${idx + 1}] ${doc.title} (id: ${doc.doc_id}, chars: ${doc.char_count}) ---`);
    console.log(preview);
    console.log("");
  });
}

main().catch((err) => {
  console.error("Cleaning failed:", err);
  process.exit(1);
});

