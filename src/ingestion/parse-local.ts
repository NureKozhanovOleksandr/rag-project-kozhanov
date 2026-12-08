import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";

interface Config {
  dataset: {
    source: string;
    config: string;
    license: string;
  };
  ingestion: {
    targetDocCount: number;
    rawOutputPath: string;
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

interface WikiRecord {
  id?: string | number;
  url?: string;
  title?: string;
  text?: string;
  row?: {
    id?: string | number;
    url?: string;
    title?: string;
    text?: string;
  };
}

const SPACE_KEYWORDS = [
  "spaceflight",
  "spacecraft",
  "rocket",
  "launch vehicle",
  "orbit",
  "orbital",
  "satellite",
  "astronaut",
  "nasa",
  "spacex",
  "esa",
  "apollo",
  "space shuttle",
  "international space station",
  "propulsion",
  "thruster",
  "payload",
  "reentry",
  "re-entry",
  "interplanetary",
  "lunar",
  "mars rover",
  "aerospace",
];

export function isSpaceRelated(title: string, text: string): boolean {
  const lowerTitle = title.toLowerCase();
  const sampleText = text.slice(0, 2000).toLowerCase();

  if (SPACE_KEYWORDS.some((kw) => lowerTitle.includes(kw))) {
    return true;
  }

  let hits = 0;
  for (const kw of SPACE_KEYWORDS) {
    if (sampleText.includes(kw)) {
      hits += 1;
      if (hits >= 2) return true;
    }
  }
  return false;
}

function extractRecord(raw: WikiRecord, fallbackIdx: number): RawDocument | null {
  const payload = raw.row ?? raw;
  const title = payload.title?.trim() ?? "";
  const text = payload.text ?? "";
  if (!title || !text) return null;

  return {
    doc_id: payload.id !== undefined ? String(payload.id) : `local-${fallbackIdx}`,
    title,
    url: payload.url ?? "",
    text,
    source: "",
    license: ""
  };
}

export async function main(): Promise<void> {
  const inputArg = process.argv[2];
  if (!inputArg) {
    console.error("Usage: npx tsx src/ingestion/parse-local.ts <path-to-jsonl-or-json>");
    process.exit(1);
  }

  const configPath = path.resolve("config/default.json");
  const cfg = JSON.parse(fs.readFileSync(configPath, "utf-8")) as Config;

  const inputAbsPath = path.resolve(inputArg);
  const outputAbsPath = path.resolve(cfg.ingestion.rawOutputPath);
  fs.mkdirSync(path.dirname(outputAbsPath), { recursive: true });

  const outStream = fs.createWriteStream(outputAbsPath, { encoding: "utf-8" });
  const seenIds = new Set<string>();

  let scanned = 0;
  let collected = 0;
  const target = cfg.ingestion.targetDocCount;
  const sourceLabel = `${cfg.dataset.source} (${cfg.dataset.config})`;

  const rl = readline.createInterface({
    input: fs.createReadStream(inputAbsPath, { encoding: "utf-8" }),
    crlfDelay: Infinity
  });

  for await (const line of rl) {
    if (collected >= target) break;
    const trimmed = line.trim();
    if (!trimmed || trimmed === "[" || trimmed === "]") continue;

    const cleanLine = trimmed.endsWith(",") ? trimmed.slice(0, -1) : trimmed;
    let parsed: WikiRecord;
    try {
      parsed = JSON.parse(cleanLine) as WikiRecord;
    } catch {
      continue;
    }

    scanned += 1;
    const extracted = extractRecord(parsed, scanned);
    if (!extracted || seenIds.has(extracted.doc_id)) continue;

    if (isSpaceRelated(extracted.title, extracted.text)) {
      const doc: RawDocument = {
        ...extracted,
        source: sourceLabel,
        license: cfg.dataset.license
      };
      outStream.write(`${JSON.stringify(doc)}\n`);
      seenIds.add(doc.doc_id);
      collected += 1;

      if (collected % 100 === 0 || collected === target) {
        console.log(`Collected ${collected}/${target} (scanned ${scanned} lines)...`);
      }
    }
  }

  await new Promise<void>((resolve, reject) => {
    outStream.end(() => resolve());
    outStream.on("error", reject);
  });

  console.log(`Done. Saved ${collected} documents to ${cfg.ingestion.rawOutputPath} (scanned: ${scanned}).`);
}

main().catch((err) => {
  console.error("Local parsing failed:", err);
  process.exit(1);
});
