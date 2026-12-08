import fs from "node:fs";
import path from "node:path";
import { isSpaceRelated } from './parse-local';

interface Config {
  dataset: {
    source: string;
    config: string;
    split: string;
    license: string;
    targetDocsRange: [number, number];
  };
  ingestion: {
    targetDocCount: number;
    batchSize: number;
    maxScannedRows: number;
    rawOutputPath: string;
    requestDelayMs?: number;
  };
}

interface HfRowItem {
  row_idx: number;
  row: {
    id?: string;
    url?: string;
    title?: string;
    text?: string;
  };
}

interface HfRowsResponse {
  rows: HfRowItem[];
}

export interface RawDocument {
  doc_id: string;
  title: string;
  url: string;
  text: string;
  source: string;
  license: string;
}

function sleep(ms: number): Promise<void> {
  return new Promise((resolve) => setTimeout(resolve, ms));
}

function parseStartOffset(argv: string[]): number {
  const idx = argv.indexOf("--offset");
  if (idx !== -1 && argv[idx + 1]) {
    const parsed = Number(argv[idx + 1]);
    if (!Number.isNaN(parsed) && parsed >= 0) {
      return parsed;
    }
  }
  return 0;
}

function loadExistingDocIds(filePath: string): Set<string> {
  const ids = new Set<string>();
  if (!fs.existsSync(filePath)) return ids;

  const content = fs.readFileSync(filePath, "utf-8");
  for (const line of content.split("\n")) {
    const trimmed = line.trim();
    if (!trimmed) continue;
    try {
      const parsed = JSON.parse(trimmed) as Partial<RawDocument>;
      if (parsed.doc_id) ids.add(String(parsed.doc_id));
    } catch {
    }
  }
  return ids;
}

async function fetchBatchWithRetry(
  dataset: string,
  configName: string,
  split: string,
  offset: number,
  length: number,
  maxRetries = 6
): Promise<HfRowsResponse> {
  const params = new URLSearchParams({
    dataset,
    config: configName,
    split,
    offset: String(offset),
    length: String(length)
  });
  const url = `https://datasets-server.huggingface.co/rows?${params.toString()}`;

  const headers: Record<string, string> = {};
  const hfToken = process.env.HF_TOKEN?.trim();
  if (hfToken) {
    headers.Authorization = `Bearer ${hfToken}`;
  }

  for (let attempt = 0; attempt <= maxRetries; attempt++) {
    const res = await fetch(url, { headers });

    if (res.ok) {
      return (await res.json()) as HfRowsResponse;
    }

    if ((res.status === 429 || res.status >= 500) && attempt < maxRetries) {
      const retryAfterHeader = res.headers.get("retry-after");
      const retryAfterSec = retryAfterHeader ? Number(retryAfterHeader) : NaN;
      const waitMs =
        !Number.isNaN(retryAfterSec) && retryAfterSec > 0
          ? retryAfterSec * 1000
          : Math.min(20000, 3000 * 2 ** attempt);

      console.warn(
        `\nRate limited / server error (${res.status}) at offset=${offset}. Retrying in ${Math.round(waitMs / 1000)}s (attempt ${attempt + 1}/${maxRetries})...`
      );
      await sleep(waitMs);
      continue;
    }

    const bodyText = await res.text();
    throw new Error(`Hugging Face API error ${res.status}: ${bodyText.slice(0, 300)}`);
  }

  throw new Error("Unreachable retry loop exit");
}

export async function main(): Promise<void> {
  const configPath = path.resolve("config/default.json");
  const cfg = JSON.parse(fs.readFileSync(configPath, "utf-8")) as Config;

  const {
    targetDocCount,
    batchSize,
    maxScannedRows,
    rawOutputPath,
    requestDelayMs = 1000
  } = cfg.ingestion;

  const outAbsPath = path.resolve(rawOutputPath);
  fs.mkdirSync(path.dirname(outAbsPath), { recursive: true });

  const seenIds = loadExistingDocIds(outAbsPath);
  let collected = seenIds.size;

  const outStream = fs.createWriteStream(outAbsPath, {
    encoding: "utf-8",
    flags: "a"
  });

  let offset = parseStartOffset(process.argv.slice(2));
  let scanned = offset;

  console.log(
    `Fetching from ${cfg.dataset.source} (${cfg.dataset.config}) | existing: ${collected}, target: ${targetDocCount}, start offset: ${offset}...`
  );

  while (collected < targetDocCount && scanned < maxScannedRows) {
    const data = await fetchBatchWithRetry(
      cfg.dataset.source,
      cfg.dataset.config,
      cfg.dataset.split,
      offset,
      batchSize
    );

    if (!data.rows || data.rows.length === 0) {
      console.log("\nNo more rows returned by dataset server.");
      break;
    }

    for (const item of data.rows) {
      scanned += 1;
      const title = item.row.title?.trim() ?? "";
      const text = item.row.text ?? "";
      const docId = item.row.id ? String(item.row.id) : `wiki-${item.row_idx}`;

      if (!title || !text || seenIds.has(docId)) continue;

      if (isSpaceRelated(title, text)) {
        const doc: RawDocument = {
          doc_id: docId,
          title,
          url: item.row.url ?? "",
          text,
          source: `${cfg.dataset.source} (${cfg.dataset.config})`,
          license: cfg.dataset.license
        };

        outStream.write(`${JSON.stringify(doc)}\n`);
        seenIds.add(docId);
        collected += 1;

        if (collected >= targetDocCount) break;
      }
    }

    process.stdout.write(
      `\rCollected: ${collected}/${targetDocCount} | Scanned rows: ${scanned}/${maxScannedRows} (offset: ${offset})`
    );

    offset += data.rows.length;
    if (scanned >= maxScannedRows) break;

    if (collected < targetDocCount && requestDelayMs > 0) {
      await sleep(requestDelayMs);
    }
  }

  await new Promise<void>((resolve, reject) => {
    outStream.end(() => resolve());
    outStream.on("error", reject);
  });

  console.log(
    `\nDone. Total documents in ${rawOutputPath}: ${collected} (scanned up to row: ${scanned}).`
  );
}

main().catch((err) => {
  console.error("\nIngestion failed:", err);
  process.exit(1);
});
