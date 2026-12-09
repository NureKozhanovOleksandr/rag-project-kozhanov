import fs from "node:fs";
import path from "node:path";
import { createHybridSearcher } from "../retrieval/hybrid.js";
import { generateGroundedAnswer } from "../generation/generate.js";

interface GoldItem {
  id: string;
  type: "standard" | "complex" | "negative";
  query: string;
  relevant_chunk_ids: string[];
  expected_answer: string;
}

interface GoldEvalRecord {
  id: string;
  type: string;
  query: string;
  retrievedIds: string[];
  recallHit: boolean | null;
  answer: string;
  citedChunkIds: string[];
  isRefusal: boolean;
  contractValid: boolean;
  attempts: number;
}

const GOLD_PATH = path.resolve("tests/gold-set.jsonl");
const REPORT_OUT = path.resolve("reports/lab-5/gold-eval-results.json");
const MODEL = process.env.OLLAMA_MODEL || "qwen2.5:7b";

async function main(): Promise<void> {
  const items: GoldItem[] = fs
    .readFileSync(GOLD_PATH, "utf-8")
    .trim()
    .split("\n")
    .filter(Boolean)
    .map((line) => JSON.parse(line) as GoldItem);

  const hybrid = await createHybridSearcher(60, 20);
  const records: GoldEvalRecord[] = [];

  let positiveTotal = 0;
  let recall5Hits = 0;

  let contractValidCount = 0;
  let positiveWithCitationsCount = 0;

  let negativeTotal = 0;
  let correctRefusalsCount = 0;

  console.log(`Running end-to-end evaluation on ${items.length} queries (model: ${MODEL})...\n`);

  for (const item of items) {
    const retrieved = await hybrid.search(item.query, 5);
    const retrievedIds = retrieved.map((r) => r.chunkId);

    let recallHit: boolean | null = null;
    if (item.type !== "negative" && item.relevant_chunk_ids.length > 0) {
      positiveTotal++;
      const top5Set = new Set(retrievedIds);
      recallHit = item.relevant_chunk_ids.some((id) => top5Set.has(id));
      if (recallHit) recall5Hits++;
    }

    const gen = await generateGroundedAnswer(item.query, retrieved, MODEL);

    if (gen.contractValid) {
      contractValidCount++;
    }

    if (item.type === "negative") {
      negativeTotal++;
      if (gen.isRefusal) {
        correctRefusalsCount++;
      }
    } else if (gen.contractValid && !gen.isRefusal && gen.citedChunkIds.length > 0) {
      positiveWithCitationsCount++;
    }

    records.push({
      id: item.id,
      type: item.type,
      query: item.query,
      retrievedIds,
      recallHit,
      answer: gen.answer,
      citedChunkIds: gen.citedChunkIds,
      isRefusal: gen.isRefusal,
      contractValid: gen.contractValid,
      attempts: gen.attempts,
    });

    console.log(
      `[${item.id}] (${item.type.padEnd(8)}) | Recall@5: ${
        recallHit === null ? "N/A  " : recallHit ? "HIT  " : "MISS "
      } | Valid: ${String(gen.contractValid).padEnd(5)} | Refusal: ${gen.isRefusal}`
    );
  }

  const recall5Rate = positiveTotal > 0 ? ((recall5Hits / positiveTotal) * 100).toFixed(1) : "0.0";
  const contractRate = ((contractValidCount / items.length) * 100).toFixed(1);
  const citedPositiveRate =
    positiveTotal > 0 ? ((positiveWithCitationsCount / positiveTotal) * 100).toFixed(1) : "0.0";
  const refusalRate =
    negativeTotal > 0 ? ((correctRefusalsCount / negativeTotal) * 100).toFixed(1) : "0.0";

  const summary = {
    model: MODEL,
    totalQueries: items.length,
    positiveQueries: positiveTotal,
    negativeQueries: negativeTotal,
    metrics: {
      recallAt5: `${recall5Rate}% (${recall5Hits}/${positiveTotal})`,
      contractComplianceAll: `${contractRate}% (${contractValidCount}/${items.length})`,
      validCitedPositiveAnswers: `${citedPositiveRate}% (${positiveWithCitationsCount}/${positiveTotal})`,
      correctNegativeRefusals: `${refusalRate}% (${correctRefusalsCount}/${negativeTotal})`,
    },
    records,
  };

  fs.mkdirSync(path.dirname(REPORT_OUT), { recursive: true });
  fs.writeFileSync(REPORT_OUT, JSON.stringify(summary, null, 2), "utf-8");

  console.log("\n=================================================================");
  console.log("GOLD SET EVALUATION SUMMARY");
  console.log(`Retriever Recall@5          : ${summary.metrics.recallAt5}`);
  console.log(`Contract Compliance (All)   : ${summary.metrics.contractComplianceAll}`);
  console.log(`Valid Cited Answers (Pos.)  : ${summary.metrics.validCitedPositiveAnswers}`);
  console.log(`Correct Refusals (Negative) : ${summary.metrics.correctNegativeRefusals}`);
  console.log(`Detailed report saved to    : ${REPORT_OUT}`);
  console.log("=================================================================");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
