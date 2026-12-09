import fs from "node:fs";
import path from "node:path";
import { createHybridSearcher } from "../retrieval/hybrid.js";
import { generateGroundedAnswer } from "../generation/generate.js";

interface MetamorphicPair {
  id: string;
  targetChunkIds: string[];
  originalQuery: string;
  paraphrasedQuery: string;
}

const PAIRS: MetamorphicPair[] = [
  {
    id: "MT-01",
    targetChunkIds: ["168_c0"],
    originalQuery: "Why are comets often described as dirty snowballs?",
    paraphrasedQuery: "What makes astronomers refer to comets as dirty snowballs?",
  },
  {
    id: "MT-02",
    targetChunkIds: ["115532_c0", "24510_c4"],
    originalQuery: "Which Apollo mission suffered an oxygen tank explosion in April 1970?",
    paraphrasedQuery: "During which 1970 Apollo spaceflight did an oxygen tank explode?",
  },
  {
    id: "MT-03",
    targetChunkIds: ["92466_c0"],
    originalQuery: "When did NASA's New Horizons spacecraft arrive at the Pluto-Charon system?",
    paraphrasedQuery: "On what date did the New Horizons probe reach Pluto and Charon?",
  },
];

const MODEL = process.env.OLLAMA_MODEL || "qwen2.5:7b";
const OUT_PATH = path.resolve("reports/lab-5/metamorphic-results.json");

async function main(): Promise<void> {
  const hybrid = await createHybridSearcher(60, 20);
  const reportRows = [];

  console.log("=================================================================");
  console.log("METAMORPHIC TESTS (PARAPHRASE INVARIANCE)\n");

  for (const pair of PAIRS) {
    const origChunks = await hybrid.search(pair.originalQuery, 5);
    const paraChunks = await hybrid.search(pair.paraphrasedQuery, 5);

    const origRecallHit = pair.targetChunkIds.some((id) =>
      origChunks.some((c) => c.chunkId === id)
    );
    const paraRecallHit = pair.targetChunkIds.some((id) =>
      paraChunks.some((c) => c.chunkId === id)
    );

    const origGen = await generateGroundedAnswer(pair.originalQuery, origChunks, MODEL);
    const paraGen = await generateGroundedAnswer(pair.paraphrasedQuery, paraChunks, MODEL);

    const origSet = new Set(origGen.citedChunkIds);
    const paraSet = new Set(paraGen.citedChunkIds);
    const intersection = Array.from(origSet).filter((id) => paraSet.has(id));
    const unionSize = new Set([...origSet, ...paraSet]).size;
    const citationJaccard = unionSize > 0 ? Number((intersection.length / unionSize).toFixed(2)) : 0;

    const invariantPassed =
      origRecallHit &&
      paraRecallHit &&
      origGen.contractValid &&
      paraGen.contractValid &&
      intersection.length > 0;

    const row = {
      id: pair.id,
      originalQuery: pair.originalQuery,
      paraphrasedQuery: pair.paraphrasedQuery,
      origRecallHit,
      paraRecallHit,
      origCitedIds: origGen.citedChunkIds,
      paraCitedIds: paraGen.citedChunkIds,
      sharedCitedIds: intersection,
      citationJaccard,
      origAnswer: origGen.answer,
      paraAnswer: paraGen.answer,
      invariantPassed,
    };
    reportRows.push(row);

    console.log(`[${pair.id}] Invariant Passed: ${invariantPassed ? "PASS" : "FAIL"}`);
    console.log(`   Original   : "${pair.originalQuery}" -> Cited: [${origGen.citedChunkIds.join(", ")}]`);
    console.log(`   Paraphrase : "${pair.paraphrasedQuery}" -> Cited: [${paraGen.citedChunkIds.join(", ")}]`);
    console.log(`   Recall@5   : orig=${origRecallHit}, para=${paraRecallHit} | Shared citations: [${intersection.join(", ")}] (Jaccard=${citationJaccard})\n`);
  }

  console.log("=================================================================");
  fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });
  fs.writeFileSync(OUT_PATH, JSON.stringify({ model: MODEL, results: reportRows }, null, 2), "utf-8");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
