import fs from "node:fs";
import path from "node:path";
import { createHybridSearcher } from "../retrieval/hybrid.js";
import { generateGroundedAnswer } from "../generation/generate.js";

interface CliOptions {
  query: string;
  topK: number;
  model: string;
  outPath: string | null;
}

function parseArgs(argv: string[]): CliOptions {
  let topK = 4;
  let model = process.env.OLLAMA_MODEL || "qwen2.5:7b";
  let outPath: string | null = null;
  const queryParts: string[] = [];

  for (let i = 0; i < argv.length; i++) {
    const arg = argv[i];
    if ((arg === "--k" || arg === "-k") && argv[i + 1]) {
      topK = Number(argv[i + 1]) || 4;
      i++;
    } else if ((arg === "--model" || arg === "-m") && argv[i + 1]) {
      model = argv[i + 1];
      i++;
    } else if ((arg === "--out" || arg === "-o") && argv[i + 1]) {
      outPath = argv[i + 1];
      i++;
    } else {
      queryParts.push(arg);
    }
  }

  return {
    query: queryParts.join(" ").trim(),
    topK,
    model,
    outPath,
  };
}

async function main(): Promise<void> {
  const options = parseArgs(process.argv.slice(2));

  if (!options.query) {
    console.error(
      'Usage: npx tsx src/cli/ask.ts "your question" [--k 4] [--model qwen2.5:7b] [--out output.json]'
    );
    process.exit(1);
  }

  const hybrid = await createHybridSearcher(60, 20);
  const retrievedChunks = await hybrid.search(options.query, options.topK);

  const generation = await generateGroundedAnswer(
    options.query,
    retrievedChunks,
    options.model
  );

  const payload = {
    query: options.query,
    model: options.model,
    topK: options.topK,
    retrieved: retrievedChunks.map((c) => ({
      rank: c.rank,
      chunkId: c.chunkId,
      title: c.title,
      rrfScore: c.rrfScore,
      denseRank: c.denseRank,
      bm25Rank: c.bm25Rank,
    })),
    answer: generation.answer,
    citedChunkIds: generation.citedChunkIds,
    isRefusal: generation.isRefusal,
    contractValid: generation.contractValid,
    attempts: generation.attempts,
    validationError: generation.validationError,
  };

  if (options.outPath) {
    const resolvedOut = path.resolve(options.outPath);
    fs.mkdirSync(path.dirname(resolvedOut), { recursive: true });
    fs.writeFileSync(resolvedOut, JSON.stringify(payload, null, 2), "utf-8");
    console.log(`JSON response saved to: ${resolvedOut}`);
    return;
  }

  console.log("=================================================================");
  console.log(`QUERY: ${payload.query}`);
  console.log(`MODEL: ${payload.model} | TOP-K: ${payload.topK}\n`);

  console.log("--- HYBRID RRF CONTEXT ---");
  for (const r of payload.retrieved) {
    console.log(
      `#${r.rank} | chunk_id: ${r.chunkId} | title: "${r.title}" | rrf: ${r.rrfScore} (dense: ${r.denseRank ?? "-"}, bm25: ${r.bm25Rank ?? "-"})`
    );
  }

  console.log("\n--- GENERATED ANSWER ---");
  console.log(payload.answer);

  console.log("\n--- CONTRACT METADATA ---");
  console.log(
    `Valid: ${payload.contractValid} | Refusal: ${payload.isRefusal} | Attempts: ${payload.attempts} | Cited IDs: [${payload.citedChunkIds.join(", ")}]`
  );
  console.log("=================================================================");
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
