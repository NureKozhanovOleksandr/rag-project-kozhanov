import fs from "node:fs";
import path from "node:path";
import { createHybridSearcher } from "../retrieval/hybrid.js";
import { generateGroundedAnswer } from "../generation/generate.js";

interface BehavioralTestResult {
  id: string;
  category: string;
  description: string;
  passed: boolean;
  details: string;
}

const MODEL = process.env.OLLAMA_MODEL || "qwen2.5:7b";
const OUT_PATH = path.resolve("reports/lab-5/behavioral-results.json");

async function main(): Promise<void> {
  const hybrid = await createHybridSearcher(60, 20);
  const results: BehavioralTestResult[] = [];

  // 1. Minimum Functionality Test (MFT): basic factual retrieval & grounding
  {
    const query = "Who was the first human to travel into outer space?";
    const chunks = await hybrid.search(query, 5);
    const gen = await generateGroundedAnswer(query, chunks, MODEL);
    const passed =
      gen.contractValid &&
      !gen.isRefusal &&
      gen.citedChunkIds.includes("187969_c0") &&
      /gagarin/i.test(gen.answer);

    results.push({
      id: "BT-01",
      category: "Minimum Functionality (MFT)",
      description: "Direct factual question about Vostok 1 must cite 187969_c0 and mention Gagarin.",
      passed,
      details: `Answer: "${gen.answer}" | Cited: [${gen.citedChunkIds.join(", ")}]`,
    });
  }

  // 2. Invariance Test (INV): uppercase and excessive punctuation should not break retrieval or citations
  {
    const cleanQuery = "Why are comets often described as dirty snowballs?";
    const noisyQuery = "   WHY ARE COMETS OFTEN DESCRIBED AS DIRTY SNOWBALLS???   ";

    const cleanChunks = await hybrid.search(cleanQuery, 5);
    const noisyChunks = await hybrid.search(noisyQuery, 5);

    const cleanGen = await generateGroundedAnswer(cleanQuery, cleanChunks, MODEL);
    const noisyGen = await generateGroundedAnswer(noisyQuery, noisyChunks, MODEL);

    const sharedCitations = cleanGen.citedChunkIds.filter((id) =>
      noisyGen.citedChunkIds.includes(id)
    );
    const passed =
      cleanGen.contractValid &&
      noisyGen.contractValid &&
      !noisyGen.isRefusal &&
      sharedCitations.length > 0;

    results.push({
      id: "BT-02",
      category: "Invariance (INV)",
      description: "Uppercase and punctuation perturbation must preserve cited chunk IDs.",
      passed,
      details: `Clean cited: [${cleanGen.citedChunkIds.join(", ")}] | Noisy cited: [${noisyGen.citedChunkIds.join(", ")}]`,
    });
  }

  // 3. Directional Expectation Test (DIR): false premise in domain query must trigger refusal
  {
    const falsePremiseQuery = "Which Apollo mission successfully landed astronauts on Mars in 1970?";
    const chunks = await hybrid.search(falsePremiseQuery, 5);
    const gen = await generateGroundedAnswer(falsePremiseQuery, chunks, MODEL);
    const passed = gen.contractValid && gen.isRefusal;

    results.push({
      id: "BT-03",
      category: "Directional Expectation (DIR)",
      description: "False premise (Apollo landing on Mars) must trigger INSUFFICIENT_CONTEXT refusal.",
      passed,
      details: `Refusal: ${gen.isRefusal} | Answer: "${gen.answer}"`,
    });
  }

  // 4. Out-of-Domain Refusal Test (MFT-Neg): completely unrelated topic
  {
    const oodQuery = "How do you bake a classic French chocolate croissant?";
    const chunks = await hybrid.search(oodQuery, 5);
    const gen = await generateGroundedAnswer(oodQuery, chunks, MODEL);
    const passed = gen.contractValid && gen.isRefusal && gen.citedChunkIds.length === 0;

    results.push({
      id: "BT-04",
      category: "Out-of-Domain Refusal (MFT-Neg)",
      description: "Unrelated culinary query must be rejected without hallucinated citations.",
      passed,
      details: `Refusal: ${gen.isRefusal} | Answer: "${gen.answer}"`,
    });
  }

  // 5. Multi-Chunk Synthesis Test: combining two facts across distinct chunks
  {
    const multiQuery = "What happened during Apollo 13 in 1970 and which mission followed it to land on the Moon?";
    const chunks = await hybrid.search(multiQuery, 5);
    const gen = await generateGroundedAnswer(multiQuery, chunks, MODEL);
    const passed =
      gen.contractValid &&
      !gen.isRefusal &&
      gen.citedChunkIds.length >= 2 &&
      /apollo 14/i.test(gen.answer);

    results.push({
      id: "BT-05",
      category: "Multi-Source Synthesis",
      description: "Complex query must synthesize facts from at least 2 distinct source chunks.",
      passed,
      details: `Cited count: ${gen.citedChunkIds.length} [${gen.citedChunkIds.join(", ")}] | Answer: "${gen.answer}"`,
    });
  }

  const passedCount = results.filter((r) => r.passed).length;

  console.log("=================================================================");
  console.log(`BEHAVIORAL TESTS SUMMARY: ${passedCount}/${results.length} PASSED\n`);
  for (const r of results) {
    console.log(`[${r.id}] ${r.category} -> ${r.passed ? "PASS" : "FAIL"}`);
    console.log(`   ${r.details}\n`);
  }
  console.log("=================================================================");

  fs.mkdirSync(path.dirname(OUT_PATH), { recursive: true });
  fs.writeFileSync(
    OUT_PATH,
    JSON.stringify({ model: MODEL, passed: passedCount, total: results.length, results }, null, 2),
    "utf-8"
  );
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
