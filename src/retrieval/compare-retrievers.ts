import { createDenseSearcher } from "./dense.js";
import { createBm25Searcher } from "./bm25.js";

const SAMPLE_QUERIES = [
  "Why are comets often described as dirty snowballs?",
  "Which Apollo mission suffered an oxygen tank explosion in April 1970?",
  "First human flight into outer space Vostok 3KA",
  "How does a spacecraft stay in a circular path around a central body?",
];

async function main(): Promise<void> {
  const dense = await createDenseSearcher();
  const bm25 = await createBm25Searcher();

  for (const query of SAMPLE_QUERIES) {
    console.log("=================================================================");
    console.log(`QUERY: "${query}"\n`);

    const denseResults = await dense.search(query, 5);
    console.log("--- DENSE TOP-5 ---");
    for (const r of denseResults) {
      console.log(`#${r.rank} | score: ${r.score} | chunk_id: ${r.chunkId} | title: "${r.title}"`);
    }

    const bm25Results = bm25.search(query, 5);
    console.log("\n--- BM25 TOP-5 ---");
    for (const r of bm25Results) {
      console.log(`#${r.rank} | score: ${r.score} | chunk_id: ${r.chunkId} | title: "${r.title}"`);
    }
    console.log("");
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
