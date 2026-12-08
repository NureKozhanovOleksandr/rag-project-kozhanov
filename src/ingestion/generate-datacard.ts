import fs from "node:fs";
import path from "node:path";
import readline from "node:readline";

interface Config {
  dataset: {
    source: string;
    config: string;
    license: string;
  };
  chunking: {
    chunkSizeTokens: number;
    overlapRatio: number;
  };
  ingestion: {
    rawOutputPath: string;
    cleanedOutputPath?: string;
    chunksOutputPath?: string;
  };
}

interface CleanedDocument {
  doc_id: string;
  title: string;
  text: string;
  char_count: number;
}

interface ChunkRecord {
  chunk_id: string;
  token_count: number;
}

const STOP_WORDS = new Set([
  "the", "and", "of", "to", "in", "a", "is", "was", "for", "on", "with", "as",
  "by", "that", "from", "at", "it", "are", "be", "this", "or", "an", "were",
  "which", "have", "has", "had", "not", "but", "they", "their", "its", "also",
  "into", "can", "more", "other", "than", "when", "who", "all", "about", "first",
  "one", "two", "there", "some", "such", "most", "used", "been", "after", "only",
  "between", "many", "these", "made", "called", "over", "new", "through", "up",
  "out", "so", "if", "no", "very", "her", "his", "he", "she", "we", "you", "them",
  "will", "would", "could", "should", "may", "might", "each", "both", "during"
]);

function countLines(filePath: string): number {
  if (!fs.existsSync(filePath)) return 0;
  const content = fs.readFileSync(filePath, "utf-8");
  return content.split("\n").filter((line) => line.trim().length > 0).length;
}

export async function main(): Promise<void> {
  const configPath = path.resolve("config/default.json");
  const cfg = JSON.parse(fs.readFileSync(configPath, "utf-8")) as Config;

  const rawPath = path.resolve(cfg.ingestion.rawOutputPath);
  const cleanedPath = path.resolve(
    cfg.ingestion.cleanedOutputPath ?? "data/processed/spaceflight_cleaned.jsonl"
  );
  const chunksPath = path.resolve(
    cfg.ingestion.chunksOutputPath ?? "data/processed/spaceflight_chunks.jsonl"
  );

  const rawCount = countLines(rawPath);
  const wordFreq = new Map<string, number>();

  let cleanedCount = 0;
  let totalCleanedChars = 0;

  const cleanedRl = readline.createInterface({
    input: fs.createReadStream(cleanedPath, { encoding: "utf-8" }),
    crlfDelay: Infinity
  });

  for await (const line of cleanedRl) {
    const trimmed = line.trim();
    if (!trimmed) continue;

    cleanedCount += 1;
    const doc = JSON.parse(trimmed) as CleanedDocument;
    totalCleanedChars += doc.char_count;

    const words = doc.text.toLowerCase().match(/[a-z]{3,}/g) ?? [];
    for (const w of words) {
      if (STOP_WORDS.has(w)) continue;
      wordFreq.set(w, (wordFreq.get(w) ?? 0) + 1);
    }
  }

  let totalChunks = 0;
  let totalChunkTokens = 0;

  const chunksRl = readline.createInterface({
    input: fs.createReadStream(chunksPath, { encoding: "utf-8" }),
    crlfDelay: Infinity
  });

  for await (const line of chunksRl) {
    const trimmed = line.trim();
    if (!trimmed) continue;

    totalChunks += 1;
    const chunk = JSON.parse(trimmed) as ChunkRecord;
    totalChunkTokens += chunk.token_count;
  }

  const top20 = [...wordFreq.entries()]
    .sort((a, b) => b[1] - a[1])
    .slice(0, 20);

  const avgChunkTokens = totalChunks > 0 ? (totalChunkTokens / totalChunks).toFixed(1) : "0";
  const avgDocChars = cleanedCount > 0 ? Math.round(totalCleanedChars / cleanedCount) : 0;
  const chunksSizeMb = (fs.statSync(chunksPath).size / (1024 * 1024)).toFixed(2);
  const overlapPct = Math.round(cfg.chunking.overlapRatio * 100);

  const top20Rows = top20
    .map(([word, count], idx) => `| ${idx + 1} | \`${word}\` | ${count} |`)
    .join("\n");

  const markdown = `# Data Card — Корпус AstroRAG (Космонавтика та ракетно-космічна техніка)

## 1. Загальні відомості та ліцензія
- **Назва проєкту:** AstroRAG
- **Предметна область:** Космонавтика, орбітальна механіка, космічні апарати та астрофізика
- **Першоджерело даних:** Hugging Face Datasets — \`${cfg.dataset.source}\` (конфігурація \`${cfg.dataset.config}\`, Simple English Wikipedia)
- **Ліцензія:** ${cfg.dataset.license} (Creative Commons Attribution-ShareAlike 3.0 Unported)
- **Мова корпусу:** Англійська (Simple English)

## 2. Статистика корпусу до та після очищення
- **Кількість відібраних сирих документів (до очищення):** ${rawCount}
- **Відфільтровано під час очищення (коротші за 100 символів):** ${rawCount - cleanedCount}
- **Кількість документів після очищення:** ${cleanedCount}
- **Середня довжина очищеного документа:** ${avgDocChars} символів

## 3. Параметри та статистика чанкінгу
- **Метод розбиття:** Фіксоване вікно за словами (токенами) з перекриттям
- **Максимальний розмір чанка:** ${cfg.chunking.chunkSizeTokens} токенів
- **Перекриття (overlap):** ${overlapPct}% (${Math.round(cfg.chunking.chunkSizeTokens * cfg.chunking.overlapRatio)} токенів)
- **Загальна кількість чанков:** ${totalChunks}
- **Середній розмір чанка:** ${avgChunkTokens} токенів
- **Підсумковий файл:** \`data/processed/spaceflight_chunks.jsonl\` (${chunksSizeMb} МБ)

## 4. Топ-20 найчастіших слів (без стоп-слів)

| № | Слово | Частота |
|---:|:---|---:|
${top20Rows}

## 5. Відомі обмеження та особливості корпусу
1. **Спрощена лексика (Simple English):** статті містять базові визначення та оглядові факти, але можуть не охоплювати вузькоспеціалізовані інженерні розрахунки або детальні технічні специфікації ракетоносіїв.
2. **Часова межа зрізу:** дамп \`20231101.simple\` зафіксований станом на листопад 2023 року, тому події, запуски та місії після цієї дати відсутні.
3. **Залишкові службові секції:** під час вибіркової ручної перевірки 10 очищених документів виявлено, що у кінці окремих статей зберігаються заголовки навігаційних блоків (наприклад, \`References\`, \`Related pages\`, \`Other websites\`), які не спотворюють зміст основного тексту, але створюють незначний лексичний шум.
4. **Широта тематичного відбору:** через ключові слова на кшталт \`orbit\` або \`satellite\` до вибірки потрапила частина загальноастрономічних статей (планети, комети, природні супутники), що розширює контекст, але виходить за межі суто інженерної космонавтики.
`;

  const reportOutPath = path.resolve("reports/lab-2/data-card.md");
  fs.mkdirSync(path.dirname(reportOutPath), { recursive: true });
  fs.writeFileSync(reportOutPath, markdown, "utf-8");

  console.log(`Data Card generated at: reports/lab-2/data-card.md`);
  console.log("Top-5 words:", top20.slice(0, 5).map(([w, c]) => `${w} (${c})`).join(", "));
}

main().catch((err) => {
  console.error("Data card generation failed:", err);
  process.exit(1);
});
