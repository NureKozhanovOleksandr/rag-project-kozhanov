# AstroRAG — система генерації, доповненої пошуком (RAG)

Консольний інтелектуальний довідковий асистент у предметній області аерокосмічної інженерії, ракетобудування та історії космонавтики на базі підмножини енциклопедичних статей Simple English Wikipedia.

## Сценарій використання

**Цільовий користувач:** студент технічної спеціальності, аспірант або інженер-ентузіаст космічної галузі, якому потрібна швидка перевірена довідка щодо конструкції ракет-носіїв, параметрів орбіт, космічних апаратів та історичних місій із прямими посиланнями на першоджерела.

**Приклади типових запитів:**
- *What is the difference between Low Earth Orbit (LEO) and Geostationary Orbit (GEO)?*
- *Why do orbital launch vehicles use multi-stage designs?*
- *What were the main objectives and milestones of the Apollo 11 mission?*

**Критерії якості відповіді:** система формує технічно точну відповідь виключно на основі знайдених фрагментів корпусу з обов'язковим зазначенням ідентифікаторів джерел (`[chunk_id]`) або коректно відмовляється від відповіді за відсутності релевантної інформації у базі знань.

## Технологічний стек

- **Мова програмування та рантайм:** TypeScript 5.x, Node.js (v20+)
- **Векторне сховище:** Vectra (локальний файловий векторний індекс)
- **Модель ембедингів:** `Xenova/all-MiniLM-L6-v2` (`@huggingface/transformers`)
- **Модель генерації:** Qwen 2.5 7B (`qwen2.5:7b` через Ollama)

## Структура проєкту

- `src/ingestion/` — завантаження, очищення та чанкінг корпусу даних
- `src/embeddings/` — генерація векторних представлень та побудова індексу
- `src/retrieval/` — щільний, розріджений (BM25) та гібридний (RRF) пошук
- `src/generation/` — формування промптів, виклик локальної LLM та валідація цитат
- `src/evaluation/` — метрики якості (`Recall@k`) та тестування системи
- `config/` — конфігураційні файли проєкту
- `reports/` — звітна документація за лабораторними роботами

## Встановлення та запуск

1. **Встановіть Node.js (версії 20 або вище)** та перевірте інсталяцію:
   ```bash
   node -v
   npm install
   
2. **Встановіть Ollama** з офіційного сайту https://ollama.com/ та завантажте локальну модель генерації:
   ```bash
   ollama pull qwen2.5:7b

## Використання
1. Підготовка корпусу та побудова векторного індексу
   ```bash
   npm run ingest:local
   npm run ingest:clean
   npm run ingest:chunk
   npm run index:build
2. Семантичний пошук (без генерації LLM)
   ```bash
   npm run search -- "how does a comet orbit the sun"
   npm run search:compare
3. Повноцінний RAG-запит із цитуванням джерел
   Запит із виведенням у консоль:
   ```bash
   npm run ask -- "Which Apollo mission suffered an oxygen tank explosion in April 1970?"
   
Налаштування кількості фрагментів контексту (--k), моделі (--model) та збереження результату у JSON-файл (--out):
   ```bash
   npm run ask -- "When did NASA's New Horizons probe arrive at the Pluto-Charon system?" --k 4 --model qwen2.5:7b --out reports/lab-4/sample-output.json
   ```

4. Оцінювання якості та тестування системи
   ```bash
   npm run eval:recall       # Вимірювання Recall@5 та Recall@10 (20 запитів)
   npm run eval:gold         # Наскрізне оцінювання на золотому наборі (32 запити)
   npm run eval:behavioral   # Поведінкові тести (CheckList)
   npm run eval:metamorphic  # Метаморфні тести на перефразування
   npm run eval:injection    # Тести стійкості до прямої ін'єкції промпту
   npm run eval:all          # Запуск повного набору тестів
