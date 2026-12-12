# College FAQ RAG Chatbot (MITM)

A strictly grounded, production-quality Retrieval-Augmented Generation (RAG) chatbot built for answering student and parent inquiries solely from a curated College FAQ CSV dataset (`data/college_faq.csv`), powered by Sentence Transformers, FAISS, Groq (`openai/gpt-oss-20b` with automatic model fallback), and a custom editorial dark-mode Streamlit interface.

---

## Core Guarantee

- **Zero Hallucinations:** Every answer is synthesized strictly from retrieved FAQ rows.
- **Hard Similarity Gate:** Queries whose top cosine similarity falls below `SIMILARITY_THRESHOLD` (`0.45`) never invoke the LLM and return the exact fallback response:
  > `I could not find this information in the provided dataset.`
- **Near-Miss Protection:** Queries that match a topic lexically but differ on an entity or condition (for example, *international hostel fee* vs. *domestic hostel fee*) are explicitly rejected by the grounding prompt and post-checked to hide sources and mark as `Not in dataset`.

---

## Features

- **Automated Data Cleaning (`src/data_loader.py`):** Loads CSV or JSON datasets, trims extraneous whitespace, drops blank/missing Q&A rows, deduplicates records, and logs exact cleaning statistics to the sidebar.
- **Persistent Vector Search (`src/vector_store.py`):** Embeds FAQ documents once using `sentence-transformers/all-MiniLM-L6-v2` (384-dim L2-normalized vectors) and persists a FAISS `IndexFlatIP` index (exact cosine similarity) to `data/`.
- **Threshold Gating & Light Re-ranking (`src/retriever.py`):** Combines semantic retrieval with light token overlap for ordering while enforcing the gate strictly on pure cosine similarity.
- **Hardened Groq Client (`src/llm.py`):** Queries `/openai/v1/models` to verify model availability, defaults to `openai/gpt-oss-20b` at `temperature=0.0` with automatic fallback (`openai/gpt-oss-120b`, `qwen/qwen3.8-27b`), timeouts, exponential backoff retries, and full Groq error-body logging.
- **Editorial Dark-Mode UI (`app.py`):** Custom glassmorphic cards, animated aurora hero header, stage-by-stage thinking indicator, typewriter reveal, `[Source #ID]` citation pills, color-coded similarity bars, 6 suggested topic chips, CSV/JSON upload with auto re-indexing, and Markdown transcript export.
- **Built-In Evaluation Dashboard:** Second tab in `app.py` (and CLI `--evaluate` mode) runs 15 factual, paraphrased, out-of-dataset, and near-miss test cases, plotting cosine scores against the threshold gate and generating `test_report.md`.

---

## Tech Stack

- **Language:** Python 3.10+
- **Data Processing:** Pandas, NumPy
- **Embeddings:** `sentence-transformers` (`sentence-transformers/all-MiniLM-L6-v2`)
- **Vector Store:** `faiss-cpu` (`IndexFlatIP` on L2-normalized vectors)
- **LLM Inference:** Groq SDK (`openai/gpt-oss-20b` with automatic model fallback, `temperature=0.0`)
- **Frontend & Charts:** Streamlit (heavy custom CSS), Plotly
- **Configuration:** `python-dotenv`

---

## Architecture

```mermaid
flowchart LR
    Q[User Question] --> G{Greeting / Small Talk?}
    G -- Yes --> GR[Friendly Redirect to FAQ Topics]
    G -- No --> E[MiniLM-L6-v2 Query Embedding]
    E --> F[FAISS IndexFlatIP Top-K Search]
    F --> R[Light Keyword Re-rank]
    R --> T{Best Cosine >= 0.45?}
    T -- No --> FB[Exact Fallback Response]
    T -- Yes --> L[Groq LLM Strict Context Prompt]
    L --> P{Post-Check: Contains Fallback?}
    P -- Yes --> FB
    P -- No --> A[Grounded Answer + Citations + Sources]
```

---

## Installation & Setup

### 1. Clone and create a virtual environment

```bash
git clone <your-repo-url>
cd rag-dataset-chatbot
python -m venv venv
```

Activate the virtual environment:

- **Windows (PowerShell):**
  ```powershell
  .\venv\Scripts\Activate.ps1
  ```
- **macOS / Linux:**
  ```bash
  source venv/bin/activate
  ```

### 2. Install pinned dependencies

```bash
pip install -r requirements.txt
```

### 3. Configure `GROQ_API_KEY`

Copy `.env.example` to `.env` and add your Groq API key:

```bash
cp .env.example .env
```

Edit `.env`:

```env
GROQ_API_KEY=gsk_your_actual_groq_api_key_here
```

---

## Running the Application

### Launch the Streamlit UI

```bash
streamlit run app.py
```

### Run the CLI Evaluation Suite (generates `test_report.md`)

```bash
python -m src.chatbot --evaluate
```

### Run Individual Module Checks

```bash
python -m src.data_loader
python -m src.preprocessing
python -m src.embeddings
python -m src.vector_store
python -m src.retriever
python -m src.chatbot --retrieval-check
python -m src.chatbot --ask "What is the NAAC accreditation grade of MITM?"
```

---

## Threshold Tuning Notes

Using the 15-case evaluation suite (`python -m src.chatbot --retrieval-check`) with `sentence-transformers/all-MiniLM-L6-v2` and `TOP_K = 4`, cosine similarity scores clustered cleanly into four bands:

| Query Category | Observed Top Cosine Score | Gate Decision (`0.45`) |
| --- | --- | --- |
| Direct Factual (in-dataset) | `0.6447` – `0.8569` | Pass → LLM |
| Paraphrased (in-dataset) | `0.5220` – `0.7136` | Pass → LLM |
| Pure Out-of-Dataset (weather, student visa) | `0.1070` – `0.4397` | Blocked (`Fallback`) |
| Near-Miss (international hostel/scholarships) | `0.6163` – `0.6555` | Pass → Refused by LLM Prompt |

**Chosen Values:** `TOP_K = 4`, `SIMILARITY_THRESHOLD = 0.45`.
- A threshold of `0.40` allowed the out-of-dataset *"How do I apply for an Indian student visa?"* query (`0.4397`) to reach the LLM unnecessarily.
- Raising the gate to `0.45` blocks 100% of pure out-of-dataset queries prior to LLM invocation while retaining a `+0.072` safety margin below the lowest paraphrased in-dataset query (`0.5220`).
- Near-miss queries that share strong surface terms with domestic entries (`0.6163`–`0.6555`) are intentionally handled by the strict entity-condition grounding rule in `src/llm.py`.

---

## Sample Questions & Expected Behavior

| Question | Type | Expected Behavior |
| --- | --- | --- |
| *"What is the annual tuition fee for B.Tech in CSE?"* | Factual | Grounded answer (`INR 1,65,000/yr`) with `[Source #17]` |
| *"Does the institution help students find jobs?"* | Paraphrased | Grounded answer (`T&P Cell`, `89%` placement rate) with `[Source #31]` |
| *"What is the weather today?"* | Out-of-dataset | Blocked at gate (`0.1070 < 0.45`) → exact fallback, sources hidden |
| *"What is the hostel fee for international students?"* | Near-miss | Rejected by LLM prompt (domestic != international) → exact fallback, sources hidden |

---

## Project Structure

```text
rag-dataset-chatbot/
├── data/
│   └── college_faq.csv
├── screenshots/
│   └── README.md
├── src/
│   ├── __init__.py
│   ├── data_loader.py
│   ├── preprocessing.py
│   ├── embeddings.py
│   ├── vector_store.py
│   ├── retriever.py
│   ├── llm.py
│   └── chatbot.py
├── app.py
├── requirements.txt
├── README.md
├── test_report.md
├── .env.example
└── .gitignore
```

---

## Screenshots

Save captured screenshots in `screenshots/` (see `screenshots/README.md`):

- `screenshots/01_home_page.png` — Editorial dark welcome screen & 6 topic chips
- `screenshots/02_answered_question.png` — Direct factual answer with `[Source #ID]` badge
- `screenshots/03_paraphrased_question.png` — Paraphrased semantic query response
- `screenshots/04_fallback_response.png` — Exact fallback refusal with `Not in dataset` badge
- `screenshots/05_sources_panel.png` — Expanded retrieved source cards with score bars
- `screenshots/06_evaluation_dashboard.png` — Evaluation Dashboard metrics & Plotly chart
