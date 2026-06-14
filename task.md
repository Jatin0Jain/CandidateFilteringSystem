# Intelligent Candidate Discovery AI Agent - Task Tracker

- `[x]` **Phase 0: Setup & dataset prep**
  - `[x]` Install required tools and libraries (`streamlit`, `pandas`, `sentence-transformers`, `faiss-cpu`, `google-generativeai`, `plotly`, `pyarrow`)
  - `[x]` Understand the dataset (Review raw JSON/JSONL, identify key signal columns)
  - `[x]` Create a standard schema (Load JSON, flatten to DataFrame, extract key columns, save as Parquet for speed)
  - `[x]` Create `requirements.txt` (Save dependencies for running on different machines/judging)

- `[x]` **Phase 1: Semantic search core**
  - `[x]` Build the JD parser (Use free Gemini API to extract `required_skills`, `nice_to_have_skills`, `seniority_level`, `culture_signals`, `deal_breakers` into JSON)
  - `[x]` Embed everything (Load `all-MiniLM-L6-v2`, create combined profile text, generate and cache embeddings)
  - `[x]` Build the vector search (Implement FAISS index, create search function to return top 50 matches via cosine similarity)
  - `[x]` **Improvement:** Implement Hybrid Search (Combine FAISS semantic search with keyword matching for high precision)

- `[x]` **Phase 2: Multi-signal scoring**
  - `[x]` Career trajectory score (Implement logic for upward growth and tenure)
  - `[x]` Activity & recency score (Implement scoring based on `last_active` date)
  - `[x]` Weighted composite scorer (Combine semantic, career, and activity scores; prepare for UI sliders)
  - `[x]` **Improvement:** Dynamic Seniority Alignment (Penalize overqualification instead of always preferring "senior")
  - `[x]` **Improvement:** Exponential Decay Activity Scoring (Smooth organic score drop instead of rigid buckets)

- `[x]` **Phase 3: LLM re-ranking & explanations**
  - `[x]` LLM re-ranker (Prompt Gemini to evaluate top 25 candidates against the JD holistically and return a top 10 ranking to save tokens)
  - `[x]` AI match narrative (Generate 2-3 sentence recruiter-quality explanations for the top candidates)
  - `[x]` Candidate comparison mode (Implement function to ask Gemini to compare two specific candidates side-by-side)
  - `[x]` **Improvement:** AI 'Red/Green Flag' Detection (Prompt Gemini to extract 1 standout positive and 1 cautionary signal per candidate)
  - `[x]` **Improvement:** Interview Prep Generator (Button to generate 3 targeted technical questions based on candidate weak spots)

- `[x]` **Phase 4: Streamlit dashboard**
  - `[x]` Create Streamlit frontend with Job Description input.
  - `[x]` Wire up offline Demo Mode for instant hackathon testing.
  - `[x]` Add real-time sliders for signal weight tuning.
  - `[x]` Render results with premium candidate cards.
  - `[x]` Connect to the Live Pipeline (JD Parsing -> FAISS -> Scoring -> Gemini Re-ranking).
  - `[x]` **Improvement:** Skill Gap Analysis UI (Visually list missing vs matching skills inside the candidate card)

- `[x]` **Phase 5: V2 Enterprise Redesign (Bloomberg Terminal Aesthetic)**
  - `[x]` Global Navigation & Dense Layout CSS (Move sidebar to top)
  - `[x]` Top KPI Dashboard (Talent Pool Health)
  - `[x]` Interactive Scatter Plot (Plotly integration)
  - `[x]` Data Table & Persistent Profile Panel (Split screen)

- `[ ]` **Phase 6: Production Architecture Upgrade**
  - `[ ]` **Frontend Migration:** Completely remove Streamlit to eliminate UI lag. Build a blazing-fast React/Vite Single Page Application.
  - `[ ]` **Backend Migration:** Convert Python core logic into a high-performance asynchronous FastAPI backend.
  - `[ ]` **Dynamic Ingestion Prep:** Abstract FAISS into a module ready to be swapped for a live Vector DB (e.g., Pinecone/pgvector) so new candidates can be dynamically added in real-time.
