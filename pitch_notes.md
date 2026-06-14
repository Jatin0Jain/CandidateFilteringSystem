# Intelligent Candidate Discovery AI - Pitch Notes

*Use these notes to build your hackathon pitch. We will update this document as the architecture evolves.*

## 🌟 Strengths & Key "Wow" Factors (What to emphasize to judges)

1. **Pragmatic Architecture Built for Speed**
   - We process 100,000+ candidate profiles in fractions of a second by pre-compiling 500MB of JSONL into highly compressed Parquet format.
   - We use `FAISS` combined with local `sentence-transformers` for instant vector search without network latency.

2. **Recruiter-First UX (Dynamic & Explainable)**
   - **Interactive Sliders:** The recruiter can change the "weights" of Semantic vs Career vs Activity signals, and the UI re-sorts the list instantly.
   - **Organic & Relatable Scoring:** Our activity scores use *Exponential Decay* rather than rigid buckets, and our career scorer dynamically penalizes *overqualification* instead of blindly giving 100 points to Seniors applying for Junior roles.
   - **Explainable AI:** Instead of a black-box "85% match", we use Gemini to generate a 3-sentence recruiter-style narrative explaining *why* they match.
   - **Skill Gap Analysis:** We explicitly visually flag exactly which skills from the Job Description the candidate is missing.

3. **Built-in Safety & Reliability**
   - **Offline "Demo Mode":** Live APIs fail on hackathon Wi-Fi. We built a toggle that entirely disconnects the app and serves pre-cached LLM responses, ensuring our demo is 100% crash-proof.

---

## 🚧 Shortcomings & How We Mitigate Them (If judges ask)

1. **"The Streamlit Freeze"**
   - **The Vulnerability:** Streamlit reruns synchronously on every click. Heavy LLM processing can freeze the UI.
   - **Our Mitigation:** We aggressively use `@st.cache_data` and restrict live LLM narrative generation only to the Top 10 candidates, not the whole dataset.

2. **General-Purpose Embeddings**
   - **The Vulnerability:** The fast local `all-MiniLM-L6-v2` model is generic and might miss niche technical domain overlaps (e.g., "Kubernetes" vs "Docker").
   - **Our Mitigation:** We pair the vector search with a secondary **Hybrid Keyword Search** to ensure exact matches aren't lost in the semantic noise.

3. **LLM Hallucinations**
   - **The Vulnerability:** Generative models like Gemini can sometimes hallucinate skills a candidate doesn't have just to make the narrative sound better.
   - **Our Mitigation:** We enforce a strict system prompt telling Gemini to strictly rely on the parsed JSON and explicitly flag missing skills as "Red Flags".
