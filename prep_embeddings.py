import pandas as pd
from sentence_transformers import SentenceTransformer
import numpy as np
import os
import time

# Paths
DATA_DIR = r"c:\Users\LENOVO\OneDrive\Desktop\indiaRuns\[PUB] India_runs_data_and_ai_challenge\India_runs_data_and_ai_challenge"
PARQUET_FILE = os.path.join(DATA_DIR, "candidates_clean.parquet")
EMBEDDINGS_FILE = os.path.join(DATA_DIR, "candidate_embeddings.npy")

def generate_embeddings():
    print(f"Loading {PARQUET_FILE}...")
    df = pd.read_parquet(PARQUET_FILE)
    
    print("Combining text for embedding...")
    # Creating a rich text representation of the candidate
    # Optimization: We put the most important signals (Title, Skills) at the beginning of the string.
    df['profile_text'] = (
        "Title: " + df['current_title'] + ". " +
        "Skills: " + df['skills'] + ". " +
        "Experience: " + df['experience_years'].astype(str) + " years. " +
        "Bio: " + df['bio']
    )
    
    print("Loading sentence-transformer model (all-MiniLM-L6-v2)...")
    # This downloads the ~90MB model on the first run
    model = SentenceTransformer('all-MiniLM-L6-v2')
    
    print("Encoding 100,000 profiles (This might take 5-15 minutes on CPU)...")
    start_time = time.time()
    # Batch size 256 for optimal CPU throughput
    embeddings = model.encode(df['profile_text'].tolist(), show_progress_bar=True, batch_size=256)
    
    print(f"Encoding finished in {time.time() - start_time:.2f} seconds.")
    
    print(f"Saving embeddings to {EMBEDDINGS_FILE}...")
    np.save(EMBEDDINGS_FILE, embeddings)
    print("Done! The embeddings are now pre-cached and ready for Streamlit.")

if __name__ == "__main__":
    generate_embeddings()
