import pandas as pd
import json
import os

# Paths
DATA_DIR = r"c:\Users\LENOVO\OneDrive\Desktop\indiaRuns\[PUB] India_runs_data_and_ai_challenge\India_runs_data_and_ai_challenge"
INPUT_FILE = os.path.join(DATA_DIR, "candidates.jsonl")
OUTPUT_FILE = os.path.join(DATA_DIR, "candidates_clean.parquet")

def flatten_candidate(record):
    """Flattens a single nested JSON candidate record into a flat dictionary."""
    profile = record.get("profile", {})
    signals = record.get("redrob_signals", {})
    
    # Extract skills into a single comma-separated string
    skills_list = record.get("skills", [])
    skills_str = ", ".join([s.get("name", "") for s in skills_list if s.get("name")])
    
    return {
        "candidate_id": record.get("candidate_id"),
        "name": profile.get("anonymized_name", "Unknown"),
        "current_title": profile.get("current_title", "Unknown"),
        "company": profile.get("current_company", "Unknown"),
        "experience_years": profile.get("years_of_experience", 0),
        "bio": profile.get("summary", ""),
        "skills": skills_str,
        "last_active": signals.get("last_active_date", "1970-01-01"),
    }

def process_data():
    print(f"Reading and flattening data from {INPUT_FILE}...")
    
    # Since the file is 487MB, processing line by line is memory efficient
    records = []
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for i, line in enumerate(f):
            if not line.strip(): continue
            record = json.loads(line)
            records.append(flatten_candidate(record))
            if (i + 1) % 10000 == 0:
                print(f"Processed {i + 1} records...")
                
    df = pd.DataFrame(records)
    
    print("Handling missing values and data types...")
    # Fill missing values
    df['experience_years'] = df['experience_years'].fillna(0)
    df['bio'] = df['bio'].fillna('')
    df['skills'] = df['skills'].fillna('')
    
    # Ensure last_active is a datetime type (handle parsing errors gracefully)
    df['last_active'] = pd.to_datetime(df['last_active'], errors='coerce')
    # Default to 2 years ago if missing/invalid
    df['last_active'] = df['last_active'].fillna(pd.Timestamp.now() - pd.DateOffset(years=2))
    
    print(f"Saving cleaned dataset to {OUTPUT_FILE}...")
    # Saving as parquet is vastly faster to load in Streamlit than JSON/CSV
    df.to_parquet(OUTPUT_FILE, index=False)
    print("Data preparation complete! Dataset shape:", df.shape)

if __name__ == "__main__":
    process_data()
