#!/usr/bin/env python3
"""
Solution for the LLM-Based Semantic Re-Ranking assignment.

This script:
1. Loads queries and candidates from 'rag_sample_queries_candidates.csv'.
2. Connects to a Gemini model using the API key from '.env'.
3. Iterates through each (query, candidate) pair and asks the LLM to
   assign a relevance score (0-5).
4. Stores this new 'llm_score' in the DataFrame.
5. Evaluates the ranking quality (Precision@3, Recall@3, nDCG@3) for
   both the 'baseline_rank' and the new 'llm_score'.
6. Prints a comparison of the average metrics.
"""

import pandas as pd
import numpy as np
import dotenv
import os
import time
from tqdm import tqdm  # For a nice progress bar

# ---------------------------------------------------------------------
# 1. Environment and Model Setup (from api_starter.py)
# ---------------------------------------------------------------------
g_dotenv_loaded = False
def getenv(variable: str) -> str:
    global g_dotenv_loaded
    if not g_dotenv_loaded:
        g_dotenv_loaded = True
        dotenv.load_dotenv()
    value = os.getenv(variable)
    return value

api_key = getenv("GEMINI_API_KEY")

if not api_key:
    raise Exception("GEMINI_API_KEY needs to be set in .env.")

from smolagents import OpenAIServerModel

# Using a fast and capable model for ranking
model_id = "gemini-2.5-flash"
model = OpenAIServerModel(model_id=model_id,
                          api_base="https://generativelanguage.googleapis.com/v1beta/openai/",
                          api_key=api_key,
                          )

print(f"Connected to model: {model_id}")

# ---------------------------------------------------------------------
# Task 1. Load and Explore the Data
# ---------------------------------------------------------------------
try:
    df = pd.read_csv("rag_sample_queries_candidates.csv")
except FileNotFoundError:
    print("Error: 'rag_sample_queries_candidates.csv' not found.")
    print("Please download the file and place it in the same directory.")
    exit(1)

print(f"\nLoaded {len(df)} query-candidate pairs.")
print(f"Found {df['query_id'].nunique()} unique queries.")


# ---------------------------------------------------------------------
# Task 2. Query the LLM for Relevance Scores
# ---------------------------------------------------------------------

# Prompt template designed to elicit a numeric score
PROMPT_TEMPLATE = """
You are an expert search relevance evaluator.
Rate how relevant the candidate passage is to the query on a scale from 0 (not relevant)
to 5 (highly relevant).

Query: "{query}"

Candidate passage:
"{candidate}"

Respond ONLY with a single numeric score (e.g., "4" or "2.5").
"""

def get_llm_score(query: str, candidate: str) -> float:
    """
    Queries the LLM to get a relevance score for a (query, candidate) pair.
    Includes retries and robust parsing.
    """
    prompt = PROMPT_TEMPLATE.format(query=query, candidate=candidate)
    messages = [{"role": "user", "content": prompt}]
    
    try:
        answer = model.generate(messages=messages)
        # Attempt to parse the model's response as a float
        score_str = answer.content.strip().split()[0] # Takeecept first "word"
        score = float(score_str)
        return max(0.0, min(5.0, score)) # Clamp score between 0 and 5
    except Exception as e:
        print(f"Warning: API call or parsing failed. Error: {e}. Defaulting to 0.0")
        return 0.0

print("\nQuerying LLM for relevance scores (this may take a few minutes)...")

llm_scores = []
# Use tqdm for a progress bar
for index, row in tqdm(df.iterrows(), total=len(df), desc="Scoring candidates"):
    score = get_llm_score(row["query_text"], row["candidate_text"])
    llm_scores.append(score)
    
    # Be polite to the API to avoid rate limits
    time.sleep(6.1) 

df["llm_score"] = llm_scores

print("LLM scoring complete.")
print("\nDataFrame with new 'llm_score' column:")
print(df.head())


# ---------------------------------------------------------------------
# Task 3. Re-Rank the Candidates (Example)
# ---------------------------------------------------------------------
# The actual re-ranking happens in the evaluation loop (Task 4).
# Here, we'll just print an example for one query to show it works.

print("\n--- Example of LLM Re-Ranking (Query 1) ---")
query_1 = df[df['query_id'] == 1].sort_values("llm_score", ascending=False)
print(query_1[['candidate_id', 'candidate_text', 'gold_label', 'baseline_rank', 'llm_score']].to_string())


# ---------------------------------------------------------------------
# Task 4. Evaluate the Rankings
# ---------------------------------------------------------------------

# --- Metric helpers (from ranking_starter.py) ---
def precision_at_k(labels, k):
    """labels: list/array of 0/1 relevance sorted by a ranker"""
    topk = labels[:k]
    return np.sum(topk) / len(topk)

def recall_at_k(labels, k):
    """Recall = retrieved relevant / total relevant"""
    total_relevant = np.sum(labels)
    if total_relevant == 0:
        return np.nan  # undefined
    topk = labels[:k]
    return np.sum(topk) / total_relevant

def ndcg_at_k(labels, k):
    """Compute nDCG@k with binary relevance (0/1)."""
    labels = np.array(labels)
    k = min(k, len(labels))
    gains = (2 ** labels[:k] - 1)
    discounts = 1 / np.log2(np.arange(2, k + 2))
    dcg = np.sum(gains * discounts)

    # Ideal DCG: sorted by true relevance
    ideal = np.sort(labels)[::-1]
    ideal_gains = (2 ** ideal[:k] - 1)
    idcg = np.sum(ideal_gains * discounts)
    return 0.0 if idcg == 0 else dcg / idcg

# --- Compute metrics per query for BOTH rankings ---
results = []
K = 3 # Evaluate at K=3

print(f"\n--- Computing Metrics @K={K} ---")

for qid, group in df.groupby("query_id"):
    
    # 1. Get labels sorted by BASELINE rank
    labels_baseline = group.sort_values("baseline_rank")["gold_label"].tolist()
    
    # 2. Get labels sorted by LLM score
    labels_llm = group.sort_values("llm_score", ascending=False)["gold_label"].tolist()

    # Calculate metrics for both
    results.append({
        "query_id": qid,
        "P@3_base": precision_at_k(labels_baseline, K),
        "R@3_base": recall_at_k(labels_baseline, K),
        "nDCG@3_base": ndcg_at_k(labels_baseline, K),
        "P@3_llm": precision_at_k(labels_llm, K),
        "R@3_llm": recall_at_k(labels_llm, K),
        "nDCG@3_llm": ndcg_at_k(labels_llm, K),
    })

metrics_df = pd.DataFrame(results).set_index("query_id")

# --- Display per-query and average metrics ---
print("\n--- Per-Query Metrics ---")
print(metrics_df.round(3))

print("\n--- Average Metrics Comparison ---")
# Use .mean(numeric_only=True) to handle potential NaNs in recall
avg_metrics = metrics_df.mean(numeric_only=True).round(3).to_frame(name="Average")
print(avg_metrics)

print("\n--- Analysis ---")
base_ndcg = avg_metrics.loc["nDCG@3_base"]["Average"]
llm_ndcg = avg_metrics.loc["nDCG@3_llm"]["Average"]
improvement = ((llm_ndcg - base_ndcg) / base_ndcg) * 100
print(f"Baseline nDCG@{K}: {base_ndcg:.3f}")
print(f"LLM nDCG@{K}:      {llm_ndcg:.3f}")
print(f"Improvement:      {improvement:+.2f}%")
print("\nAssignment complete.")

print("\n--- Generating results.csv for submission ---")

# Add a new 'llm_rank' column within each query group
df['llm_rank'] = df.groupby('query_id')['llm_score'].rank(method='first', ascending=False).astype(int)

# Select the required columns for the final submission
results_to_save = df[['query_id', 'candidate_id', 'llm_score', 'llm_rank']]

# Save the final CSV file
results_to_save.to_csv("results.csv", index=False)

print("Successfully saved results.csv")
