import os
import pandas as pd
from rouge_score import rouge_scorer
from bert_score import BERTScorer

INPUT_CSV = "input_data/scientific_paper_summary_pairs.csv"
OUTPUT_CSV = "output_data/scientific_paper_comparison_scores.csv"

df = pd.read_csv(INPUT_CSV)

# Create ROUGE-L scorer
rouge_scorer_obj = rouge_scorer.RougeScorer(
    ["rougeL"],
    use_stemmer=True
)
bert_scorer = BERTScorer(
    lang="en",
    rescale_with_baseline=True
)

def is_empty(value):
    """
    Checks for NaN, None, or empty/whitespace-only strings.
    """
    if pd.isna(value):
        return True

    value = str(value).strip()
    return value == ""

def rouge_l_score(reference, candidate):
    """
    Returns ROUGE-L(Rouge Longest) F1 score between reference and candidate.
    """
    if is_empty(reference) or is_empty(candidate):
        return None

    reference = str(reference).strip()
    candidate = str(candidate).strip()

    scores = rouge_scorer_obj.score(reference, candidate)
    return scores["rougeL"].fmeasure

def bert_score_f1(reference, candidate):
    """
    Returns BERTScore F1 between reference and candidate.
    """
    if is_empty(reference) or is_empty(candidate):
        return None

    reference = str(reference).strip()
    candidate = str(candidate).strip()

    # BERTScorer expects lists of candidates and references
    precision, recall, f1 = bert_scorer.score(
        [candidate],
        [reference]
    )

    return f1.item()

# ROUGE-L: generated_summary - manual_summary
df["rouge_normal"] = df.apply(
    lambda row: rouge_l_score(row["manual_summary"], row["generated_summary"]),
    axis=1
)

# ROUGE-L: generated_summary_thinking - manual_summary
df["rouge_thinking"] = df.apply(
    lambda row: rouge_l_score(row["manual_summary"], row["generated_summary_thinking"]),
    axis=1
)

# BERTScore: generated_summary - manual_summary
df["bert_normal"] = df.apply(
    lambda row: bert_score_f1(row["manual_summary"], row["generated_summary"]),
    axis=1
)

# BERTScore: generated_summary_thinking - manual_summary
df["bert_thinking"] = df.apply(
    lambda row: bert_score_f1(row["manual_summary"], row["generated_summary_thinking"]),
    axis=1
)

# Save result
df.to_csv(OUTPUT_CSV, index=False)

print(f"Saved results to {OUTPUT_CSV}")
print(df[["rouge_normal", "rouge_thinking", "bert_normal", "bert_thinking"]].head())