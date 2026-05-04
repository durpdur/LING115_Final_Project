from datasets import load_dataset
import pandas as pd
import re

# --- Cleaning function ---
def clean_scientific_text(text):
    if not isinstance(text, str):
        return ""

    text = re.sub(r"@xmath\d*", " ", text)
    text = re.sub(r"@xcite", " ", text)
    text = re.sub(r"\* \? \? \?", " ", text)
    text = re.sub(r"\? \? \?", " ", text)
    text = re.sub(r"\b[clrx]{3,}\b", " ", text)

    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"\s+([.,;:!?])", r"\1", text)

    return text.strip()


# --- Your original pipeline ---
dataset = load_dataset("ccdv/arxiv-summarization", split="test")
data = dataset.shuffle(seed=42).select(range(250))

df = pd.DataFrame(data)  # abstract, article, section_names

# --- Apply cleaning without changing structure ---
df["article"] = df["article"].apply(clean_scientific_text)
df["abstract"] = df["abstract"].apply(clean_scientific_text)

df.to_csv("scientific_paper.csv", index=True)
print("HuggingFace converted to CSV")