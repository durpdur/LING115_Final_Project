import csv
import json
import time
import urllib.request
import urllib.error
from pathlib import Path

INPUT_CSV = Path("input_data/scientific_paper_original_text.csv")
OUTPUT_CSV = Path("output_data/scientific_paper_summaries_thinking.csv")

LLAMA_URL = "http://127.0.0.1:8080/v1/chat/completions"

SYSTEM_PROMPT = """You summarize articles and papers clearly and concisely."""

USER_TEMPLATE = """Write an abstract for the following paper using the below section summmaries in around 7 sentences, MAXIMUM of 21 sentences.

Paper:
{article}
"""

# Smaller chunks reduce RAM/KV-cache pressure.
# Start here. If your Mac still gets hot, lower CHUNK_WORDS to 900 or 1000.
CHUNK_WORDS = 1200
CHUNK_OVERLAP_WORDS = 100

CHUNK_TEMPLATE = """Summarize the following section of a scientific paper in 4-6 sentences.

Focus on:
- the research topic or problem
- methods or data if mentioned
- key findings if mentioned
- limitations or significance if mentioned

Only use information from this section.

Paper section:
{section}
"""


# def call_llama(article: str, max_retries: int = 3) -> str:
#     payload = {
#         "model": "gemma",
#         "messages": [
#             {"role": "system", "content": SYSTEM_PROMPT},
#             {"role": "user", "content": USER_TEMPLATE.format(article=article)},
#         ],
#         "temperature": 0.2,
#         "top_p": 0.9,
#         "max_tokens": 900,
#         "stream": False,
#         "cache_prompt": False,
#     }

#     data = json.dumps(payload).encode("utf-8")

#     for attempt in range(1, max_retries + 1):
#         req = urllib.request.Request(
#             LLAMA_URL,
#             data=data,
#             headers={"Content-Type": "application/json"},
#             method="POST",
#         )

#         try:
#             with urllib.request.urlopen(req, timeout=300) as response:
#                 result = json.loads(response.read().decode("utf-8"))
#                 return clean_summary(result["choices"][0]["message"]["content"])

#         except urllib.error.HTTPError as e:
#             body = e.read().decode("utf-8", errors="replace")
#             print(f"HTTP error on attempt {attempt}: {e.code} {body}")

#         except Exception as e:
#             print(f"Error on attempt {attempt}: {e}")

#         time.sleep(2 * attempt)

#     return "[ERROR: failed to summarize after retries]"


def call_llama_prompt(prompt: str, max_tokens: int, max_retries: int = 3) -> str:
    payload = {
        "model": "gemma",
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": prompt},
        ],
        "temperature": 0.2,
        "top_p": 0.9,
        "max_tokens": max_tokens,
        "stream": False,
        "cache_prompt": False,
    }

    data = json.dumps(payload).encode("utf-8")

    for attempt in range(1, max_retries + 1):
        req = urllib.request.Request(
            LLAMA_URL,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )

        try:
            with urllib.request.urlopen(req, timeout=600) as response:
                result = json.loads(response.read().decode("utf-8"))
                return clean_summary(result["choices"][0]["message"]["content"])

        except urllib.error.HTTPError as e:
            body = e.read().decode("utf-8", errors="replace")
            print(f"HTTP error on attempt {attempt}: {e.code} {body}")

        except Exception as e:
            print(f"Error on attempt {attempt}: {e}")

        time.sleep(2 * attempt)

    return "[ERROR: failed to summarize after retries]"

def already_done_count() -> int:
    if not OUTPUT_CSV.exists():
        return 0

    with OUTPUT_CSV.open("r", encoding="utf-8", newline="") as f:
        return sum(1 for _ in csv.reader(f)) - 1  # subtract header

def clean_summary(text: str) -> str:
    text = text.strip()


    if "</think>" in text:
        after_think = text.split("</think>", 1)[1].strip()

        if after_think:
            return after_think

        # Fallback: remove tags but keep whatever text exists.
        text = (
            text.replace("<think>", "")
            .replace("</think>", "")
            .strip()
        )

    return text

def chunkify(text: str, chunk_words: int, overlap_words: int) -> list[str]:
    words = text.split()

    if len(words) <= chunk_words:
        return [text]

    chunks = []
    start = 0

    while start < len(words):
        end = min(start + chunk_words, len(words))
        chunks.append(" ".join(words[start:end]))

        if end == len(words):
            break

        start = end - overlap_words

    return chunks

def summarize_paper(article: str) -> str:
    chunks = chunkify(
        article,
        chunk_words=CHUNK_WORDS,
        overlap_words=CHUNK_OVERLAP_WORDS,
    )

    chunk_summaries = []
    empty_chunk_summary_count = 0
    for chunk_index, chunk in enumerate(chunks, start=1):
        print(f"    Summarizing chunk {chunk_index}/{len(chunks)}...")

        prompt = CHUNK_TEMPLATE.format(section=chunk)

        # Chunk summaries should be modest.
        chunk_summary = call_llama_prompt(
            prompt=prompt,
            max_tokens=350,
        )
        print(chunk_summary)
        if chunk_summary == '':
            empty_chunk_summary_count += 1
            
        chunk_summaries.append(chunk_summary)
    print(empty_chunk_summary_count)

    combined_summaries = "\n\n".join(
        f"Section {i + 1}: {summary}"
        for i, summary in enumerate(chunk_summaries)
    )

    final_prompt = USER_TEMPLATE.format(article=combined_summaries)

    # Final abstract can be longer, but not huge.
    final_summary = call_llama_prompt(
        prompt=final_prompt,
        max_tokens=900,
    )

    return final_summary

def main():
    start_index = already_done_count()

    with INPUT_CSV.open("r", encoding="utf-8", newline="") as infile:
        rows = list(csv.reader(infile))

    write_header = not OUTPUT_CSV.exists()

    with OUTPUT_CSV.open("a", encoding="utf-8", newline="") as outfile:
        writer = csv.writer(outfile)

        if write_header:
            writer.writerow(["row_index", "article", "summary"])

        for i, row in enumerate(rows):
            if i < start_index:
                continue

            if not row or not row[0].strip():
                continue

            article = row[0].strip()

            print(f"Summarizing row {i + 1}/{len(rows)}...")
            summary = summarize_paper(article)

            writer.writerow([i, article, summary])
            outfile.flush()

    print(f"Done. Wrote summaries to {OUTPUT_CSV}")


if __name__ == "__main__":
    main()