# Normal Instance Spawn

DYLD_LIBRARY_PATH="$PWD/resources/bin" \
./resources/bin/llama-server \
  --log-disable \
  -m "$PWD/resources/models/gemma-4-E2B-it-Q4_K_M.gguf" \
 --host 127.0.0.1 \
 --port 8080 \
 --ctx-size 4096 \
 --parallel 1 \
 --slot-prompt-similarity 0 \
 --jinja \
 --reasoning-budget 0 \
 --chat-template-kwargs '{"enable_thinking":false}'

# Thinking Instance Spawn

DYLD_LIBRARY_PATH="$PWD/resources/bin" \
./resources/bin/llama-server \
  --log-disable \
  -m "$PWD/resources/models/gemma-4-E2B-it-Q4_K_M.gguf" \
 --host 127.0.0.1 \
 --port 8080 \
 --ctx-size 4096 \
 --parallel 1 \
 --slot-prompt-similarity 0 \
 --jinja \
 --chat-template-kwargs '{"enable_thinking":true}'

# Article Prompt

SYSTEM_PROMPT = """You summarize articles and papers clearly and concisely."""

USER_TEMPLATE = """Summarize the following article in around 4 sentences, MAXIMUM of 10 sentences.

Article:
{article}
"""

# Scientific Paper Prompt

SYSTEM_PROMPT = """You summarize articles and papers clearly and concisely."""

USER_TEMPLATE = """Write an abstract for the following paper in around 7 sentences, MAXIMUM of 21 sentences.

Paper:
{article}
"""
