# Prompts

This folder contains the prompts used to create the training set. A teacher LLM (gemma-4 31B via Ollama; temperature 0.2, top_p 0.7, top_k 30) labelled each Telegram message in three calls:

| File | Step | Output |
|---|---|---|
| `relevance.py` | Is the message relevant for cybersecurity analysis? | JSON object: `RELEVANT` or `NOT_RELEVANT`, with a short reason |
| `entity_v1.py` | Entity extraction, only for relevant messages | Markdown table: `text`, `type` |
| `relation.py` | Relation extraction from the message and its entity table | Markdown table: `subject`, `predicate`, `object` |

Each file defines `PROMPT_TEMPLATE`: the instructions, a worked example (not in `relevance.py`), and an input block. Fill its placeholders per message:

- `{MESSAGE_ID}` and `{MESSAGE_TEXT}` in all three prompts
- `{ENTITY_TABLE}` in `relation.py`: the table the entity prompt returned

The labelled messages were then converted to the `labeled_data` JSON format described in the main README: relevance in `relevance_state`, entities as `nodes`, relations as `edges`.
