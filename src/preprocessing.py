import html
import json
import re
import unicodedata

from ontology import ENTITY_TYPES, RELATION_TYPES

_TYPE_TO_FULL = {t.split(":")[0].strip(): t for t in ENTITY_TYPES}
_REL_TO_FULL  = {r.split(":")[0].strip(): r for r in RELATION_TYPES}


# ---------------------------------------------------------------------------
# text normalization
# ---------------------------------------------------------------------------

# flag emojis are two Regional Indicator letters; keep them out of the emoji collapse
_REGIONAL_INDICATOR = re.compile(r"[\U0001F1E6-\U0001F1FF]{2}")


def _is_emoji(char: str) -> bool:
    return unicodedata.category(char) == "So"


# replaces runs of the same emoji with one instance
def _collapse_repeated_emojis(text: str) -> str:
    result = []
    i = 0
    while i < len(text):
        if i + 1 < len(text) and _REGIONAL_INDICATOR.match(text[i:i + 2]):
            result.append(text[i:i + 2])
            i += 2
            continue

        ch = text[i]
        if _is_emoji(ch):
            j = i + 1
            while j < len(text) and text[j] == ch:
                j += 1
            result.append(ch)
            i = j
        else:
            result.append(ch)
            i += 1
    return "".join(result)


def preprocess_message(text: str) -> str:
    text = html.unescape(text)
    # stylized letters ("𝐋𝐢𝐧𝐨𝐝𝐞") would otherwise not match the plain-text gold labels
    text = unicodedata.normalize("NFKC", text)
    text = _collapse_repeated_emojis(text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text


# ---------------------------------------------------------------------------
# data loading
# ---------------------------------------------------------------------------

def load_messages(data_path: str, include_irrelevant: bool = False) -> list[dict]:
    with open(data_path, "r", encoding="utf-8") as f:
        data = json.load(f)

    messages = [
        item
        for item in data.get("labeled_data", [])
        if include_irrelevant or item.get("relevance_state", {}).get("is_relevant", True)
    ]

    for item in messages:
        item["message"] = preprocess_message(item["message"])

    return messages

# ---------------------------------------------------------------------------
# GLiNER-RE training data, in the format of the GLiNER training docs
# ---------------------------------------------------------------------------

def build_gliner_train_data(messages: list[dict]) -> list[dict]:
    from gliner.data_processing.tokenizer import WhitespaceTokenSplitter
    splitter = WhitespaceTokenSplitter()
    train_data = []
    for msg in messages:
        text = msg["message"]
        tokens = list(splitter(text))
        if not tokens:
            continue
        tok_starts = [s for _, s, _ in tokens]
        tok_ends   = [e for _, _, e in tokens]

        node_id_to_ner_idx = {}
        ner = []
        for node in msg.get("state", {}).get("nodes", []):
            entity_type = _TYPE_TO_FULL.get(node["node_type"])
            if entity_type is None:
                continue
            label = node["label"]
            search_text = f"@{label}" if label.startswith("author:") else label
            match = re.search(r"(?<!\w)" + re.escape(search_text) + r"(?!\w)", text, re.IGNORECASE)
            if match is None:
                continue
            char_start, char_end = match.start(), match.end()
            tok_idxs = [i for i, (s, e) in enumerate(zip(tok_starts, tok_ends))
                        if s < char_end and e > char_start]
            if not tok_idxs:
                continue
            node_id_to_ner_idx[node["node_id"]] = len(ner)
            ner.append([tok_idxs[0], tok_idxs[-1], entity_type])
        if not ner:
            continue

        relations = []
        for edge in msg.get("state", {}).get("edges", []):
            relation_type = _REL_TO_FULL.get(edge.get("predicate"))
            head_idx = node_id_to_ner_idx.get(edge.get("source"))
            tail_idx = node_id_to_ner_idx.get(edge.get("target"))
            if relation_type is not None and head_idx is not None and tail_idx is not None:
                relations.append([head_idx, tail_idx, relation_type])

        train_data.append({
            "tokenized_text": [t for t, _, _ in tokens],
            "ner":            ner,
            "relations":      relations,
        })
    return train_data
