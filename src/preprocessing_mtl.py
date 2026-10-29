import json
import re
from typing import Optional

import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer

from ontology import ENTITY_TYPES
from preprocessing import preprocess_message
from relation_model import ENTITY_TYPE2ID


# ---------------------------------------------------------------------------
# BIO label vocabulary
# ---------------------------------------------------------------------------

def build_bio_label_map() -> tuple[dict[str, int], dict[int, str]]:
    entity_types = [t.split(":")[0].strip() for t in ENTITY_TYPES]
    labels = ["O"]
    for et in entity_types:
        labels.append(f"B-{et}")
        labels.append(f"I-{et}")
    label2id = {l: i for i, l in enumerate(labels)}
    id2label = {i: l for l, i in label2id.items()}
    return label2id, id2label


LABEL2ID, ID2LABEL = build_bio_label_map()
NUM_NER_LABELS = len(LABEL2ID)


# ---------------------------------------------------------------------------
# span finding
# ---------------------------------------------------------------------------

def find_char_spans(text: str, entity_label: str) -> list[tuple[int, int]]:
    spans = []
    pattern = re.escape(entity_label)
    for m in re.finditer(pattern, text, flags=re.IGNORECASE):
        spans.append((m.start(), m.end()))
    return spans


# ---------------------------------------------------------------------------
# sliding-window tokenization helpers
# ---------------------------------------------------------------------------

def tokenize_content(text: str, tokenizer):
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True, truncation=False)
    return enc["input_ids"], enc["offset_mapping"], enc.word_ids()


def window_ranges(n_content: int, window: int, overlap: int):
    content_window = window - 2  # reserve room for CLS/SEP
    if n_content <= content_window:
        yield (0, n_content)
        return
    stride = max(1, content_window - overlap)  # parts of windows overlap by this many tokens
    start = 0
    while True:
        end = min(start + content_window, n_content)
        yield (start, end)
        if end == n_content:
            return
        start += stride


# CLS + this window's slice of the whole-message tokenization + SEP (unpadded, no tensors)
def build_window_tokens(content_ids, content_offsets, content_word_ids,
                          chunk_start, chunk_end, tokenizer):
    ids      = [tokenizer.cls_token_id] + content_ids[chunk_start:chunk_end] + [tokenizer.sep_token_id]
    offsets  = [(0, 0)] + content_offsets[chunk_start:chunk_end] + [(0, 0)]
    word_ids = [None]   + content_word_ids[chunk_start:chunk_end] + [None]
    return ids, offsets, word_ids


# ---------------------------------------------------------------------------
# char-level gold labels for one message
# ---------------------------------------------------------------------------

def build_char_labels(text: str, nodes: list[dict]) -> list[str]:
    char_labels = ["O"] * len(text)
    for node in nodes:
        node_type = node["node_type"]
        b_label, i_label = f"B-{node_type}", f"I-{node_type}"
        for span_start, span_end in find_char_spans(text, node["label"]):
            for ci in range(span_start, span_end):
                if ci < len(char_labels):
                    char_labels[ci] = b_label if ci == span_start else i_label
    return char_labels


def build_node_char_spans(text: str, nodes: list[dict]) -> dict[str, list[tuple[int, int, str]]]:
    out = {}
    for node in nodes:
        node_type = node["node_type"]
        if ENTITY_TYPE2ID.get(node_type) is None:
            continue
        char_spans = find_char_spans(text, node["label"])
        if not char_spans:
            continue
        out[node["node_id"]] = [(char_start, char_end, node_type) for char_start, char_end in char_spans]
    return out


def create_windowed_sample(
    char_labels: list[str],
    content_ids, content_offsets, content_word_ids,
    chunk_start: int, chunk_end: int, tokenizer, max_length: int,
) -> dict:
    # build the windowed tokenization, attention mask, and BIO labels
    ids, offsets, word_ids = build_window_tokens(
        content_ids, content_offsets, content_word_ids, chunk_start, chunk_end, tokenizer
    )
    real_len = len(ids)
    pad = max_length - real_len
    attention_mask = [1] * real_len + [0] * pad
    ids      = ids      + [tokenizer.pad_token_id] * pad
    offsets  = offsets  + [(0, 0)] * pad
    word_ids = word_ids + [None] * pad

    ner_labels = []
    for char_start, char_end in offsets:
        if char_start == 0 and char_end == 0:
            ner_labels.append(-100)
        else:
            label = char_labels[char_start] if char_start < len(char_labels) else "O"
            ner_labels.append(LABEL2ID.get(label, 0))
    final_labels = [lbl if wid is not None else -100 for lbl, wid in zip(ner_labels, word_ids)]

    return {
        "input_ids":      torch.tensor(ids, dtype=torch.long),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
        "ner_labels":     torch.tensor(final_labels, dtype=torch.long),
        "chunk_start":    chunk_start,
        "chunk_end":      chunk_end,
    }


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class MTLDataset(Dataset):

    def __init__(
        self,
        data_path: str,
        tokenizer_name: str,
        max_length: int = 256,
        window_overlap: int = 128,
        limit: Optional[int] = None,
    ):
        self.tokenizer  = AutoTokenizer.from_pretrained(tokenizer_name)
        self.max_length = max_length

        with open(data_path, encoding="utf-8") as f:
            raw = json.load(f)

        items = raw.get("labeled_data", [])
        if limit is not None:
            items = items[:limit]

        self._items: list[dict] = []
        for item in items:
            is_relevant = item.get("relevance_state", {}).get("is_relevant", True)
            text  = preprocess_message(item["message"])
            state = item.get("state", {})
            nodes = state.get("nodes", [])
            edges = state.get("edges", [])

            node_id_to_char = build_node_char_spans(text, nodes)
            gold_relations = {
                (e["source"], e["target"]): e["predicate"]
                for e in edges
                if e.get("source") in node_id_to_char and e.get("target") in node_id_to_char
            }
            content_ids, content_offsets, content_word_ids = tokenize_content(text, self.tokenizer)
            char_labels = build_char_labels(text, nodes)

            windows = [
                create_windowed_sample(
                    char_labels, content_ids, content_offsets, content_word_ids,
                    chunk_start, chunk_end, self.tokenizer, self.max_length,
                )
                for chunk_start, chunk_end in window_ranges(len(content_ids), max_length, window_overlap)
            ]

            self._items.append({
                "message_id":        item.get("message_id"),
                "windows":           windows,
                "cls_label":         torch.tensor(1 if is_relevant else 0, dtype=torch.long),
                "node_id_to_char":   node_id_to_char,
                "gold_relations":    gold_relations,
                "content_offsets":   content_offsets,
                "content_word_ids":  content_word_ids,
                "text":              text,
            })

    def __len__(self):
        return len(self._items)

    def __getitem__(self, idx):
        return self._items[idx]


def collate_messages(batch: list[dict]) -> list[dict]:
    return batch


# ---------------------------------------------------------------------------
# data loader
# ---------------------------------------------------------------------------

def make_dataloader(
    data_path: str,
    tokenizer_name: str,
    batch_size: int = 8,
    max_length: int = 256,
    limit: Optional[int] = None,
):
    dataset = MTLDataset(data_path, tokenizer_name, max_length, limit=limit)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_messages)
