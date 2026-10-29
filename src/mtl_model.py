import os
import bisect
import re
import threading
import warnings

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from transformers import get_linear_schedule_with_warmup

from transformer_model import Transformer_Model
from preprocessing import preprocess_message
from ner_bilstm_crf import NER_BiLSTM_CRF
from relation_model import (
    ENTITY_TYPE2ID, REL2ID, ID2REL,
    CONTACT_RELATIONS, ATTRIBUTE_RELATIONS, _nfl_rce_loss,
    MAX_PAIRS_PER_MESSAGE, NEG_PER_POS_RATIO,
    all_valid_pairs, drop_never_observed_type_pairs, effective_positions, cap_pairs_for_memory,
    TwoHeadPrototypeRelationClassifier,
)
from preprocessing_mtl import (
    collate_messages, tokenize_content, window_ranges, build_window_tokens,
)

# let cuDNN pick the fastest kernels for the padded input shapes
torch.backends.cudnn.benchmark = True


# ---------------------------------------------------------------------------
# token labels to entity spans
# ---------------------------------------------------------------------------

# converts token-level BIO label ids to entity span dicts using char offsets
def _bio_to_spans(
    pred_ids: list[int],
    word_ids: list,
    offsets:  list[tuple[int, int]],
    text:     str,
    id2label: dict[int, str],
) -> list[dict]:
    entities     = []
    span_start   = None
    span_end     = None
    span_type    = None
    prev_word_id = None

    for pred_id, wid, (char_s, char_e) in zip(pred_ids, word_ids, offsets):
        if wid is None or wid == prev_word_id:
            # Extend active span to cover continuation subwords of the same word
            if wid is not None and wid == prev_word_id and span_start is not None:
                span_end = char_e
            prev_word_id = wid
            continue

        label = id2label.get(pred_id, "O")

        if label.startswith("B-"):
            if span_start is not None:
                entities.append({"text": text[span_start:span_end].strip(),
                                  "type": span_type, "start": span_start, "end": span_end})
            span_start, span_end, span_type = char_s, char_e, label[2:]

        elif label.startswith("I-"):
            if span_type == label[2:]:
                span_end = char_e
            else:
                # when I- without B- before it, assume the span started with I
                if span_start is not None:
                    entities.append({"text": text[span_start:span_end].strip(),
                                      "type": span_type, "start": span_start, "end": span_end})
                span_start, span_end, span_type = char_s, char_e, label[2:]

        else:
            if span_start is not None:
                entities.append({"text": text[span_start:span_end].strip(),
                                  "type": span_type, "start": span_start, "end": span_end})
            span_start = span_end = span_type = None

        prev_word_id = wid

    if span_start is not None:
        entities.append({"text": text[span_start:span_end].strip(),
                          "type": span_type, "start": span_start, "end": span_end})
    return entities


# ---------------------------------------------------------------------------
# sliding-window inference for messages longer than 512 tokens
# ---------------------------------------------------------------------------

# builds batched input tensors for one window slot across messages
def create_batched_window_tensors(batch_windows, tokenizer, device, max_length):
    built = [
        build_window_tokens(content_ids, content_offsets, content_word_ids, chunk_start, chunk_end, tokenizer)
        for content_ids, content_offsets, content_word_ids, chunk_start, chunk_end in batch_windows
    ]
    # pad to the batch's own length (a multiple of 64 for stable cuDNN kernel shapes)
    batch_max = max(len(ids) for ids, _offsets, _word_ids in built)
    pad_to = min(max_length, ((batch_max + 63) // 64) * 64)

    ids_batch, mask_batch, offsets_batch, word_ids_batch = [], [], [], []
    for ids, offsets, word_ids in built:
        real_len = len(ids)
        pad = pad_to - real_len
        ids_batch.append(ids + [tokenizer.pad_token_id] * pad)
        mask_batch.append([1] * real_len + [0] * pad)
        offsets_batch.append(offsets + [(0, 0)] * pad)
        word_ids_batch.append(word_ids + [None] * pad)

    input_ids      = torch.tensor(ids_batch, device=device)
    attention_mask = torch.tensor(mask_batch, device=device)
    return input_ids, attention_mask, offsets_batch, word_ids_batch

# overlapping windows can predict the same entity twice; keep the longest span per type
def deduplicate_windowed_entities(all_entities: list[list[dict]]) -> list[dict]:
    flat = [e for window_ents in all_entities for e in window_ents]
    flat.sort(key=lambda e: (e["start"], -(e["end"] - e["start"])))
    # kept spans of one type never overlap, so only the last kept one can overlap the next
    last_end: dict[str, int] = {}
    merged: list[dict] = []
    for e in flat:
        if e["start"] < last_end.get(e["type"], -1):
            continue
        merged.append(e)
        last_end[e["type"]] = e["end"]
    return merged

# adds a Contact from the first @handle or phone number when NER found none
_HANDLE_RE = re.compile(r"@\w+", re.IGNORECASE)
_PHONE_RE  = re.compile(r"\+\d[\d\s()-]{7,}\d")  # e.g. "+1 (702) 555-0114", "+44 7700 900312"

def ensure_contact_entity(entities_dedup: list[dict], text: str) -> list[dict]:
    if any(e["type"] == "Contact" for e in entities_dedup):
        return entities_dedup
    m = _HANDLE_RE.search(text) or _PHONE_RE.search(text)
    if not m:
        return entities_dedup
    return entities_dedup + [{"text": m.group(0), "type": "Contact", "start": m.start(), "end": m.end()}]

# ---------------------------------------------------------------------------
# entity pooling
# ---------------------------------------------------------------------------

def build_offset_index(content_offsets) -> tuple[list[int], list[int]]:
    starts = [s for s, _e in content_offsets]
    ends   = [e for _s, e in content_offsets]
    return starts, ends

# token index range covered by the entity's characters
def get_entity_token_range(entity: dict, offset_index) -> tuple[int, int] | None:
    starts, ends = offset_index
    i_start = bisect.bisect_right(ends, entity["start"])      # first token ending after entity start
    i_end   = bisect.bisect_left(starts, entity["end"]) - 1   # last token starting before entity end
    if i_start > i_end or i_start >= len(starts) or i_end < 0:
        return None
    return (i_start, i_end)

# every window that fully contains the given token range
def find_windows(window_cache, tok_range):
    return [
        (features, chunk_start)
        for window_entry in window_cache
        for chunk_start, chunk_end, features, _cls in [window_entry]
        if chunk_start <= tok_range[0] and tok_range[1] < chunk_end
    ]


def pool_message_entity_vectors(entity_tuples, content_offsets, window_cache):
    entities, vecs = [], []
    offset_index = build_offset_index(content_offsets)
    for node_id, char_start, char_end, etype in entity_tuples:
        tok_range = get_entity_token_range({"start": char_start, "end": char_end}, offset_index)
        if tok_range is None:
            continue
        matches = find_windows(window_cache, tok_range)
        if not matches:
            continue
        # mean over the span's tokens; window position 0 is [CLS], so token t sits at t - chunk_start + 1
        span_vecs = [
            features[tok_range[0] - chunk_start + 1:tok_range[1] - chunk_start + 2].mean(dim=0)
            for features, chunk_start in matches
        ]
        vecs.append(torch.stack(span_vecs).mean(dim=0) if len(span_vecs) > 1 else span_vecs[0])
        entities.append({"node_id": node_id, "start": char_start, "end": char_end, "type": etype})
    if not entities:
        return [], None
    return entities, torch.stack(vecs)


# ---------------------------------------------------------------------------
# relation context pooling
# ---------------------------------------------------------------------------

MAX_BETWEEN_TOKENS = 32  # cap on how many tokens contribute to a pair's between-span vector

# char range strictly between two entity spans; None if they are adjacent or overlapping
def between_char_span(ent_a: dict, ent_b: dict) -> tuple[int, int] | None:
    first, second = (ent_a, ent_b) if ent_a["start"] <= ent_b["start"] else (ent_b, ent_a)
    start, end = first["end"], second["start"]
    return (start, end) if end > start else None

# stitches the window features into one [content_length, hidden_dim] tensor
def build_full_features(window_cache):
    pieces = []
    for idx, window_entry in enumerate(window_cache):
        chunk_start, chunk_end, features, _cls = window_entry
        owned_end = window_cache[idx + 1][0] - 1 if idx + 1 < len(window_cache) else chunk_end - 1
        offset = chunk_start - 1
        pieces.append(features[chunk_start - offset:owned_end - offset + 1])
    return torch.cat(pieces, dim=0)

# gathers many variable-length token-index lists from one feature tensor in a single indexing call
def batched_index_gather(full_features, idx_lists, device):
    lengths = np.fromiter((len(ix) for ix in idx_lists), dtype=np.int64, count=len(idx_lists))
    max_len = int(lengths.max())
    n = len(idx_lists)

    # ragged lists -> padded [n, max_len] index matrix, vectorized with numpy
    flat = np.concatenate(idx_lists)
    row_idx = np.repeat(np.arange(n), lengths)
    row_starts = np.concatenate(([0], np.cumsum(lengths)[:-1]))
    col_idx = np.arange(flat.shape[0]) - np.repeat(row_starts, lengths)

    idx_np  = np.zeros((n, max_len), dtype=np.int64)
    mask_np = np.zeros((n, max_len), dtype=bool)
    idx_np[row_idx, col_idx]  = flat
    mask_np[row_idx, col_idx] = True

    idx_tensor = torch.from_numpy(idx_np).to(device)
    mask       = torch.from_numpy(mask_np).to(device)
    return full_features[idx_tensor], mask  # [E, L, H], [E, L]

# attention-pools the token features between the two entities of each candidate pair.
def pool_between_vectors(edges, positions, offset_index, full_features, ref_tensor, attention_layer):
    zero_vec = torch.zeros(ref_tensor.shape[-1], device=ref_tensor.device, dtype=ref_tensor.dtype)
    content_len = full_features.size(0)
    half = MAX_BETWEEN_TOKENS // 2

    # (i, j) and (j, i) share the same span, so pool once per distinct span and copy it to each edge
    key_of_edge = [None] * len(edges)
    idx_list_of_key = {}
    key_order = []

    for idx in range(len(edges)):
        start_i, end_i, start_j, end_j = positions[idx]
        key = (start_i, end_i, start_j, end_j) if start_i <= start_j else (start_j, end_j, start_i, end_i)
        key_of_edge[idx] = key

        if key in idx_list_of_key:
            continue
        key_order.append(key)

        span = between_char_span({"start": start_i, "end": end_i}, {"start": start_j, "end": end_j})
        if span is None:
            idx_list_of_key[key] = None
            continue
        tok_range = get_entity_token_range({"start": span[0], "end": span[1]}, offset_index)
        if tok_range is None:
            idx_list_of_key[key] = None
            continue
        s, e = max(0, tok_range[0]), min(content_len - 1, tok_range[1])
        if s > e:
            idx_list_of_key[key] = None
            continue
        if e - s + 1 > MAX_BETWEEN_TOKENS:
            idx_list_of_key[key] = list(range(s, s + half)) + list(range(e - half + 1, e + 1))
        else:
            idx_list_of_key[key] = list(range(s, e + 1))

    valid_keys = [k for k in key_order if idx_list_of_key[k] is not None]
    idx_lists = [idx_list_of_key[k] for k in valid_keys]

    out = zero_vec.unsqueeze(0).expand(len(edges), -1).clone()
    if idx_lists:
        padded, mask = batched_index_gather(full_features, idx_lists, ref_tensor.device)
        attn_scores = attention_layer(padded).squeeze(-1).clamp(min=-10, max=10)  # [E, L]
        attn_weights = torch.softmax(attn_scores.masked_fill(~mask, float("-inf")), dim=1)
        pooled = (padded * attn_weights.unsqueeze(-1)).sum(dim=1).to(ref_tensor.dtype)
        key_to_row = {k: r for r, k in enumerate(valid_keys)}
        edge_valid_idx = [idx for idx, k in enumerate(key_of_edge) if idx_list_of_key[k] is not None]
        edge_rows = [key_to_row[key_of_edge[idx]] for idx in edge_valid_idx]
        edge_idx_t = torch.tensor(edge_valid_idx, device=out.device, dtype=torch.long)
        row_idx_t  = torch.tensor(edge_rows, device=pooled.device, dtype=torch.long)
        out[edge_idx_t] = pooled[row_idx_t]

    return out


# ---------------------------------------------------------------------------
# model heads
# ---------------------------------------------------------------------------

class ClassificationHead(nn.Module):
    def __init__(self, input_dim: int, num_labels: int = 2, dropout: float = 0.1):
        super().__init__()
        self.head = nn.Sequential(
            nn.Linear(input_dim, 512),
            nn.ReLU(),
            nn.LayerNorm(512),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.LayerNorm(256),
            nn.Dropout(dropout),
            nn.Linear(256, num_labels),
        )

    def forward(self, x):
        return self.head(x)


class NERHead(nn.Module):
    def __init__(self, num_labels, hidden_dim, num_lstm_layers=1, dropout=0.1,
                 n_prefix=1, loss_fn="crf",
                 apl_alpha=1.0, apl_beta=1.0, apl_gamma=0.5, apl_lambda=0.5):
        super().__init__()
        self.model = NER_BiLSTM_CRF(
            num_labels=num_labels, hidden_dim=hidden_dim,
            num_lstm_layers=num_lstm_layers, dropout=dropout,
            n_prefix=n_prefix, loss_fn=loss_fn,
            apl_alpha=apl_alpha, apl_beta=apl_beta,
            apl_gamma=apl_gamma, apl_lambda=apl_lambda,
        )


# ---------------------------------------------------------------------------
# multi-task model
# ---------------------------------------------------------------------------

class MultiTaskModel(nn.Module):

    def __init__(
        self,
        transformer_model_name: str,
        num_ner_labels: int,
        label_classes,
        dropout: float = 0.1,
        lstm_layers: int = 1,
        device: str = "cpu",
        lambda_for_loss: float = 0.3,
        n_prefix: int = 1, # tokens prepend by transformer model - [CLS] for BERT hence 1
        loss_fn: str = "crf",
        apl_alpha: float = 1.0,
        apl_beta: float = 1.0,
        apl_gamma: float = 0.5,
        apl_lambda: float = 0.5,
        relation_pos_weight: float | dict = 1.0,  # float = uniform, dict {relation_name: weight} = per class
        proto_dim: int = 128,  # embedding dimension of the prototype relation classifier
        relation_temperature: float = 10.0,  # cosine-similarity temperature, capped at 50
        use_relevance: bool = True,  # without it every message is reported relevant
    ):
        super().__init__()
        self.proto_dim = proto_dim
        self.relation_temperature = relation_temperature
        self.use_relevance = use_relevance
        # NER and relevance use one backbone; the relation head has its own, fine-tuned in Stage 2
        self.transformer_backbone = Transformer_Model(transformer_model_name)
        self.relation_backbone = Transformer_Model(transformer_model_name)
        hidden_size = self.transformer_backbone.transformer_model.config.hidden_size

        self.label_classes   = label_classes
        self.device          = device
        self.lambda_for_loss = lambda_for_loss
        self.n_prefix        = n_prefix
        self.cls_loss_fn     = "apl" if loss_fn == "apl" else "ce"
        self.apl_alpha       = apl_alpha
        self.apl_beta        = apl_beta
        self.apl_gamma       = apl_gamma

        self.ner_head = NERHead(
            num_labels=num_ner_labels,
            hidden_dim=hidden_size,
            dropout=dropout,
            num_lstm_layers=lstm_layers,
            n_prefix=n_prefix,
            loss_fn=loss_fn,
            apl_alpha=apl_alpha,
            apl_beta=apl_beta,
            apl_gamma=apl_gamma,
            apl_lambda=apl_lambda,
        )


        self.classification_heads = nn.ModuleDict({
            "relevance": ClassificationHead(hidden_size, num_labels=2, dropout=dropout)
        }) if use_relevance else nn.ModuleDict()

        relation_loss_fn = "apl" if loss_fn == "apl" else "ce"
        self.relation_classifier = TwoHeadPrototypeRelationClassifier(
            hidden_dim=hidden_size,
            proto_dim=proto_dim,
            group_a_relations=CONTACT_RELATIONS,
            group_b_relations=ATTRIBUTE_RELATIONS,
            dropout=dropout,
            loss_fn=relation_loss_fn,
            apl_alpha=apl_alpha, apl_beta=apl_beta, apl_gamma=apl_gamma,
            pos_weight=relation_pos_weight,
            temperature=relation_temperature,
        )
        self.cls_projection = nn.Linear(hidden_size, hidden_size)
        self.between_span_attention = nn.Linear(hidden_size, 1)  # attention query for between-span tokens

    # Stage 1 training losses for one window batch
    def forward(self, input_tokens, attention_mask, ner_labels):
        embeddings = self.transformer_backbone.extract_embeddings(
            input_ids=input_tokens, attention_mask=attention_mask
        )
        ner_loss = self.ner_head.model(embeddings, attention_mask, ner_labels)
        cls_logits = self.classification_heads["relevance"](embeddings[:, 0]) if self.use_relevance else None
        return ner_loss, cls_logits

    def cls_loss(self, cls_logits, cls_labels):
        device_type = "cuda" if cls_logits.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            if self.cls_loss_fn == "apl":
                return _nfl_rce_loss(cls_logits.float(), cls_labels, self.apl_alpha, self.apl_beta, self.apl_gamma)
            return nn.CrossEntropyLoss()(cls_logits.float(), cls_labels)

    # ---------------------------------------------------------------------------
    # build feature input for relation head, score candidate pairs, etc.
    # ---------------------------------------------------------------------------

    # pairs with a Contact head go to the offers/requests group, all others to has/targets
    def head_group_of(self, edges, entities):
        return ["contact" if entities[h]["type"] == "Contact" else "attribute" for h, _t in edges]

    # yields (classifier group, edge positions, logits) for each head group that has edges
    def score_relation_groups(self, node_vecs, edges, entities, entity_type_ids, between_vecs):
        groups = self.head_group_of(edges, entities)
        for group_name, group in (("contact", "a"), ("attribute", "b")):
            pos_list = [i for i, g in enumerate(groups) if g == group_name]
            if not pos_list:
                continue
            idx_t = torch.tensor(pos_list, device=between_vecs.device)
            logits = self.relation_classifier.score_pairs(
                group, node_vecs, [edges[i] for i in pos_list], entity_type_ids, between_vecs[idx_t])
            yield group, pos_list, logits

    def relation_predict(self, node_vecs, edges, entities, entity_type_ids, between_vecs, relation_thresholds=None):
        preds = [None] * len(edges)
        for group, pos_list, logits in self.score_relation_groups(node_vecs, edges, entities, entity_type_ids, between_vecs):
            for pos, p in zip(pos_list, self.relation_classifier.predict(group, logits, relation_thresholds)):
                preds[pos] = p
        return preds

    def relation_loss(self, node_vecs, edges, entities, pair_labels, entity_type_ids, between_vecs):
        rel2id = self.relation_classifier.rel2id
        losses = [
            self.relation_classifier.loss(group, logits, [
                rel2id[group].get(ID2REL[pair_labels[i]], rel2id[group]["no_relation"]) for i in pos_list
            ])
            for group, pos_list, logits in self.score_relation_groups(node_vecs, edges, entities, entity_type_ids, between_vecs)
        ]
        return sum(losses) / len(losses)

    # adds the message context (mean [CLS] over all windows) to every entity vector
    def add_cls_context(self, node_vecs, window_cache):
        cls_embedding = torch.stack([w[3] for w in window_cache]).mean(dim=0)
        cls_context = self.cls_projection(cls_embedding.unsqueeze(0)).squeeze(0)
        return node_vecs + cls_context.unsqueeze(0)

    # relation classifier inputs besides the entity vectors: entity type ids and the
    # attention-pooled context between the two entities of every candidate pair
    def relation_context(self, edges, entities, mention_spans, content_offsets, window_cache, node_vecs):
        offset_index  = build_offset_index(content_offsets)
        full_features = build_full_features(window_cache).float()
        positions = [effective_positions(entities, mention_spans, i, j) for i, j in edges]
        entity_type_ids = torch.tensor(
            [ENTITY_TYPE2ID.get(e["type"], 0) for e in entities], device=node_vecs.device, dtype=torch.long,
        )
        between_vecs = pool_between_vectors(edges, positions, offset_index, full_features, node_vecs, self.between_span_attention)
        return entity_type_ids, between_vecs

    # returns (head entity, tail entity, relation, confidence) for one message, at most
    # top_k_per_entity relations per head entity
    def relation_forward_message(self, entities, node_vecs, content_offsets, window_cache,
                                  top_k_per_entity: int = 50, relation_thresholds=None):
        edges = drop_never_observed_type_pairs(all_valid_pairs(len(entities)), entities)
        if not edges:
            return []
        edges, _ = cap_pairs_for_memory(edges, MAX_PAIRS_PER_MESSAGE)
        device_type = "cuda" if node_vecs.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            node_vecs = self.add_cls_context(node_vecs.float(), window_cache)
            preds = self.relation_predict(
                node_vecs, edges, entities,
                *self.relation_context(edges, entities, {}, content_offsets, window_cache, node_vecs),
                relation_thresholds=relation_thresholds)

        by_head: dict[int, list[tuple[int, str, float]]] = {}
        for idx, (rel_name, conf) in enumerate(preds):
            if rel_name != "no_relation":
                by_head.setdefault(edges[idx][0], []).append((idx, rel_name, conf))
        kept = []
        for idxs in by_head.values():
            idxs.sort(key=lambda t: t[2], reverse=True)
            kept.extend(idxs[:top_k_per_entity])
        return [(entities[edges[idx][0]], entities[edges[idx][1]], rel_name, conf) for idx, rel_name, conf in kept]

    # ---------------------------------------------------------------------------
    # training
    # ---------------------------------------------------------------------------

    # yields one batch per window position: the messages that have that window, and their inputs
    def window_slots(self, messages: list[dict]):
        for window_idx in range(max(len(m["windows"]) for m in messages)):
            active = [i for i, m in enumerate(messages) if window_idx < len(m["windows"])]
            windows = [messages[i]["windows"][window_idx] for i in active]
            input_ids      = torch.stack([w["input_ids"] for w in windows]).to(self.device)
            attention_mask = torch.stack([w["attention_mask"] for w in windows]).to(self.device)
            yield active, windows, input_ids, attention_mask

    # Stage 1: backbone + NER + relevance, averaged over all windows
    def forward_batch_ner_relevance(self, messages: list[dict], device_type: str, use_fp16: bool = False):
        loss_sum, n_rows = 0, 0
        for active, windows, input_ids, attention_mask in self.window_slots(messages):
            ner_labels = torch.stack([w["ner_labels"] for w in windows]).to(self.device)
            with torch.autocast(device_type=device_type, enabled=use_fp16):
                ner_loss, cls_logits = self.forward(input_ids, attention_mask, ner_labels)
            if self.use_relevance:
                cls_labels = torch.stack([messages[i]["cls_label"] for i in active]).to(self.device)
                cls_loss = self.cls_loss(cls_logits, cls_labels)
                slot_loss = (1 - self.lambda_for_loss) * ner_loss + self.lambda_for_loss * cls_loss
            else:
                slot_loss = ner_loss
            loss_sum = loss_sum + slot_loss * len(active)
            n_rows += len(active)
        return loss_sum / n_rows

    # per-window embeddings of the relation backbone; entries (chunk_start, chunk_end, features, [CLS])
    def relation_window_features(self, messages: list[dict], device_type: str, use_fp16: bool):
        window_cache = [[] for _ in messages]
        for active, windows, input_ids, attention_mask in self.window_slots(messages):
            with torch.autocast(device_type=device_type, enabled=use_fp16):
                embeddings = self.relation_backbone.extract_embeddings(input_ids=input_ids, attention_mask=attention_mask)
            for local_i, i in enumerate(active):
                w = windows[local_i]
                window_cache[i].append((w["chunk_start"], w["chunk_end"], embeddings[local_i], embeddings[local_i, 0]))
        return window_cache

    # Stage 2: relation heads only (backbone/NER frozen), trained on gold entities and pairs
    def forward_batch_relation_gold(self, messages: list[dict], device_type: str, use_fp16: bool = False):
        self.transformer_backbone.eval()
        self.ner_head.eval()
        self.classification_heads.eval()

        relation_losses = []
        for m, window_cache in zip(messages, self.relation_window_features(messages, device_type, use_fp16)):
            entity_tuples = [(nid, *spans[0]) for nid, spans in m["node_id_to_char"].items()]
            entities, node_vecs = pool_message_entity_vectors(entity_tuples, m["content_offsets"], window_cache)
            if not entities:
                continue
            node_vecs = self.add_cls_context(node_vecs.float(), window_cache)
            mention_spans = {
                nid: [(s, e) for s, e, _t in spans]
                for nid, spans in m["node_id_to_char"].items()
                if len(spans) > 1
            }
            edges = all_valid_pairs(len(entities))
            pair_labels = [
                REL2ID.get(m["gold_relations"].get((entities[a]["node_id"], entities[b]["node_id"])),
                            REL2ID["no_relation"])
                for a, b in edges
            ]
            edges, pair_labels = cap_pairs_for_memory(edges, MAX_PAIRS_PER_MESSAGE, pair_labels,
                                                       neg_per_pos_ratio=NEG_PER_POS_RATIO,
                                                       head_group_of=self.head_group_of(edges, entities))
            if not edges:
                continue
            loss = self.relation_loss(
                node_vecs, edges, entities, pair_labels,
                *self.relation_context(edges, entities, mention_spans, m["content_offsets"], window_cache, node_vecs))
            if torch.isfinite(loss):
                relation_losses.append(loss)

        if not relation_losses:
            return next(self.relation_classifier.parameters()).sum() * 0.0
        return torch.stack(relation_losses).mean()

    # training loop for one stage: gradient accumulation, clipping, early stopping.
    # forward_function(messages, device_type, use_fp16) -> scalar loss
    def run_training_stage(
        self, stage_name, forward_function, param_groups,
        train_loader, val_loader, epochs, grad_accum_steps, patience, fp16, max_grad_norm,
        checkpoint_path=None,
    ):
        optimizer   = torch.optim.AdamW(param_groups)
        use_fp16    = fp16 and str(self.device).startswith("cuda")
        scaler      = torch.amp.GradScaler("cuda", enabled=use_fp16)
        device_type = "cuda" if use_fp16 else "cpu"

        best_val_loss     = float("inf")
        epochs_no_improve = 0
        best_state_dict   = None  # weights at the best val loss, restored when the stage ends
        ckpt_thread       = None  # writes the epoch checkpoint in the background

        n_batches = len(train_loader)
        log_every = max(1, n_batches // 10)

        steps_per_epoch    = -(-n_batches // grad_accum_steps)
        n_optimizer_steps  = steps_per_epoch * epochs
        scheduler = get_linear_schedule_with_warmup(
            optimizer,
            num_warmup_steps=int(0.1 * n_optimizer_steps),
            num_training_steps=n_optimizer_steps,
        )

        # resume after a crash; weights are restored, optimizer and scaler state are not
        start_epoch = 0
        if checkpoint_path and os.path.exists(checkpoint_path):
            print(f"[{stage_name}] Resuming from checkpoint {checkpoint_path} ...")
            ckpt = torch.load(checkpoint_path, map_location=self.device)
            self.load_state_dict(ckpt["state_dict"], strict=False)
            start_epoch        = ckpt["epoch"] + 1
            best_val_loss       = ckpt.get("best_val_loss", float("inf"))
            epochs_no_improve   = ckpt.get("epochs_no_improve", 0)
            best_state_dict     = ckpt.get("best_state_dict")
            with warnings.catch_warnings():
                # fast-forwards the LR schedule without optimizer steps, which warns
                warnings.filterwarnings("ignore", message=".*lr_scheduler.step.*")
                for _ in range(start_epoch * steps_per_epoch):
                    scheduler.step()
            print(f"[{stage_name}] Resumed at epoch {start_epoch + 1}/{epochs} "
                  f"(best_val_loss so far: {best_val_loss:.4f})")
            if start_epoch >= epochs:
                print(f"[{stage_name}] Checkpoint already covers all {epochs} epochs, skipping stage.")
                if best_state_dict is not None:
                    self.load_state_dict(best_state_dict)
                    print(f"[{stage_name}] Restored best weights (val loss {best_val_loss:.4f}).")
                return

        for epoch in range(start_epoch, epochs):
            self.train()
            total_loss = 0
            optimizer.zero_grad()
            print(f"\n[{stage_name}] Epoch {epoch + 1}/{epochs} - {n_batches} batches")

            for step, messages in enumerate(train_loader):
                with torch.autocast(device_type=device_type, enabled=use_fp16):
                    loss = forward_function(messages, device_type, use_fp16) / grad_accum_steps

                if not torch.isfinite(loss):
                    ids = [m.get("message_id") for m in messages]
                    print(f"[{stage_name}] WARNING: non-finite loss at step {step + 1}/{n_batches} "
                          f"for message_id(s) {ids}")

                scaler.scale(loss).backward()
                if torch.isfinite(loss):
                    total_loss += loss.item() * grad_accum_steps

                if (step + 1) % grad_accum_steps == 0 or (step + 1) == n_batches:
                    scaler.unscale_(optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        [p for group in param_groups for p in group["params"]], max_norm=max_grad_norm,
                    )
                    scaler.step(optimizer)
                    scaler.update()
                    scheduler.step()
                    optimizer.zero_grad()

                if (step + 1) % log_every == 0 or (step + 1) == n_batches:
                    avg_so_far = total_loss / (step + 1)
                    print(f"  step {step + 1}/{n_batches} "
                          f"({100*(step+1)/n_batches:.0f}%)  loss={avg_so_far:.4f}")

            avg_train_loss = total_loss / n_batches

            self.eval()
            val_loss = 0.0
            with torch.no_grad():
                for messages in val_loader:
                    val_loss += forward_function(messages, device_type, False).item()
            val_loss /= len(val_loader)

            print(f"[{stage_name}] Epoch {epoch + 1}/{epochs} done - train loss: {avg_train_loss:.4f}  val loss: {val_loss:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                epochs_no_improve = 0
                best_state_dict = {k: v.detach().cpu().clone() for k, v in self.state_dict().items()}
            else:
                epochs_no_improve += 1

            if checkpoint_path:
                if ckpt_thread is not None:
                    ckpt_thread.join()
                state_to_save = {
                    "state_dict":        {k: v.detach().cpu().clone() for k, v in self.state_dict().items()},
                    "epoch":             epoch,
                    "best_val_loss":     best_val_loss,
                    "epochs_no_improve": epochs_no_improve,
                    "best_state_dict":   best_state_dict,
                }
                ckpt_thread = threading.Thread(target=torch.save, args=(state_to_save, checkpoint_path))
                ckpt_thread.start()

            if epochs_no_improve >= patience:
                print(f"[{stage_name}] Early stopping: val loss no improvement for {patience} consecutive epochs.")
                break

        if ckpt_thread is not None:
            ckpt_thread.join()
        if best_state_dict is not None:
            self.load_state_dict(best_state_dict)
            print(f"[{stage_name}] Restored best weights (val loss {best_val_loss:.4f}).")
        if checkpoint_path and os.path.exists(checkpoint_path):
            os.remove(checkpoint_path)

    # two sequential stages: Stage 1 trains backbone + NER + relevance; Stage 2 trains
    # the relation backbone and relation heads with the Stage 1 weights frozen.
    def train_model(
        self,
        train_dataloader,
        epochs:           int   = 10,
        relation_epochs:  int   = 10,
        lr_backbone:      float = 2e-5,
        lr_head:          float = 1e-4,
        relation_lr:      float | None = None,  # Stage 2 relation-head LR; defaults to lr_head if unset
        grad_accum_steps: int   = 2,
        patience:         int   = 5,
        fp16:             bool  = True,
        max_grad_norm:    float = 1.0,
        checkpoint_path:  str | None = None,  # base path -- per-stage checkpoints derived from it, deleted on clean finish
        batch_size_stage1: int | None = None,
    ):
        batch_size = train_dataloader.batch_size
        stage1_batch_size = batch_size_stage1 or batch_size
        self._train_config = {
            "epochs":            epochs,
            "relation_epochs":   relation_epochs,
            "batch_size":        batch_size,
            "batch_size_stage1": stage1_batch_size,
            "lr_backbone":       lr_backbone,
            "lr_head":           lr_head,
            "grad_accum_steps":  grad_accum_steps,
            "patience":          patience,
        }

        # 90/10 train/validation split, fixed at seed 42 for every training seed
        dataset    = train_dataloader.dataset
        n_val      = max(1, int(0.1 * len(dataset)))
        split_generator = torch.Generator().manual_seed(42)
        perm       = torch.randperm(len(dataset), generator=split_generator).tolist()
        val_set    = set(perm[:n_val])
        train_idx  = [i for i in range(len(dataset)) if i not in val_set]
        val_idx    = [i for i in range(len(dataset)) if i in val_set]
        train_subset, val_subset = Subset(dataset, train_idx), Subset(dataset, val_idx)
        pin = str(self.device).startswith("cuda")

        def loaders(size):
            return tuple(DataLoader(subset, batch_size=size, shuffle=shuffle, pin_memory=pin, collate_fn=collate_messages)
                         for subset, shuffle in ((train_subset, True), (val_subset, False)))

        train_loader_s1, val_loader_s1 = loaders(stage1_batch_size)
        train_loader_s2, val_loader_s2 = loaders(batch_size)
        print(f"  Train: {len(train_subset)} samples, Val: {len(val_subset)} samples "
              f"(stage1 batch_size={stage1_batch_size}, stage2 batch_size={batch_size})")

        stage1_ckpt = f"{checkpoint_path}.stage1.ckpt" if checkpoint_path else None
        stage2_ckpt = f"{checkpoint_path}.stage2.ckpt" if checkpoint_path else None

        # Stage 1: backbone + NER + relevance. A Stage 2 checkpoint without a Stage 1
        # checkpoint means Stage 1 finished in an earlier run.
        skip_stage1 = stage1_ckpt and not os.path.exists(stage1_ckpt) and stage2_ckpt and os.path.exists(stage2_ckpt)
        if skip_stage1:
            print(f"[stage1 ner+relevance] {stage1_ckpt} not found but {stage2_ckpt} exists -- "
                  f"Stage 1 already completed on a prior run, skipping straight to Stage 2 resume.")
        else:
            stage1_param_groups = [
                {"params": self.transformer_backbone.parameters(), "lr": lr_backbone},
                {"params": self.ner_head.parameters(),              "lr": lr_head},
            ]
            if self.use_relevance:
                stage1_param_groups.append({"params": self.classification_heads.parameters(), "lr": lr_head})
            self.run_training_stage(
                "stage1 ner+relevance", self.forward_batch_ner_relevance, stage1_param_groups,
                train_loader_s1, val_loader_s1, epochs, grad_accum_steps, patience, fp16, max_grad_norm,
                checkpoint_path=stage1_ckpt,
            )

        # Stage 2: relation heads only (backbone/NER frozen)
        relation_lr = relation_lr if relation_lr is not None else lr_head
        stage2_param_groups = [
            {"params": self.relation_classifier.parameters(), "lr": relation_lr},
            {"params": self.between_span_attention.parameters(), "lr": relation_lr},
            {"params": self.cls_projection.parameters(),        "lr": relation_lr},
            {"params": self.relation_backbone.parameters(),     "lr": lr_backbone},
        ]
        self.run_training_stage(
            "stage2 relation", self.forward_batch_relation_gold, stage2_param_groups,
            train_loader_s2, val_loader_s2, relation_epochs, grad_accum_steps, patience, fp16, max_grad_norm,
            checkpoint_path=stage2_ckpt,
        )

    # ---------------------------------------------------------------------------
    # inference
    # ---------------------------------------------------------------------------

    # predicts entities, relevance and relations for a list of message dicts
    def predict_mtl(self, messages: list[dict], tokenizer, id2label: dict,
                max_length: int = 512, window_overlap: int = 128, batch_size: int = 8,
                top_k_per_entity: int = 50, relation_thresholds: dict[str, float] | None = None) -> list[dict]:

        self.eval()
        results = []
        n_pre = self.ner_head.model.n_prefix
        device_type = "cuda" if self.device == "cuda" else "cpu"

        # length-sorted batches pad less; the original order is restored at the end
        order    = sorted(range(len(messages)), key=lambda i: len(messages[i]["message"]))
        messages = [messages[i] for i in order]

        with torch.inference_mode():
            for batch_start in range(0, len(messages), batch_size):
                batch_msgs  = messages[batch_start:batch_start + batch_size]
                batch_texts = [preprocess_message(m["message"]) for m in batch_msgs]
                batch_content = [tokenize_content(t, tokenizer) for t in batch_texts]
                batch_window_ranges = [
                    list(window_ranges(len(cids), max_length, window_overlap))
                    for cids, _, _ in batch_content
                ]
                n = len(batch_msgs)
                max_windows = max(len(w) for w in batch_window_ranges)

                all_entities: list[list[list[dict]]] = [[] for _ in range(n)]
                window_cache: list[list[tuple]] = [[] for _ in range(n)]
                is_relevant_any = [not self.use_relevance] * n

                for window_idx in range(max_windows):
                    active = [i for i in range(n) if window_idx < len(batch_window_ranges[i])]
                    if not active:
                        continue
                    batch_windows = []
                    for i in active:
                        chunk_start, chunk_end = batch_window_ranges[i][window_idx]
                        content_ids, content_offsets, content_word_ids = batch_content[i]
                        batch_windows.append((content_ids, content_offsets, content_word_ids, chunk_start, chunk_end))

                    input_ids, attention_mask, offsets_batch, word_ids_batch = create_batched_window_tensors(
                        batch_windows, tokenizer, self.device, max_length)

                    with torch.autocast(device_type=device_type, enabled=(device_type == "cuda")):
                        embeddings = self.transformer_backbone.extract_embeddings(
                            input_ids=input_ids, attention_mask=attention_mask)
                        features_batch = self.ner_head.model.extract_features(embeddings)
                        ner_preds = self.ner_head.model.decode(features_batch, attention_mask)
                        cls_logits = self.classification_heads["relevance"](embeddings[:, 0]) if self.use_relevance else None
                        relation_embeddings = self.relation_backbone.extract_embeddings(
                            input_ids=input_ids, attention_mask=attention_mask)
                    cls_preds = torch.argmax(cls_logits, dim=-1) if self.use_relevance else None

                    for local_i, i in enumerate(active):
                        text, offsets, word_ids = batch_texts[i], offsets_batch[local_i], word_ids_batch[local_i]

                        pred_ids = [0] * n_pre + ner_preds[local_i]
                        entities = _bio_to_spans(pred_ids, word_ids, offsets, text, id2label)
                        all_entities[i].append(entities)
                        if self.use_relevance:
                            is_relevant_any[i] = is_relevant_any[i] or bool(cls_preds[local_i].item())

                        chunk_start, chunk_end = batch_window_ranges[i][window_idx]
                        window_cache[i].append((chunk_start, chunk_end, relation_embeddings[local_i], relation_embeddings[local_i, 0]))

                # per message
                for i, msg in enumerate(batch_msgs):
                    text = batch_texts[i]
                    _content_ids, content_offsets, _content_word_ids = batch_content[i]
                    entities_dedup = deduplicate_windowed_entities(all_entities[i])
                    entities_dedup = ensure_contact_entity(entities_dedup, text)

                    entity_tuples = [
                        (f"{e['start']}:{e['end']}:{e['type']}", e["start"], e["end"], e["type"])
                        for e in entities_dedup if ENTITY_TYPE2ID.get(e["type"]) is not None
                    ]
                    entities, node_vecs = pool_message_entity_vectors(entity_tuples, content_offsets, window_cache[i])

                    relations = []
                    if entities:
                        preds = self.relation_forward_message(
                            entities, node_vecs, content_offsets, window_cache[i],
                            top_k_per_entity=top_k_per_entity, relation_thresholds=relation_thresholds)
                        for head_ent, tail_ent, rel_name, conf in preds:
                            relations.append({
                                "head":       text[head_ent["start"]:head_ent["end"]].strip(),
                                "tail":       text[tail_ent["start"]:tail_ent["end"]].strip(),
                                "relation":   rel_name,
                                "confidence": round(conf, 4),
                            })

                    results.append({
                        "message_id":  msg["message_id"],
                        "message":     text,
                        "is_relevant": is_relevant_any[i],
                        "relations":   relations,
                        "entities":    entities_dedup,
                    })

        restored = [None] * len(order)
        for sorted_pos, orig_pos in enumerate(order):
            restored[orig_pos] = results[sorted_pos]
        return restored

    # ---------------------------------------------------------------------------
    # checkpoints
    # ---------------------------------------------------------------------------

    def save_model(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        torch.save({
            "state_dict": self.state_dict(),
            "config": {
                "transformer_model_name": self.transformer_backbone.transformer_model_name,
                "num_labels_ner":         self.ner_head.model.num_labels,
                "label_classes":          self.label_classes,
                "lambda_for_loss":        self.lambda_for_loss,
                "proto_dim":              self.proto_dim,
                "relation_temperature":   self.relation_temperature,
                "use_relevance":          self.use_relevance,
            },
            "train_config": getattr(self, "_train_config", {}),
        }, path)
        print(f"Model saved -> {path}")

    @classmethod
    def load_model(cls, path: str, device: str = "cpu") -> "MultiTaskModel":
        checkpoint = torch.load(path, map_location=device)
        cfg = checkpoint["config"]
        model = cls(
            transformer_model_name=cfg["transformer_model_name"],
            num_ner_labels=cfg["num_labels_ner"],
            label_classes=cfg["label_classes"],
            lambda_for_loss=cfg["lambda_for_loss"],
            proto_dim=cfg["proto_dim"],
            relation_temperature=cfg["relation_temperature"],
            use_relevance=cfg["use_relevance"],
            device=device,
        )
        # checkpoints from before the pre-head context was removed still hold its (unused) attention layer
        state_dict = {k: v for k, v in checkpoint["state_dict"].items() if not k.startswith("pre_head_attention.")}
        model.load_state_dict(state_dict)
        model._train_config = checkpoint.get("train_config", {})
        model.to(device)
        return model
