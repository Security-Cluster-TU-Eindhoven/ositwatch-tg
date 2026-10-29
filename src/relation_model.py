import math
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

from ontology import ENTITY_TYPES as _ENTITY_TYPE_STRS, NEVER_OBSERVED_PAIR_TYPES


# ---------------------------------------------------------------------------
# label space
# ---------------------------------------------------------------------------

RELATIONS     = ["no_relation", "has", "offers", "requests", "targets"]
REL2ID        = {r: i for i, r in enumerate(RELATIONS)}
ID2REL        = {i: r for r, i in REL2ID.items()}

# the prototype classifier's two heads: group_a scores Contact heads, group_b all others
CONTACT_RELATIONS   = ["no_relation", "offers", "requests"]
ATTRIBUTE_RELATIONS = ["no_relation", "has", "targets"]

# loss weights: sqrt(inverse frequency) of each relation type in the training data
RELATION_CLASS_WEIGHTS = {"has": 4.6, "offers": 4.6, "targets": 5.9, "requests": 20.1}
# inference: minimum probability for a relation type to win over no_relation
RELATION_THRESHOLDS = {"has": 0.1, "offers": 0.6, "requests": 0.1, "targets": 0.1}


# ---------------------------------------------------------------------------
# entity type vocabulary
# ---------------------------------------------------------------------------

ENTITY_TYPE_NAMES = [t.split(":")[0].strip() for t in _ENTITY_TYPE_STRS]
ENTITY_TYPE2ID    = {t: i + 1 for i, t in enumerate(ENTITY_TYPE_NAMES)}  # 0 = unknown
NUM_ENTITY_TYPES  = len(ENTITY_TYPE_NAMES) + 1   # +1 for unknown (index 0)
TYPE_EMBED_DIM    = 32


# ---------------------------------------------------------------------------
# Active-Passive Loss (NFL + RCE) for classification with label noise
# ---------------------------------------------------------------------------

# weights: optional per-example weights, e.g. class weights for imbalanced relation types
def _nfl_rce_loss(logits, labels, alpha=1.0, beta=1.0, gamma=0.5, A=1e-4, weights=None):
    C     = logits.size(-1)
    probs = F.softmax(logits, dim=-1).clamp(min=1e-9)
    log_p = torch.log(probs)

    fl_all = -(1 - probs) ** gamma * log_p
    fl_y   = fl_all.gather(1, labels.unsqueeze(1)).squeeze(1)
    fl_sum = fl_all.sum(dim=-1).clamp(min=1e-9)
    nfl    = fl_y / fl_sum

    log_q = torch.full_like(logits, math.log(A))
    log_q.scatter_(1, labels.unsqueeze(1),
                   math.log(max(1.0 - (C - 1) * A, 1e-9)))
    rce = -(probs * log_q).sum(dim=-1)

    per_example = alpha * nfl + beta * rce
    if weights is not None:
        return (per_example * weights).sum() / weights.sum()
    return per_example.mean()


# ---------------------------------------------------------------------------
# candidate relation pairs
# ---------------------------------------------------------------------------

def _span_distance(a_start: int, a_end: int, b_start: int, b_end: int) -> int:
    if a_end <= b_start:
        return b_start - a_end
    if b_end <= a_start:
        return a_start - b_end
    return 0  # overlapping spans


def effective_positions(entities: list[dict], mention_spans: dict, i: int, j: int) -> tuple[int, int, int, int]:
    ent_i, ent_j = entities[i], entities[j]
    # at inference mention_spans is empty, so each entity has only its own span
    if not mention_spans:
        return ent_i["start"], ent_i["end"], ent_j["start"], ent_j["end"]
    spans_i = mention_spans.get(ent_i.get("node_id"), [(ent_i["start"], ent_i["end"])])
    spans_j = mention_spans.get(ent_j.get("node_id"), [(ent_j["start"], ent_j["end"])])
    def rank(t):
        si, ei, sj, ej = t
        return (_span_distance(si, ei, sj, ej), -(si + sj))
    return min(
        ((si, ei, sj, ej) for si, ei in spans_i for sj, ej in spans_j),
        key=rank,
    )


# every ordered entity pair in the message
def all_valid_pairs(n_entities: int) -> list[tuple[int, int]]:
    return [(i, j) for i in range(n_entities) for j in range(n_entities) if i != j]

# type pairs that never occur in the training data can only be no_relation, so skip them
def drop_never_observed_type_pairs(edges: list[tuple[int, int]], entities: list[dict]) -> list[tuple[int, int]]:
    return [(i, j) for i, j in edges if (entities[i]["type"], entities[j]["type"]) not in NEVER_OBSERVED_PAIR_TYPES]

# max relation candidate pairs per message due to memory constraints
MAX_PAIRS_PER_MESSAGE = 16000
NEG_PER_POS_RATIO = 20  # training-time cap on no_relation pairs kept per message

# own generator so negative-pair sampling is reproducible; main.py reseeds it with --seed
_neg_sample_rng = random.Random(42)

def _pos_neg_split(idx_universe, pair_labels):
    pos = [i for i in idx_universe if pair_labels[i] != REL2ID["no_relation"]]
    neg = [i for i in idx_universe if pair_labels[i] == REL2ID["no_relation"]]
    return pos, neg


def _keep_capped(pos_idx, neg_idx, n_neg_keep):
    n_neg_keep = max(0, min(n_neg_keep, len(neg_idx)))
    return sorted(pos_idx + _neg_sample_rng.sample(neg_idx, n_neg_keep))


def cap_pairs_for_memory(edges, max_pairs, pair_labels=None, neg_per_pos_ratio=None, head_group_of=None):
    if pair_labels is None:
        if len(edges) <= max_pairs:
            return edges, None
        keep_idx = sorted(_neg_sample_rng.sample(range(len(edges)), max_pairs))
        return [edges[i] for i in keep_idx], None

    keep_idx = []
    for group in set(head_group_of):
        group_idx = [i for i, g in enumerate(head_group_of) if g == group]
        pos_idx, neg_idx = _pos_neg_split(group_idx, pair_labels)
        keep_idx.extend(_keep_capped(pos_idx, neg_idx, max(neg_per_pos_ratio * len(pos_idx), 50)))
    keep_idx = sorted(keep_idx)
    if len(keep_idx) > max_pairs:
        pos_idx, neg_idx = _pos_neg_split(keep_idx, pair_labels)
        keep_idx = _keep_capped(pos_idx, neg_idx, max_pairs - len(pos_idx))
    return [edges[i] for i in keep_idx], [pair_labels[i] for i in keep_idx]


# ---------------------------------------------------------------------------
# two-head prototype relation classifier: one shared pair encoder, trained on every
# candidate pair, with separate prototypes for group "a" and group "b" relations
# ---------------------------------------------------------------------------
class TwoHeadPrototypeRelationClassifier(nn.Module):
    def __init__(self, hidden_dim, proto_dim=128,
                 group_a_relations: list[str] | None = None, group_b_relations: list[str] | None = None,
                 num_entity_types=NUM_ENTITY_TYPES, type_embed_dim=TYPE_EMBED_DIM,
                 dropout=0.1, loss_fn="ce",
                 apl_alpha=1.0, apl_beta=1.0, apl_gamma=0.5,
                 pos_weight: float | dict = 1.0, temperature: float = 10.0):
        super().__init__()
        self.loss_fn   = loss_fn
        self.apl_alpha = apl_alpha
        self.apl_beta  = apl_beta
        self.apl_gamma = apl_gamma

        self.rel2id = {
            "a": {r: i for i, r in enumerate(group_a_relations)},
            "b": {r: i for i, r in enumerate(group_b_relations)},
        }
        self.id2rel = {group: {i: r for r, i in rel2id.items()} for group, rel2id in self.rel2id.items()}

        def build_class_weight(rel2id):
            cw = torch.ones(len(rel2id))
            if isinstance(pos_weight, dict):
                for rel_name, w in pos_weight.items():
                    if rel_name in rel2id:
                        cw[rel2id[rel_name]] = w
            else:
                cw.fill_(pos_weight)
            cw[rel2id["no_relation"]] = 1.0
            return cw
        self.register_buffer("class_weight_a", build_class_weight(self.rel2id["a"]))
        self.register_buffer("class_weight_b", build_class_weight(self.rel2id["b"]))

        self.type_embedding = nn.Embedding(num_entity_types, type_embed_dim)
        self.dropout = nn.Dropout(dropout)
        in_dim = hidden_dim * 3 + 2 * type_embed_dim  # head, tail, between context, two type embeddings
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, proto_dim),
            nn.ReLU(),
            nn.LayerNorm(proto_dim),
            nn.Dropout(dropout),
        )
        self.prototypes_a = nn.Parameter(torch.randn(len(group_a_relations), proto_dim) * 0.02)
        self.prototypes_b = nn.Parameter(torch.randn(len(group_b_relations), proto_dim) * 0.02)
        self.temperature = min(float(temperature), 50.0)

    def classify(self, group, head_vecs, tail_vecs, head_type_ids, tail_type_ids, between_vecs):
        parts = [head_vecs, tail_vecs, between_vecs,
                 self.type_embedding(head_type_ids), self.type_embedding(tail_type_ids)]
        z = F.normalize(self.encoder(self.dropout(torch.cat(parts, dim=-1))), dim=-1)
        protos = F.normalize(getattr(self, f"prototypes_{group}"), dim=-1)
        return self.temperature * z @ protos.t()

    # pairs: list[(head_idx, tail_idx)] into node_vecs
    def score_pairs(self, group, node_vecs, pairs, entity_type_ids, between_vecs):
        head_idx = torch.tensor([h for h, _t in pairs], device=node_vecs.device, dtype=torch.long)
        tail_idx = torch.tensor([t for _h, t in pairs], device=node_vecs.device, dtype=torch.long)
        return self.classify(group, node_vecs[head_idx], node_vecs[tail_idx],
                             entity_type_ids[head_idx], entity_type_ids[tail_idx], between_vecs)

    def loss(self, group, logits, pair_labels):
        device_type = "cuda" if logits.is_cuda else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):
            labels = torch.tensor(pair_labels, device=logits.device, dtype=torch.long)
            logits = logits.float()
            class_weight = getattr(self, f"class_weight_{group}").to(logits.device)
            if self.loss_fn == "apl":
                return _nfl_rce_loss(logits, labels, self.apl_alpha, self.apl_beta, self.apl_gamma,
                                      weights=class_weight[labels])
            return nn.CrossEntropyLoss(weight=class_weight)(logits, labels)

    # a relation type beats no_relation only if its probability reaches its threshold
    # (unlisted types: 0.5); without thresholds, plain argmax
    def predict(self, group, logits, thresholds=None):
        rel2id, id2rel = self.rel2id[group], self.id2rel[group]
        probs = torch.softmax(logits.float(), dim=-1)
        if thresholds is None:
            conf, pred_id = probs.max(dim=-1)
            return [(id2rel[i], c) for i, c in zip(pred_id.tolist(), conf.tolist())]

        no_rel_idx = rel2id["no_relation"]
        thr = torch.full((probs.shape[-1],), 0.5, device=probs.device)
        for rel_name, t in thresholds.items():
            if rel_name in rel2id:
                thr[rel2id[rel_name]] = t
        passes = probs >= thr.unsqueeze(0)
        passes[:, no_rel_idx] = False
        masked = torch.where(passes, probs, torch.full_like(probs, -1.0))
        conf, pred_id = masked.max(dim=-1)
        none_passed = ~passes.any(dim=-1)
        pred_id = torch.where(none_passed, torch.full_like(pred_id, no_rel_idx), pred_id)
        conf = torch.where(none_passed, probs[:, no_rel_idx], conf)
        return [(id2rel[i], c) for i, c in zip(pred_id.tolist(), conf.tolist())]


# ---------------------------------------------------------------------------
# self-test: the training loss must decrease on random data
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    torch.manual_seed(0)
    hidden, n_pairs = 16, 40
    head = torch.randn(n_pairs, hidden)
    tail = torch.randn(n_pairs, hidden)
    between = torch.randn(n_pairs, hidden)
    htype = torch.randint(0, NUM_ENTITY_TYPES, (n_pairs,))
    ttype = torch.randint(0, NUM_ENTITY_TYPES, (n_pairs,))

    two_head = TwoHeadPrototypeRelationClassifier(
        hidden_dim=hidden, proto_dim=8, dropout=0.0,
        group_a_relations=CONTACT_RELATIONS, group_b_relations=ATTRIBUTE_RELATIONS,
    )
    labels_a = torch.randint(0, len(CONTACT_RELATIONS), (n_pairs,)).tolist()
    labels_b = torch.randint(0, len(ATTRIBUTE_RELATIONS), (n_pairs,)).tolist()
    opt = torch.optim.Adam(two_head.parameters(), lr=0.05)
    first_loss = None
    for step in range(200):
        opt.zero_grad()
        logits_a = two_head.classify("a", head, tail, htype, ttype, between)
        logits_b = two_head.classify("b", head, tail, htype, ttype, between)
        loss = two_head.loss("a", logits_a, labels_a) + two_head.loss("b", logits_b, labels_b)
        loss.backward()
        opt.step()
        if step == 0:
            first_loss = loss.item()
    assert loss.item() < first_loss, f"two-head loss did not decrease: {first_loss:.4f} -> {loss.item():.4f}"
    print(f"OK (two-head, shared encoder): loss {first_loss:.4f} -> {loss.item():.4f}")
