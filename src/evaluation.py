import csv
import json
import os
import argparse
from collections import defaultdict

from relation_model import RELATIONS

_VALID_PREDICATES = set(RELATIONS) - {"no_relation"}


# ---------------------------------------------------------------------------
# text overlap
# ---------------------------------------------------------------------------

def normalize_span(text: str) -> str:
    return text.lower().strip().lstrip("@")


# lenient match: either normalized string is a substring of the other
def overlaps(string_a: str, string_b: str) -> bool:
    string_a_1, string_b_1 = normalize_span(string_a), normalize_span(string_b)
    if not string_a_1 or not string_b_1:
        return False
    return string_a_1 in string_b_1 or string_b_1 in string_a_1


def exact_match(string_a: str, string_b: str) -> bool:
    string_a_1, string_b_1 = normalize_span(string_a), normalize_span(string_b)
    return bool(string_a_1) and string_a_1 == string_b_1


# "Tool: description..." -> "Tool"
def shorten_label_name(label: str) -> str:
    return label.split(":")[0].strip()


# ---------------------------------------------------------------------------
# entities and relations from ground truth and predictions
# ---------------------------------------------------------------------------

def gt_entities(state: dict) -> list[tuple[str, str]]:
    return [(n["label"], n["node_type"]) for n in state.get("nodes", [])]


# predicates outside the ontology (annotation noise) are skipped, since no model can predict them
def gt_relations(state: dict) -> list[tuple[str, str, str]]:
    nodes = {n["node_id"]: n["label"] for n in state.get("nodes", [])}
    return [
        (nodes[e["source"]], nodes[e["target"]], e["predicate"])
        for e in state.get("edges", [])
        if e["source"] in nodes and e["target"] in nodes and e["predicate"] in _VALID_PREDICATES
    ]


def gliner_pred_entities(msg_ents: list[dict]) -> list[tuple[str, str]]:
    return [
        (e["text"], shorten_label_name(e.get("type", e.get("label", ""))))
        for e in msg_ents
    ]


def gliner_pred_relations(msg_rels: list[dict]) -> list[tuple[str, str, str]]:
    return [
        (r["head"]["text"], r["tail"]["text"], shorten_label_name(r.get("relation", "")))
        for r in msg_rels
    ]


# converts MTL relations {"head": str, ...} to GLiNER's {"head": {"text": str}, ...}
def patch_mtl_predictions(pred_by_id: dict) -> dict:
    return {
        mid: {
            "entities":    item["entities"],
            "is_relevant": item.get("is_relevant"),
            "relations": [
                {"head": {"text": r["head"]}, "tail": {"text": r["tail"]},
                 "relation": r.get("relation", "")}
                for r in item.get("relations", [])
            ],
        }
        for mid, item in pred_by_id.items()
    }


# ---------------------------------------------------------------------------
# precision, recall, F1 (by hand, because of the substring matching)
# ---------------------------------------------------------------------------

def prf(tp_pred: int, tp_gt: int, n_pred: int, n_gt: int) -> tuple[float, float, float]:
    precision = tp_pred / n_pred if n_pred else 0.0
    recall    = tp_gt   / n_gt   if n_gt   else 0.0
    f1        = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return precision, recall, f1


# ---------------------------------------------------------------------------
# micro-averaged evaluation over all messages
# ---------------------------------------------------------------------------

def evaluate_messages(
    gt_messages: list[dict],
    pred_by_id:  dict,
) -> dict:
    acc = {k: [0, 0, 0, 0] for k in
           ("entity_span", "entity_span_exact", "entity_typed", "relation_span", "relation_typed")}
    per_class     = defaultdict(lambda: [0, 0, 0, 0])  # tp_pred, tp_gt, n_pred, n_gt -- entity type
    per_class_rel = defaultdict(lambda: [0, 0, 0, 0])  # tp_pred, tp_gt, n_pred, n_gt -- relation predicate
    rel_acc   = [0, 0, 0, 0]  # tp_pred, tp_gt, n_pred, n_gt for relevance

    for msg in gt_messages:
        pred = pred_by_id.get(msg["message_id"])
        if pred is None:
            continue
        raw_entities, raw_rels = pred["entities"], pred.get("relations", [])

        # ---- 0. relevance classification (only when pred has is_relevant) -------
        if pred.get("is_relevant") is not None:
            gt_rel   = bool(msg.get("relevance_state", {}).get("is_relevant", False))
            pred_rel = bool(pred["is_relevant"])
            if pred_rel:
                rel_acc[2] += 1          # n_pred
                if gt_rel:
                    rel_acc[0] += 1      # tp_pred
            if gt_rel:
                rel_acc[3] += 1          # n_gt
                if pred_rel:
                    rel_acc[1] += 1      # tp_gt
        state         = msg.get("state", {})
        entities_gt   = gt_entities(state)
        rels_gt       = gt_relations(state)
        p_entities    = gliner_pred_entities(raw_entities)
        p_rels        = gliner_pred_relations(raw_rels)

        # ---- 1. f1 entity span (type-agnostic -- substring overlap) ---------------------------------
        tp_pred = sum(
            1 for p_t, _ in p_entities
            if any(overlaps(p_t, g_t) for g_t, _ in entities_gt)
        )
        tp_gt = sum(
            1 for g_t, _ in entities_gt
            if any(overlaps(p_t, g_t) for p_t, _ in p_entities)
        )
        acc["entity_span"][0] += tp_pred
        acc["entity_span"][1] += tp_gt
        acc["entity_span"][2] += len(p_entities)
        acc["entity_span"][3] += len(entities_gt)

        # ---- 1b. f1 entity span exact (type-agnostic -- exact text match) --------------
        tp_pred = sum(
            1 for p_t, _ in p_entities
            if any(exact_match(p_t, g_t) for g_t, _ in entities_gt)
        )
        tp_gt = sum(
            1 for g_t, _ in entities_gt
            if any(exact_match(p_t, g_t) for p_t, _ in p_entities)
        )
        acc["entity_span_exact"][0] += tp_pred
        acc["entity_span_exact"][1] += tp_gt
        acc["entity_span_exact"][2] += len(p_entities)
        acc["entity_span_exact"][3] += len(entities_gt)

        # ---- 2. f1 entity typed (span overlap + type match) --------------------
        tp_pred = sum(
            1 for p_t, p_y in p_entities
            if any(overlaps(p_t, g_t) and p_y == g_y for g_t, g_y in entities_gt)
        )
        tp_gt = sum(
            1 for g_t, g_y in entities_gt
            if any(overlaps(p_t, g_t) and p_y == g_y for p_t, p_y in p_entities)
        )
        acc["entity_typed"][0] += tp_pred
        acc["entity_typed"][1] += tp_gt
        acc["entity_typed"][2] += len(p_entities)
        acc["entity_typed"][3] += len(entities_gt)

        # ---- per-class type ------------
        for g_t, g_y in entities_gt:
            per_class[g_y][3] += 1
            if any(overlaps(p_t, g_t) and p_y == g_y for p_t, p_y in p_entities):
                per_class[g_y][1] += 1
        for p_t, p_y in p_entities:
            per_class[p_y][2] += 1
            if any(overlaps(p_t, g_t) and p_y == g_y for g_t, g_y in entities_gt):
                per_class[p_y][0] += 1

        # ---- 3. f1 relation span -- is the relation correct? ---------
        tp_pred = sum(
            1 for p_head, p_tail, _ in p_rels
            if any(overlaps(p_head, g_source) and overlaps(p_tail, g_tail)
                   for g_source, g_tail, _ in rels_gt)
        )
        tp_gt = sum(
            1 for g_source, g_tail, _ in rels_gt
            if any(overlaps(p_head, g_source) and overlaps(p_tail, g_tail)
                   for p_head, p_tail, _ in p_rels)
        )
        acc["relation_span"][0] += tp_pred
        acc["relation_span"][1] += tp_gt
        acc["relation_span"][2] += len(p_rels)
        acc["relation_span"][3] += len(rels_gt)

        # ---- 4. f1 relation typed -- is the relation and the type correct? ---------
        tp_pred = sum(
            1 for p_head, p_tail, p_predicate in p_rels
            if any(overlaps(p_head, g_source) and overlaps(p_tail, g_tail) and p_predicate == g_predicate
                   for g_source, g_tail, g_predicate in rels_gt)
        )
        tp_gt = sum(
            1 for g_source, g_tail, g_predicate in rels_gt
            if any(overlaps(p_head, g_source) and overlaps(p_tail, g_tail) and p_predicate == g_predicate
                   for p_head, p_tail, p_predicate in p_rels)
        )
        acc["relation_typed"][0] += tp_pred
        acc["relation_typed"][1] += tp_gt
        acc["relation_typed"][2] += len(p_rels)
        acc["relation_typed"][3] += len(rels_gt)

        # ---- per-class relation predicate ------------
        for g_source, g_tail, g_predicate in rels_gt:
            per_class_rel[g_predicate][3] += 1
            if any(overlaps(p_head, g_source) and overlaps(p_tail, g_tail) and p_predicate == g_predicate
                   for p_head, p_tail, p_predicate in p_rels):
                per_class_rel[g_predicate][1] += 1
        for p_head, p_tail, p_predicate in p_rels:
            per_class_rel[p_predicate][2] += 1
            if any(overlaps(p_head, g_source) and overlaps(p_tail, g_tail) and p_predicate == g_predicate
                   for g_source, g_tail, g_predicate in rels_gt):
                per_class_rel[p_predicate][0] += 1

    results = {}
    if rel_acc[2] > 0 or rel_acc[3] > 0:
        p, r, f = prf(*rel_acc)
        results["relevance"] = {
            "precision": round(p, 4), "recall": round(r, 4), "f1": round(f, 4),
            "tp_pred": rel_acc[0], "tp_gt": rel_acc[1],
            "n_pred":  rel_acc[2], "n_gt":  rel_acc[3],
        }
    for name, (tp_pred, tp_gt, n_pred, n_gt) in acc.items():
        p, r, f = prf(tp_pred, tp_gt, n_pred, n_gt)
        results[name] = {
            "precision": round(p, 4),
            "recall":    round(r, 4),
            "f1":        round(f, 4),
            "tp_pred":   tp_pred,
            "tp_gt":     tp_gt,
            "n_pred":    n_pred,
            "n_gt":      n_gt,
        }
    results["per_class"] = {}
    for cls, (tp_pred, tp_gt, n_pred, n_gt) in sorted(per_class.items()):
        p, r, f = prf(tp_pred, tp_gt, n_pred, n_gt)
        results["per_class"][cls] = {
            "precision": round(p, 4),
            "recall":    round(r, 4),
            "f1":        round(f, 4),
            "tp_pred":   tp_pred,
            "tp_gt":     tp_gt,
            "n_pred":    n_pred,
            "n_gt":      n_gt,
        }
    results["per_class_relation"] = {}
    for predicate, (tp_pred, tp_gt, n_pred, n_gt) in sorted(per_class_rel.items()):
        p, r, f = prf(tp_pred, tp_gt, n_pred, n_gt)
        results["per_class_relation"][predicate] = {
            "precision": round(p, 4),
            "recall":    round(r, 4),
            "f1":        round(f, 4),
            "tp_pred":   tp_pred,
            "tp_gt":     tp_gt,
            "n_pred":    n_pred,
            "n_gt":      n_gt,
        }
    return results


def print_results(results: dict):
    header = (f"{'Metric':<28}  {'Precision':>9}  {'Recall':>9}  {'F1':>9}"
              f"  {'TP_pred':>8}  {'TP_gt':>7}  {'N_pred':>7}  {'N_gt':>6}")
    sep = "-" * len(header)
    print(sep)
    print(header)
    print(sep)
    for name, m in results.items():
        if name in ("per_class", "per_class_relation"):
            continue
        print(f"{name:<28}  {m['precision']:>9.4f}  {m['recall']:>9.4f}  {m['f1']:>9.4f}"
              f"  {m['tp_pred']:>8}  {m['tp_gt']:>7}  {m['n_pred']:>7}  {m['n_gt']:>6}")
    if "per_class" in results:
        print(sep)
        print(f"{'Per-class (typed)':<28}")
        print(sep)
        for cls, m in results["per_class"].items():
            print(f"  {cls:<26}  {m['precision']:>9.4f}  {m['recall']:>9.4f}  {m['f1']:>9.4f}"
                  f"  {m['tp_pred']:>8}  {m['tp_gt']:>7}  {m['n_pred']:>7}  {m['n_gt']:>6}")
    if "per_class_relation" in results:
        print(sep)
        print(f"{'Per-relation-type':<28}")
        print(sep)
        for predicate, m in results["per_class_relation"].items():
            print(f"  {predicate:<26}  {m['precision']:>9.4f}  {m['recall']:>9.4f}  {m['f1']:>9.4f}"
                  f"  {m['tp_pred']:>8}  {m['tp_gt']:>7}  {m['n_pred']:>7}  {m['n_gt']:>6}")
    print(sep)


def save_csv(results: dict, path: str, config: dict = None):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fields = ["metric", "precision", "recall", "f1", "tp_pred", "tp_gt", "n_pred", "n_gt"]
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        if config:
            for k, v in config.items():
                writer.writerow({"metric": f"config:{k}", "precision": v,
                                 "recall": "", "f1": "", "tp_pred": "",
                                 "tp_gt": "", "n_pred": "", "n_gt": ""})
        for name, m in results.items():
            if name in ("per_class", "per_class_relation"):
                continue
            writer.writerow({"metric": name, **m})
        for cls, m in results.get("per_class", {}).items():
            writer.writerow({"metric": f"per_class:{cls}", **m})
        for predicate, m in results.get("per_class_relation", {}).items():
            writer.writerow({"metric": f"per_class_relation:{predicate}", **m})
    print(f"Results saved -> {path}")


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=["mtl", "gliner"], required=True,
                         help="Which model produced the predictions.")
    parser.add_argument("--gt",   required=True, help="Ground-truth JSON.")
    parser.add_argument("--pred", required=True, help="Predictions JSON written by main.py.")
    parser.add_argument("--out",  required=True, help="Output CSV.")
    parser.add_argument("--relevant-only", action="store_true", default=False,
                         help="Score only messages marked relevant in --gt.")
    args = parser.parse_args()

    with open(args.gt,   encoding="utf-8") as f:
        gt_data = json.load(f)
    with open(args.pred, encoding="utf-8") as f:
        pred_data = json.load(f)

    gt_messages = gt_data["labeled_data"]
    config      = pred_data.get("config") if isinstance(pred_data, dict) else None
    predictions = pred_data["predictions"] if isinstance(pred_data, dict) else pred_data
    pred_by_id  = {item["message_id"]: item for item in predictions}

    if args.model == "mtl":
        pred_by_id = patch_mtl_predictions(pred_by_id)

    if args.relevant_only:
        gt_messages = [
            m for m in gt_messages
            if m.get("relevance_state", {}).get("is_relevant", True)
        ]

    matched = sum(1 for m in gt_messages if m["message_id"] in pred_by_id)
    print(f"GT: {len(gt_messages)} messages, predictions: {len(pred_by_id)}, matched: {matched}")

    results = evaluate_messages(gt_messages, pred_by_id)
    print_results(results)
    save_csv(results, args.out, config=config)
    return results


if __name__ == "__main__":
    main()
