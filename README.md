# OSITWATCH-TG: Towards CTI Knowledge Graphs from Telegram Cybercrime Market Communities

This folder holds the code behind the experiments in the OSITWATCH-TG paper. It trains and runs two systems on Telegram messages about cybercrime trading:

- **OSITWATCH-TG**: a multi-task model that predicts message relevance, entities (13 types) and relations (`offers`, `requests`, `targets`, `has`).
- **GLiNER-RE**: the `knowledgator/gliner-relex-large-v0.5` baseline, zero-shot or fine-tuned

It also scores both systems against a labelled test set.

## Contents

| Path | Purpose |
|---|---|
| `src/main.py` | Trains a model if needed, then predicts on a test set |
| `src/evaluation.py` | Scores a prediction file against the test set |
| `src/mtl_model.py` | OSITWATCH-TG: backbones, NER and relevance heads, training loop, inference |
| `src/relation_model.py` | Relation labels, candidate pairs, prototype relation classifier |
| `src/ner_bilstm_crf.py` | NER head (BiLSTM + CRF) |
| `src/transformer_model.py` | Transformer backbone wrapper |
| `src/preprocessing.py`, `src/preprocessing_mtl.py` | Text normalization, data loading, tokenization windows |
| `src/ontology.py` | Entity and relation types, with the descriptions given to GLiNER-RE |
| `input_data/` | Training data |
| `groundtruth/` | Test sets |
| `fine_tuned_models/` | Trained checkpoints |
| `outputs_json/` | Prediction files |
| `evaluation_results/` | Metric CSVs |

The data folders are empty in this repository. If you wish to have access to the dataset, send a mail to s.wulz@tue.nl

## Setup

Python 3.10 or newer. Install the requirements and make sure to use a GPU.

## Data format

Training data and test sets use the same JSON format: a `labeled_data` list with one record per message.

```json
{
  "labeled_data": [
    {
      "message_id": 1001,
      "message": "Selling Netflix premium accounts, $25. DM @example_seller",
      "relevance_state": {"is_relevant": true},
      "state": {
        "nodes": [
          {"node_id": "c1", "node_type": "Contact", "label": "@example_seller"},
          {"node_id": "n1", "node_type": "Asset",   "label": "Netflix premium accounts"},
          {"node_id": "n2", "node_type": "Price",   "label": "$25"}
        ],
        "edges": [
          {"source": "c1", "target": "n1", "predicate": "offers"},
          {"source": "n1", "target": "n2", "predicate": "has"}
        ]
      }
    }
  ]
}
```

- `label` is the entity text exactly as it appears in `message`. Training matches it back to character positions.
- Irrelevant messages have `"is_relevant": false` and no nodes or edges. They train the relevance head.
- Each relevant message has one `Contact` which is equivalent to `ThreatActor`: the poster.
- **Messages without a contact handle:** append ` @author:<message_id>` to the message and label the Contact `author:<message_id>`. Both models then always find the poster in the text. Example: `"Fresh EU logs, 2$ each @author:1002"`.

## OSITWATCH-TG

`main.py` checks `--model-path` first. If a checkpoint exists there, it loads it and only predicts. Otherwise it trains on `--data`, saves the checkpoint to `--model-path`, and then predicts on `--gt`.

### Model checkpoint

Download the trained model (`ositwatch.pt`, 1 GB) from the [v1.0 release](https://github.com/Security-Cluster-TU-Eindhoven/ositwatch-tg/releases/tag/v1.0) and place it in `fine_tuned_models/`

### Training

```bash
python src/main.py \
    --data input_data/training_data.json \
    --gt groundtruth/test_set.json --include-irrelevant \
    --model-path fine_tuned_models/ositwatch.pt \
    --output outputs_json/ositwatch.json
```

Training runs in two stages, each for at most 20 epochs with early stopping:
1. Encoder, NER head and relevance head.
2. A second encoder and the relation classifier, trained on gold entity pairs.

The validation split is a fixed random 10% of `--data`. An interrupted run resumes from its last epoch when you start the same command again.

Options for the paper's variants:

| Option | Effect |
|---|---|
| `--seed 43` | Training seed (paper: 42 to 46) |
| `--no-use-relevance` | No relevance head |
| `--loss-fn crf` | CRF loss for NER and cross-entropy for the other heads, instead of APL (loss comparison) |

### Inference

Point `--model-path` at an existing checkpoint:

```bash
python src/main.py \
    --gt groundtruth/test_set.json --include-irrelevant \
    --model-path fine_tuned_models/ositwatch.pt \
    --output outputs_json/ositwatch.json
```

Without `--include-irrelevant`, `main.py` predicts only on messages marked relevant in `--gt`.

## GLiNER-RE

The entity and relation thresholds are both 0.3. GLiNER-RE gets each entity and relation type together with its description from `src/ontology.py`.

### Zero-shot

```bash
python src/main.py --model Gliner \
    --gt groundtruth/test_set.json \
    --output outputs_json/gliner_zero_shot.json
```

### Fine-tuning

```bash
python src/main.py --model Gliner --train_gliner \
    --data input_data/training_data.json \
    --gt groundtruth/test_set.json \
    --model-path fine_tuned_models/gliner_relex \
    --output outputs_json/gliner_fine_tuned.json
```

Fine-tuning runs 10,000 steps (batch 4, learning rate 1e-5 for the encoder and 5e-5 for the other layers) on a 90/10 split of `--data`. The model is saved to `--model-path`, then used to predict on `--gt`.

### Inference with a fine-tuned model

Rerun the fine-tuning command. If `--model-path` already holds a fine-tuned model, `main.py` loads it and skips training. Keep using `--train_gliner` to run the fine-tuned GLiNER-RE model.

## Evaluation

```bash
python src/evaluation.py --model mtl \
    --gt groundtruth/test_set.json \
    --pred outputs_json/ositwatch.json \
    --out evaluation_results/ositwatch.csv

python src/evaluation.py --model gliner \
    --gt groundtruth/test_set.json \
    --pred outputs_json/gliner_fine_tuned.json \
    --out evaluation_results/gliner_fine_tuned.csv
```

`--model` selects the prediction format. `--relevant-only` restricts scoring to messages marked relevant in `--gt`.

The script prints a table and writes the same numbers to the CSV:

| Metric | A prediction counts as correct if |
|---|---|
| `relevance` | the relevance label matches. Needs predictions made with `--include-irrelevant` |
| `entity_span` | its text overlaps a gold entity (one contains the other, case-insensitive) |
| `entity_span_exact` | its text equals a gold entity's text |
| `entity_typed` | it overlaps a gold entity of the same type |
| `relation_span` | head and tail overlap those of a gold relation |
| `relation_typed` | head, tail and relation type match a gold relation |
| `per_class:<type>` | as `entity_typed`, for one entity type |
| `per_class_relation:<type>` | as `relation_typed`, for one relation type |

## Output format

OSITWATCH-TG predictions:

```json
{
  "config": {"model": "OSITWATCH-TG", "model_path": "...", "loss_fn": "apl", "training_data": "..."},
  "predictions": [
    {
      "message_id": 1001,
      "message": "Selling Netflix premium accounts, $25. DM @example_seller",
      "is_relevant": true,
      "entities": [
        {"text": "Netflix premium accounts", "type": "Asset", "start": 8, "end": 32},
        {"text": "$25", "type": "Price", "start": 41, "end": 44},
        {"text": "@example_seller", "type": "Contact", "start": 49, "end": 64}
      ],
      "relations": [
        {"head": "@example_seller", "tail": "Netflix premium accounts", "relation": "offers", "confidence": 0.97},
        {"head": "Netflix premium accounts", "tail": "$25", "relation": "has", "confidence": 0.88}
      ]
    }
  ]
}
```

`message` is the normalized text: HTML entities decoded, Unicode normalized (NFKC), repeated emoji collapsed. `start` and `end` are character offsets.

GLiNER-RE predictions keep GLiNER's own entity and relation format. `evaluation.py --model gliner` reads it directly.

## Ontology

| Entity type | Meaning |
|---|---|
| `Tool` | Autonomous software or script (stealers, bots, exploit kits, checkers, crypters, SMS panels) |
| `Service` | Human-operated service (hacking for hire, document editing) |
| `Data` | Traded records and credentials (logs, dumps, cookies, fullz, identity documents) |
| `Asset` | Ready-to-use item you can log into or deploy (accounts, servers, devices, panels) |
| `Feature` | Advertised property or capability of a Tool, Service, Data or Asset |
| `TargetedService` | Named platform or brand attacked |
| `DigitalInfrastructure` | Attack-supporting infrastructure (botnets, bulletproof hosting, proxies, SMTP relays) |
| `Campaign` | Coordinated attack or abuse campaign |
| `Location` | Country, city or region |
| `Vulnerability` | Software or configuration weakness (CVE, misconfiguration) |
| `Quantity` | Count, range or amount (not prices) |
| `Price` | Price or pricing tier |
| `ThreatActor` (Contact) | Message author: the first `@handle`, or `author:<message_id>` |

| Relation | Meaning |
|---|---|
| `offers` | Contact sells or provides the item |
| `requests` | Contact wants to buy or acquire the item |
| `targets` | Tool, Service or Campaign attacks this platform, location or vulnerability |
| `has` | Entity includes or features this property, price, quantity or sub-entity |
