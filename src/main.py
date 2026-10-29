import re
import time
import torch
import json
import os
import random
import argparse

# avoid the open-file-descriptor limit of torch.multiprocessing
if hasattr(torch.multiprocessing, "set_sharing_strategy"):
    torch.multiprocessing.set_sharing_strategy("file_system")

from gliner import GLiNER
from transformers import AutoTokenizer
from ontology import ENTITY_TYPES, RELATION_TYPES
from preprocessing import load_messages, build_gliner_train_data

from preprocessing_mtl import make_dataloader, LABEL2ID, NUM_NER_LABELS
from mtl_model import MultiTaskModel
from relation_model import RELATION_CLASS_WEIGHTS, RELATION_THRESHOLDS, _neg_sample_rng


# ---------------------------------------------------------------------------
# settings shared by all experiments in the paper
# ---------------------------------------------------------------------------

BACKBONE = "FacebookAI/roberta-base"
MAX_LENGTH = 512
INFERENCE_BATCH_SIZE = 8

GLINER_MODEL = "knowledgator/gliner-relex-large-v0.5"
GLINER_THRESHOLD = 0.3
GLINER_RELATION_THRESHOLD = 0.3


# ---------------------------------------------------------------------------
# command-line options: what the experiments vary
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="MTL_Model", choices=["MTL_Model", "Gliner"],
                        help="MTL_Model = OSITWATCH-TG, Gliner = GLiNER-RE baseline.")
    parser.add_argument("--data", default="input_data/input_messages.json",
                        help="Training data: JSON with a labeled_data list.")
    parser.add_argument("--gt", default="groundtruth/groundtruth_messages.json",
                        help="Test set to predict.")
    parser.add_argument("--output", default="outputs_json/predictions.json",
                        help="Predictions JSON.")
    parser.add_argument("--model-path", default=None,
                        help="OSITWATCH-TG checkpoint or fine-tuned GLiNER-RE directory; loaded if it exists, "
                             "otherwise trained and saved there. Defaults to fine_tuned_models/ositwatch.pt "
                             "or fine_tuned_models/gliner_relex.")
    parser.add_argument("--train_gliner", action="store_true", default=False,
                        help="Fine-tune GLiNER-RE on --data; without it GLiNER-RE runs zero-shot.")
    parser.add_argument("--loss-fn", default="apl", choices=["crf", "apl"],
                        help="apl = CRF NLL + 0.5 APL for NER and APL for the other heads; "
                             "crf = CRF NLL for NER and cross-entropy for the other heads (default: apl).")
    parser.add_argument("--use-relevance", action=argparse.BooleanOptionalAction, default=True,
                        help="Train and run the relevance head (default: True). Without it every "
                             "message is reported relevant.")
    parser.add_argument("--include-irrelevant", action="store_true", default=False,
                        help="Keep irrelevant messages of --gt; needed to evaluate the relevance head.")
    parser.add_argument("--seed", type=int, default=42,
                        help="Training seed.")
    return parser.parse_args()


# ---------------------------------------------------------------------------
# OSITWATCH-TG
# ---------------------------------------------------------------------------

def run_mtl(args, groundtruth, t_total):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_path = args.model_path or "fine_tuned_models/ositwatch.pt"

    if os.path.exists(model_path):
        print(f"Found saved model at {model_path}, loading ...")
        model = MultiTaskModel.load_model(model_path, device=device)
        print("Model loaded.\n")
    else:
        print("No saved model found, training from scratch ...")
        loader = make_dataloader(args.data, tokenizer_name=BACKBONE, batch_size=1, max_length=MAX_LENGTH)
        model = MultiTaskModel(
            transformer_model_name=BACKBONE,
            num_ner_labels=NUM_NER_LABELS,
            label_classes=LABEL2ID,
            device=device,
            loss_fn=args.loss_fn,
            relation_pos_weight=RELATION_CLASS_WEIGHTS,
            use_relevance=args.use_relevance,
        ).to(device)
        model.train_model(
            loader,
            epochs=20,
            relation_epochs=20,
            grad_accum_steps=8,
            checkpoint_path=model_path,
            batch_size_stage1=8,
        )
        model.save_model(model_path)

    print("Running MTL inference ...")
    tokenizer = AutoTokenizer.from_pretrained(BACKBONE)
    id2label = {v: k for k, v in model.label_classes.items()}
    t_inf = time.time()
    predictions = model.predict_mtl(groundtruth, tokenizer, id2label=id2label,
                                    max_length=MAX_LENGTH, batch_size=INFERENCE_BATCH_SIZE,
                                    relation_thresholds=RELATION_THRESHOLDS)
    inference_time = time.time() - t_inf

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    mtl_cfg = getattr(model, "_train_config", {})
    output_data = {
        "config": {
            "model":            "OSITWATCH-TG",
            "backbone":         BACKBONE,
            "model_path":       model_path,
            "loss_fn":          args.loss_fn,
            "epochs":           mtl_cfg.get("epochs"),
            "batch_size":       mtl_cfg.get("batch_size"),
            "lr_backbone":      mtl_cfg.get("lr_backbone"),
            "lr_head":          mtl_cfg.get("lr_head"),
            "grad_accum_steps": mtl_cfg.get("grad_accum_steps"),
            "patience":         mtl_cfg.get("patience"),
            "training_data":    args.data,
        },
        "predictions": predictions,
    }
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    print(f"Predictions saved -> {args.output}")
    print(f"  Inference time : {inference_time:.1f}s")
    print(f"  Total run time : {time.time() - t_total:.1f}s")


# ---------------------------------------------------------------------------
# GLiNER-RE baseline
# training docs: https://docs.knowledgator.com/docs/frameworks/gliner/training/
# ---------------------------------------------------------------------------

def run_gliner(args, groundtruth, t_total):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    gliner_output_dir = args.model_path or "fine_tuned_models/gliner_relex"
    already_finetuned = os.path.exists(os.path.join(gliner_output_dir, "gliner_config.json"))

    if args.train_gliner and already_finetuned:
        print(f"Found existing fine-tuned GLiNER at {gliner_output_dir}, loading it instead of retraining ...")
        model = GLiNER.from_pretrained(gliner_output_dir).to(device)
    else:
        print(f"Loading {GLINER_MODEL} (device={device}) ...")
        model = GLiNER.from_pretrained(GLINER_MODEL).to(device)
    print("Model ready.\n")

    if args.train_gliner and not already_finetuned:
        print("Training GLiNER on the training data ...")
        gliner_data = build_gliner_train_data(load_messages(args.data))

        random.Random(42).shuffle(gliner_data)
        n_eval = max(1, int(0.1 * len(gliner_data)))  # 90/10 train/validation split
        train_dataset, eval_dataset = gliner_data[n_eval:], gliner_data[:n_eval]

        trainer = model.train_model(
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            output_dir=gliner_output_dir,
            max_steps=10000,
            per_device_train_batch_size=4,
            learning_rate=1e-5,
            others_lr=5e-5,
            bf16=True,
            optim="adamw_bnb_8bit",
            seed=args.seed,
        )

        trainer.save_model(gliner_output_dir)
        print(f"Fine-tuned GLiNER saved -> {gliner_output_dir}\n")

    print(f"Running NER + RE inference for {GLINER_MODEL} ...")
    # same author convention as the training data: messages without a handle get author:<id>
    texts_with_msgs = []
    for msg in groundtruth:
        text = msg["message"]
        if not re.search(r'@\w+', text):
            text = f"author:{msg['message_id']} {text}"
        texts_with_msgs.append((text, msg))

    texts_with_msgs.sort(key=lambda tm: len(tm[0]))  # similar lengths per batch
    texts, sorted_msgs = map(list, zip(*texts_with_msgs))

    t_inf = time.time()
    all_ents, all_rels = model.inference(
        texts,
        labels=ENTITY_TYPES,
        relations=RELATION_TYPES,
        threshold=GLINER_THRESHOLD,
        relation_threshold=GLINER_RELATION_THRESHOLD,
        return_relations=True,
        flat_ner=True,
        batch_size=INFERENCE_BATCH_SIZE,
    )
    inference_time = time.time() - t_inf

    all_results = [
        {"message_id": msg["message_id"], "entities": ents, "relations": rels}
        for msg, ents, rels in zip(sorted_msgs, all_ents, all_rels)
    ]

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as f:
        json.dump({
            "config": {
                "model":              GLINER_MODEL,
                "fine_tuned":         args.train_gliner,
                "threshold":          GLINER_THRESHOLD,
                "relation_threshold": GLINER_RELATION_THRESHOLD,
            },
            "predictions": all_results,
        }, f, indent=2, ensure_ascii=False)
    print(f"Raw output saved -> {args.output}")
    print(f"  Inference time : {inference_time:.1f}s")
    print(f"  Total run time : {time.time() - t_total:.1f}s")


def main():
    args = parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    _neg_sample_rng.seed(args.seed)

    t_total = time.time()

    print("Loading data ...")
    groundtruth = load_messages(args.gt, include_irrelevant=args.include_irrelevant)
    scope = "messages (relevant + irrelevant)" if args.include_irrelevant else "relevant messages"
    print(f"  {len(groundtruth)} {scope} loaded.\n")

    if args.model == "MTL_Model":
        run_mtl(args, groundtruth, t_total)
    else:
        run_gliner(args, groundtruth, t_total)


if __name__ == "__main__":
    main()
