"""LoRA fine-tune of GLM-OCR as a table recognizer as well: on the corrected HTML tables of the table annotator
("Table Recognition:", the grid read) and, mixed in, on the plain-text pairs the current checkpoint was trained on
(the pipeline's TABLE_OCR_PROMPT), so the plain transcription the pipeline relies on is kept.

Data: a directory built by build_table_dataset.py (table/train/*.png + .html, text/train/*.png + .txt). The held-out
halves are used for the evaluation loss after every epoch (and by evaluate.py afterwards).

Same recipe as the checkpoint in use (HisTableFinder's GLM/finetune_glm_ocr.py, runs/finetune-glm-ocr-189): LoRA on
the language decoder's projections, batch size 1 with gradient accumulation (the processor gives every image its
own patch grid), loss on the answer only, the eos token appended to the answer so the model learns to stop.

Memory: the tallest table crops are ~9k tokens (image + HTML). Stop the GLM-OCR vLLM server first (it holds ~12 GB).

By default this script only PRINTS the command that would start training. Nothing is trained until you add --run.

Usage:
    uv run python -m src.utils.glm_training.finetune_glm_ocr --data datasets/glm_ocr_tables
    uv run python -m src.utils.glm_training.finetune_glm_ocr --data datasets/glm_ocr_tables --save-merged --run
"""

from __future__ import annotations

import argparse
import shlex
import sys
from pathlib import Path
from typing import Any

from src.processors.record_processor.pipeline.tables.grid_read import GRID_OCR_PROMPT

BASE_MODEL = "zai-org/GLM-OCR"
TEXT_PROMPT = "Transcribe all text in this table image, preserving line breaks between rows."  # table_pipeline.TABLE_OCR_PROMPT
DEFAULT_OUTPUT = Path("runs/glm-ocr-tables")
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg")


def load_pairs(directory: Path, suffix: str, prompt: str) -> list[dict[str, Any]]:
    """ [{"image": path, "text": target, "prompt": prompt}] for every image in DIRECTORY with a SUFFIX sibling. """

    samples = []
    for image in sorted(p for p in directory.glob("*") if p.suffix.lower() in IMAGE_EXTENSIONS):
        target = image.with_suffix(suffix)
        if target.exists():
            samples.append({"image": image, "text": target.read_text(encoding="utf-8").strip(), "prompt": prompt})
    return samples


def load_split(data: Path, split: str, table_repeat: int = 1) -> tuple[list[dict[str, Any]], int, int]:
    tables = load_pairs(data / "table" / split, ".html", GRID_OCR_PROMPT)
    texts = load_pairs(data / "text" / split, ".txt", TEXT_PROMPT)
    return tables * table_repeat + texts, len(tables), len(texts)


class Collator:
    """ One sample into GLM-OCR's inputs, labels masked up to the end of the prompt (see the module docstring). """

    def __init__(self, processor, max_length: int | None = None):
        self.processor = processor
        self.eos = processor.tokenizer.eos_token
        self.max_length = max_length

    def __call__(self, features: list[dict[str, Any]]):
        from PIL import Image

        if len(features) != 1:
            raise ValueError("batch size 1 only, use --grad-accum")
        sample = features[0]
        image = Image.open(sample["image"]).convert("RGB")
        user = {"role": "user", "content": [{"type": "image", "image": image}, {"type": "text", "text": sample["prompt"]}]}
        prompt_len = self.processor.apply_chat_template(
            [user], tokenize=True, add_generation_prompt=True, return_dict=True, return_tensors="pt")["input_ids"].shape[1]
        inputs = self.processor.apply_chat_template(
            [user, {"role": "assistant", "content": sample["text"] + self.eos}],
            tokenize=True, add_generation_prompt=False, return_dict=True, return_tensors="pt")
        labels = inputs["input_ids"].clone()
        labels[:, :prompt_len] = -100
        if self.max_length and labels.shape[1] > self.max_length:
            print(f"WARNING: {sample['image'].name} is {labels.shape[1]} tokens, over --max-length {self.max_length}")
        inputs["labels"] = labels
        return inputs


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", type=Path, required=True, help="Dataset of build_table_dataset.py")
    parser.add_argument("--base-model", default=BASE_MODEL, help="(default: %(default)s)")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT, help="(default: %(default)s)")
    parser.add_argument("--table-repeat", type=int, default=2,
                        help="Times every table is in an epoch: the tables are the new task and the fewer samples (default: %(default)s)")
    parser.add_argument("--epochs", type=float, default=8, help="(default: %(default)s)")
    parser.add_argument("--lr", type=float, default=2e-4, help="(default: %(default)s)")
    parser.add_argument("--grad-accum", type=int, default=8, help="Effective batch size (default: %(default)s)")
    parser.add_argument("--warmup-steps", type=int, default=10, help="(default: %(default)s)")
    parser.add_argument("--weight-decay", type=float, default=0.001, help="(default: %(default)s)")
    parser.add_argument("--lora-r", type=int, default=16, help="(default: %(default)s)")
    parser.add_argument("--lora-alpha", type=int, default=16, help="(default: %(default)s)")
    parser.add_argument("--lora-dropout", type=float, default=0.0, help="(default: %(default)s)")
    parser.add_argument("--max-length", type=int, default=10240, help="Warn about longer samples (default: %(default)s)")
    parser.add_argument("--no-eval", action="store_true", help="Skip the held-out loss after every epoch")
    parser.add_argument("--seed", type=int, default=3407)
    parser.add_argument("--save-merged", action="store_true", help="Also save the merged checkpoint (for vLLM)")
    parser.add_argument("--run", action="store_true", help="Actually train (without it the command is only printed)")
    return parser.parse_args()


def train(args: argparse.Namespace) -> None:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoProcessor, GlmOcrForConditionalGeneration, Trainer, TrainingArguments

    train_set, n_tables, n_texts = load_split(args.data, "train", args.table_repeat)
    eval_set, n_eval_tables, n_eval_texts = load_split(args.data, "held_out")
    if not n_tables:
        raise SystemExit(f"No tables under {args.data}/table/train")
    print(f"train: {n_tables} tables (x{args.table_repeat}) + {n_texts} plain-text pairs = {len(train_set)}; "
          f"held out: {n_eval_tables} tables + {n_eval_texts} plain-text pairs")

    bf16 = torch.cuda.is_bf16_supported()
    processor = AutoProcessor.from_pretrained(args.base_model)
    model = GlmOcrForConditionalGeneration.from_pretrained(
        args.base_model, dtype=torch.bfloat16 if bf16 else torch.float16).cuda()
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, bias="none", task_type="CAUSAL_LM",
        # the language decoder only: the vision encoder has its own fused qkv/gate_up_proj names
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    model.print_trainable_parameters()

    evaluate = not args.no_eval and bool(eval_set)
    trainer = Trainer(
        model=model,
        data_collator=Collator(processor, args.max_length),
        train_dataset=train_set,
        eval_dataset=eval_set if evaluate else None,
        args=TrainingArguments(
            output_dir=str(args.output_dir),
            per_device_train_batch_size=1, per_device_eval_batch_size=1,
            gradient_accumulation_steps=args.grad_accum,
            num_train_epochs=args.epochs, warmup_steps=args.warmup_steps,
            learning_rate=args.lr, lr_scheduler_type="linear", weight_decay=args.weight_decay, optim="adamw_torch",
            logging_steps=1, seed=args.seed, bf16=bf16, fp16=not bf16,
            eval_strategy="epoch" if evaluate else "no", save_strategy="epoch", save_total_limit=2,
            report_to="none", remove_unused_columns=False, gradient_checkpointing=True,
        ),
    )
    trainer.train()

    lora_dir = args.output_dir / "lora"
    model.save_pretrained(str(lora_dir))
    processor.save_pretrained(str(lora_dir))
    print(f"Saved the LoRA adapter to {lora_dir}")
    if args.save_merged:
        merged_dir = args.output_dir / "merged"
        model.merge_and_unload().save_pretrained(str(merged_dir))
        processor.save_pretrained(str(merged_dir))
        print(f"Saved the merged checkpoint to {merged_dir}")


def main() -> None:
    args = parse_args()
    if not args.run:
        print("Training command (add --run to start it; stop the GLM-OCR vLLM server first):\n")
        print("uv run python -m src.utils.glm_training.finetune_glm_ocr " + shlex.join(sys.argv[1:] + ["--run"]))
        return
    train(args)


if __name__ == "__main__":
    main()
