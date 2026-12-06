"""LoRA fine-tune of a persona clone with Unsloth. Runs inside the separate clone environment, never in nightage's own.

    python -I train.py PERSONA_DIR [--model unsloth/Qwen3-1.7B] [--epochs 2]

PERSONA_DIR holds train.jsonl / val.jsonl from `persona.export_sft`. Only the person's reply (the last assistant
message) counts for the loss. Writes PERSONA_DIR/lora-adapter. Prints `PROGRESS:<0..1>` lines for the caller.
"""
from unsloth import FastLanguageModel, is_bfloat16_supported  # noqa: I001 - unsloth must be imported first

import argparse
import json
from pathlib import Path

from datasets import Dataset
from transformers import DataCollatorForSeq2Seq, Trainer, TrainerCallback, TrainingArguments

MAX_LEN = 1024


def load(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def encode(tok, msgs: list[dict]) -> dict | None:
    # the adapter should learn the person, so the long persona card is replaced by its first line
    msgs = [{"role": "system", "content": msgs[0]["content"].split("\n", 1)[0]}] + msgs[1:]
    prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True, enable_thinking=False)
    full = prompt + msgs[-1]["content"] + "<|im_end|>\n"
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    f = tok(full, add_special_tokens=False)["input_ids"]
    if len(f) > MAX_LEN:                       # drop an over-long sample instead of cutting the reply
        return None
    return {"input_ids": f, "attention_mask": [1] * len(f), "labels": [-100] * len(p) + f[len(p):]}


class Progress(TrainerCallback):
    def on_step_end(self, args, state, control, **kw):
        print(f"PROGRESS:{state.global_step / max(1, state.max_steps):.3f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("data_dir", type=Path)
    ap.add_argument("--model", default="unsloth/Qwen3-1.7B")
    ap.add_argument("--epochs", type=float, default=2.0)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    a = ap.parse_args()

    model, tok = FastLanguageModel.from_pretrained(a.model, max_seq_length=MAX_LEN, load_in_4bit=True)
    model = FastLanguageModel.get_peft_model(
        model, r=a.rank, lora_alpha=a.rank * 2, lora_dropout=0, use_gradient_checkpointing="unsloth",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"])
    enc = lambda rows: Dataset.from_list([e for r in rows if (e := encode(tok, r["messages"]))])  # noqa: E731
    train, val = enc(load(a.data_dir / "train.jsonl")), enc(load(a.data_dir / "val.jsonl"))
    print(f"train {len(train)}  val {len(val)}", flush=True)
    bf16 = is_bfloat16_supported()
    args = TrainingArguments(
        output_dir=str(a.data_dir / "ckpt"), num_train_epochs=a.epochs, learning_rate=a.lr, lr_scheduler_type="cosine",
        warmup_steps=0.05, per_device_train_batch_size=2, gradient_accumulation_steps=8, per_device_eval_batch_size=2,
        bf16=bf16, fp16=not bf16, logging_steps=10, eval_strategy="epoch" if len(val) else "no", save_strategy="no",
        report_to=[], optim="adamw_8bit")
    tr = Trainer(model=model, args=args, train_dataset=train, eval_dataset=val if len(val) else None,
                 data_collator=DataCollatorForSeq2Seq(tok, padding=True, label_pad_token_id=-100), callbacks=[Progress()])
    tr.train()
    if len(val):
        print("val", tr.evaluate(), flush=True)
    out = a.data_dir / "lora-adapter"
    model.save_pretrained(out)
    tok.save_pretrained(out)
    (out / "base_model.txt").write_text(a.model, encoding="utf-8")
    print(f"DONE:{a.data_dir}", flush=True)


if __name__ == "__main__":
    main()
