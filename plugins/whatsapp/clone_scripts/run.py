"""Use a trained persona clone (base model + LoRA adapter). Runs inside the separate clone environment.

    python -I run.py PERSONA_DIR            worker: prints READY, then answers JSON lines
                                            {"messages": [...], "n": 3} with {"replies": [[line, ...], ...]}
    python -I run.py PERSONA_DIR --chat     talk to the clone in the terminal (/quit, /reset)

GPU when CUDA/ROCm is there and has room, otherwise CPU (slower, but works on any machine). Nothing is ever sent:
everything the clone writes is a SIMULATION of how the person might reply.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def load(d: Path):
    adapter = d / "lora-adapter"
    base = (adapter / "base_model.txt").read_text(encoding="utf-8").strip() if (adapter / "base_model.txt").exists() \
        else "unsloth/Qwen3-1.7B"
    gpu = torch.cuda.is_available() and os.environ.get("NIGHTAGE_CLONE_DEVICE", "auto") != "cpu"
    if not gpu:
        torch.set_num_threads(max(2, (os.cpu_count() or 8) // 2))
    tok = AutoTokenizer.from_pretrained(base)
    model = AutoModelForCausalLM.from_pretrained(base, dtype=torch.bfloat16 if gpu else torch.float32,
                                                 device_map={"": 0 if gpu else "cpu"})
    return tok, PeftModel.from_pretrained(model, str(adapter)).merge_and_unload().eval(), 0 if gpu else "cpu"


def generate(tok, model, device, messages: list[dict], n: int = 1, max_new_tokens: int = 70) -> list[list[str]]:
    prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).to(device)
    with torch.no_grad():
        out = model.generate(**ids, max_new_tokens=max_new_tokens, do_sample=True, temperature=0.8, top_p=0.9,
                             repetition_penalty=1.08, num_return_sequences=n, pad_token_id=tok.eos_token_id)
    texts = [tok.decode(seq[ids["input_ids"].shape[1]:], skip_special_tokens=True).strip() for seq in out]
    return [[ln.strip() for ln in t.split("\n") if ln.strip()] for t in texts]


def system_line(d: Path) -> str:
    for name in ("val.jsonl", "train.jsonl"):
        p = d / name
        if p.exists() and (line := p.read_text(encoding="utf-8").split("\n", 1)[0].strip()):
            return json.loads(line)["messages"][0]["content"].split("\n", 1)[0]
    return "Schreibe wie die Person."


def main() -> None:
    d = Path(sys.argv[1])
    tok, model, device = load(d)
    if "--chat" not in sys.argv:
        print("READY", flush=True)
        for line in sys.stdin:
            try:
                req = json.loads(line)
                print(json.dumps({"replies": generate(tok, model, device, req["messages"], int(req.get("n", 3)),
                                                      int(req.get("max_new_tokens", 70)))}, ensure_ascii=False), flush=True)
            except Exception as exc:  # noqa: BLE001 - one bad request must not kill the worker
                print(json.dumps({"error": str(exc)}), flush=True)
        return
    system = system_line(d)
    print(f"SIMULATION - a local model imitating a real person. Nothing is ever sent.\n{system}\n/quit, /reset")
    hist: list[dict] = []
    while True:
        try:
            text = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if text == "/quit":
            break
        if text == "/reset":
            hist.clear()
            continue
        if text:
            hist.append({"role": "user", "content": text})
            reply = "\n".join(generate(tok, model, device, [{"role": "system", "content": system}] + hist[-24:], 1, 80)[0])
            hist.append({"role": "assistant", "content": reply})
            print("\n".join(f"  {ln}" for ln in reply.split("\n")) or "  ?")


if __name__ == "__main__":
    main()
