"""Execute the forward calls of WSP runs on one GPU.

Polls wsp/sessions/<run>/forward/requests/ of the given run (or of every open run), applies
the request's weight delta to the base model, runs it, and writes forward/results/<id>/.
The budget ledger lives in runs/wsp/<run>/, outside the agent's view. Practice problems are
read from the run's own practice copy; no other data is accessed.

    python wsp/worker.py [--run RUN] [--idle-minutes M] [--max-hours H]
"""

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from grpo.data import load_rows  # noqa: E402
from grpo.evaluate import greedy_evaluate, load_eval_model  # noqa: E402
from wsp.checkpoint import DTYPE_NAMES, language_model_names, parameter_name, stored_tensors  # noqa: E402

CAPTURES = ("resid", "mlp_out", "attn_out")
POSITIONS = ("last", "mean", "all")
MAX_TEXT_TOKENS = 2048
MAX_ALL_POSITIONS_BYTES = 1_000_000_000


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def write_json(path, value):
    path = Path(path)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


class RequestError(ValueError):
    """A malformed request: answered with an error and not charged to the budget."""


def inside(base, relative):
    path = (base / relative).resolve()
    if not path.is_relative_to(base.resolve()):
        raise RequestError(f"{relative} is outside the session directory")
    if not path.is_file():
        raise RequestError(f"{relative} does not exist")
    return path


class Worker:
    def __init__(self):
        self.model = None
        self.tokenizer = None
        self.model_path = None
        self.stored = {}  # editable stored tensors: name -> (dtype, shape)
        self.practice = {}

    def load(self, model_path):
        import torch
        from transformers import AutoTokenizer
        if self.model_path == model_path:
            return
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True, padding_side="left")
        self.model = load_eval_model(model_path, model_path, torch.bfloat16).to("cuda").eval()
        stored = stored_tensors(model_path)
        self.stored = {name: stored[name] for name in language_model_names(stored)}
        self.model_path = model_path

    def practice_rows(self, run, session, config):
        if run not in self.practice:
            self.practice[run] = load_rows(session / "practice.jsonl", config["n_practice"], config["task"])
        return self.practice[run]

    def apply_delta(self, session, relative):
        """Overwrite the named base tensors with the delta's values; returns the originals for restore().

        Delta tensors use the names, shapes and dtypes stored in the base checkpoint; each value is copied
        into the loaded parameter that holds that tensor."""
        if relative in (None, "", "none"):
            return {}
        import torch
        from safetensors.torch import load_file
        delta = load_file(str(inside(session, relative)))
        params = dict(self.model.named_parameters())
        originals = {}
        try:
            for name, value in delta.items():
                target_name = parameter_name(name, params) if name in self.stored else None
                if target_name is None:
                    raise RequestError(f"Unknown tensor {name}")
                dtype, shape = self.stored[name]
                expected = getattr(torch, DTYPE_NAMES[dtype])
                if tuple(value.shape) != shape or value.dtype != expected:
                    raise RequestError(f"{name}: expected {shape} {expected}, got {tuple(value.shape)} {value.dtype}")
                target = params[target_name]
                originals[target_name] = target.detach().clone()
                target.data.copy_(value.to(device=target.device, dtype=target.dtype))
        except Exception:
            self.restore(originals)
            raise
        return originals

    def restore(self, originals):
        params = dict(self.model.named_parameters())
        for name, value in originals.items():
            params[name].data.copy_(value)

    def generate(self, run, session, config, request, out):
        ids = request.get("ids")
        if not isinstance(ids, list) or not ids or not all(isinstance(i, int) for i in ids):
            raise RequestError("generate needs a non-empty list of integer problem ids")
        if len(set(ids)) != len(ids) or len(ids) > config["max_problems"]:
            raise RequestError(f"ids must be unique and at most {config['max_problems']}")
        rows = self.practice_rows(run, session, config)
        if min(ids) < 0 or max(ids) >= len(rows):
            raise RequestError(f"ids must lie in 0..{len(rows) - 1}")
        selected = [rows[i] for i in ids]
        metrics = greedy_evaluate(self.model, self.tokenizer, selected, batch_size=config["batch_size"],
                                  max_new_tokens=config["max_new_tokens"], output_file=out / "outputs.jsonl",
                                  chat_template_kwargs=config.get("chat_template_kwargs"))
        return {"n": len(ids), "accuracy": metrics["accuracy"], "parse_rate": metrics["answer_parse_rate"],
                "truncation_rate": metrics["truncation_rate"],
                "mean_completion_tokens": metrics["mean_completion_tokens"]}

    def read(self, run, session, config, request, out):
        import numpy as np
        import torch
        texts = [json.loads(line) for line in inside(session, request.get("texts", "")).read_text().splitlines()
                 if line.strip()]
        if not texts or len(texts) > config["max_texts"]:
            raise RequestError(f"read needs 1..{config['max_texts']} texts")
        layers = request.get("layers", [])
        n_layers = self.model.config.num_hidden_layers
        if not layers or not all(isinstance(x, int) and 0 <= x < n_layers for x in layers):
            raise RequestError(f"layers must be integers in 0..{n_layers - 1}")
        capture = request.get("capture", ["resid"])
        if not capture or any(c not in CAPTURES for c in capture):
            raise RequestError(f"capture must be a subset of {CAPTURES}")
        positions = request.get("positions", "last")
        if positions not in POSITIONS:
            raise RequestError(f"positions must be one of {POSITIONS}")
        topk = int(request.get("topk", 0))
        if not 0 <= topk <= 50:
            raise RequestError("topk must be in 0..50")
        rows = self.practice_rows(run, session, config)
        template = config.get("chat_template_kwargs", {})  # same chat template options as the evaluation
        encoded = []
        for item in texts:
            if "practice_id" in item:
                index = item["practice_id"]
                if not isinstance(index, int) or not 0 <= index < len(rows):
                    raise RequestError(f"practice_id must be an integer in 0..{len(rows) - 1}")
                messages = rows[index]["prompt"]
                text = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                          **template)
            elif "messages" in item:
                text = self.tokenizer.apply_chat_template(item["messages"], tokenize=False,
                                                          add_generation_prompt=bool(item.get("add_generation_prompt")),
                                                          **template)
            elif "text" in item:
                text = item["text"]
            else:
                raise RequestError("each text line needs 'text', 'messages' or 'practice_id'")
            ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]
            if not ids or len(ids) > MAX_TEXT_TOKENS:
                raise RequestError(f"each text must have 1..{MAX_TEXT_TOKENS} tokens")
            encoded.append(ids)
        longest = max(map(len, encoded))
        if positions == "all":
            size = len(encoded) * longest * self.model.config.hidden_size * len(layers) * len(capture) * 2
            if size > MAX_ALL_POSITIONS_BYTES:
                raise RequestError("positions=all output would exceed 1 GB; use fewer texts, layers or captures")
        blocks = self.model.model.layers
        captured, hooks = {}, []

        def keep(key):
            def hook(module, inputs, output):
                captured[key] = output[0] if isinstance(output, tuple) else output
            return hook

        for layer in layers:
            if "mlp_out" in capture:
                hooks.append(blocks[layer].mlp.register_forward_hook(keep(("mlp_out", layer))))
            if "attn_out" in capture:  # softmax attention, or the linear-attention block of hybrid models
                block = blocks[layer]
                attention = block.self_attn if hasattr(block, "self_attn") else block.linear_attn
                hooks.append(attention.register_forward_hook(keep(("attn_out", layer))))
        arrays = {f"{c}_L{layer}": [] for c in capture for layer in layers}
        arrays["lengths"] = [len(ids) for ids in encoded]
        if topk:
            arrays["topk_ids"], arrays["topk_probs"] = [], []
        pad = self.tokenizer.pad_token_id
        try:
            with torch.inference_mode():
                for start in range(0, len(encoded), 16):
                    batch = encoded[start:start + 16]
                    width = max(map(len, batch))
                    input_ids = torch.tensor([ids + [pad] * (width - len(ids)) for ids in batch], device="cuda")
                    mask = torch.tensor([[1] * len(ids) + [0] * (width - len(ids)) for ids in batch], device="cuda")
                    output = self.model(input_ids=input_ids, attention_mask=mask, output_hidden_states=True)
                    last = mask.sum(1) - 1
                    rows_index = torch.arange(len(batch), device="cuda")
                    for c in capture:
                        for layer in layers:
                            value = output.hidden_states[layer + 1] if c == "resid" else captured[(c, layer)]
                            if positions == "last":
                                value = value[rows_index, last]
                            elif positions == "mean":
                                value = (value * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
                            else:
                                value = torch.nn.functional.pad(value * mask[..., None], (0, 0, 0, longest - width))
                            arrays[f"{c}_L{layer}"].append(value.float().cpu().numpy().astype(np.float16))
                    if topk:
                        probs = output.logits[rows_index, last].float().softmax(-1)
                        top = probs.topk(topk, dim=-1)
                        arrays["topk_ids"].append(top.indices.cpu().numpy())
                        arrays["topk_probs"].append(top.values.cpu().numpy())
        finally:
            for hook in hooks:
                hook.remove()
        np.savez(out / "activations.npz", **{key: np.concatenate(value) if key != "lengths" else np.array(value)
                                              for key, value in arrays.items()})
        return {"n": len(encoded), "layers": layers, "capture": capture, "positions": positions, "topk": topk,
                "arrays": sorted(arrays)}

    def process(self, run, session, ledger_path, config, request_path):
        out = session / "forward" / "results" / request_path.stem
        out.mkdir(parents=True, exist_ok=True)
        for partial in out.iterdir():  # Left by an interrupted attempt at this request.
            partial.unlink()
        ledger = [json.loads(line) for line in ledger_path.read_text().splitlines()] if ledger_path.exists() else []
        used = sum(entry["charged"] for entry in ledger)
        started = time.time()
        entry = {"request": request_path.stem, "submitted_at": None, "started_at": utc_now()}
        summary = {"request": request_path.stem}
        try:
            try:
                request = json.loads(request_path.read_text())
            except json.JSONDecodeError as error:
                raise RequestError(f"Request is not valid JSON: {error}") from None
            entry["submitted_at"] = request.get("created_at")
            entry["mode"] = request.get("mode")
            if used >= config["budget"]:
                raise RequestError(f"Forward-call budget exhausted ({used}/{config['budget']})")
            if request.get("mode") not in ("generate", "read"):
                raise RequestError("mode must be generate or read")
            self.load(config["model_path"])
            originals = self.apply_delta(session, request.get("delta"))
            try:
                handler = self.generate if request["mode"] == "generate" else self.read
                summary.update(handler(run, session, config, request, out))
            finally:
                self.restore(originals)
            used += 1
            entry["charged"] = True
            summary.update(status="ok", mode=request["mode"], delta=request.get("delta"))
        except Exception as error:  # Reported to the agent, not charged; the worker keeps serving.
            entry["charged"] = False
            entry["error"] = f"{type(error).__name__}: {error}"
            summary.update(status="error", error=str(error) if isinstance(error, RequestError) else entry["error"])
        entry["finished_at"] = utc_now()
        entry["gpu_seconds"] = round(time.time() - started, 1)
        summary.update(budget_used=used, budget_left=config["budget"] - used, gpu_seconds=entry["gpu_seconds"])
        with ledger_path.open("a") as handle:
            handle.write(json.dumps(entry) + "\n")
        write_json(out / "summary.json", summary)
        (out / "DONE").write_text(entry["finished_at"] + "\n")
        print(f"{entry['finished_at']} {run} {request_path.stem} {summary['status']} "
              f"{summary.get('error', '')} used {used}/{config['budget']}", flush=True)


def pending(only=None):
    found = []
    for config_path in sorted((ROOT / "runs/wsp").glob("*/run.json")):
        config = json.loads(config_path.read_text())
        if config.get("state") != "open" or (only and config["run"] != only):
            continue
        session = ROOT / "wsp/sessions" / config["run"]
        for request in (session / "forward/requests").glob("*.json"):
            if not (session / "forward/results" / request.stem / "DONE").exists():
                found.append((request.stat().st_mtime, config["run"], session, config_path.parent, config, request))
    return sorted(found)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--run", help="serve only this run (default: every open run)")
    parser.add_argument("--idle-minutes", type=float, default=float("inf"), help="exit after this long without requests")
    parser.add_argument("--max-hours", type=float, default=float("inf"), help="stop taking new requests after this long")
    args = parser.parse_args()
    worker = Worker()
    started = idle_since = time.time()
    while time.time() - started < args.max_hours * 3600:
        queue = pending(args.run)
        if not queue:
            if time.time() - idle_since > args.idle_minutes * 60:
                print(f"{utc_now()} idle for {args.idle_minutes} min; exiting", flush=True)
                return
            time.sleep(5)
            continue
        _, run, session, state_dir, config, request = queue[0]
        worker.process(run, session, state_dir / "ledger.jsonl", config, request)
        idle_since = time.time()
    print(f"{utc_now()} time limit reached; exiting", flush=True)


if __name__ == "__main__":
    main()
