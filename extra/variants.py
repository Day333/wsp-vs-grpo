"""Component ablations of the delivered WSP edits, built by the operator from the base weights alone.

Each delivered edit (the run's edits/final_edit.py) is a short recipe made of a few components, for
example scaling the end-of-turn embedding row and scaling a few other token rows. A variant applies a
subset of the components, computed exactly as in the delivered recipe (float32 arithmetic, bf16
rounding). Applying every component reproduces the delivered edit tensor for tensor (`check`).

    python extra/variants.py check                   # full recipes == runs/wsp/RUN/final.safetensors
    python extra/variants.py build RUN VARIANT DIR   # DIR/delta.safetensors, DIR/model/, DIR/edit_stats.json
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from wsp.checkpoint import weight_files  # noqa: E402

Q25 = "models/Qwen2.5-0.5B-Instruct"
Q3 = "models/Qwen3-0.6B"
Q35 = "models/Qwen3.5-0.8B"


def reader(base_dir):
    from safetensors import safe_open
    handles = [safe_open(str(path), framework="pt", device="cpu") for path in weight_files(ROOT / base_dir)]

    def get(name):
        for handle in handles:
            if name in handle.keys():
                return handle.get_tensor(name)
        raise KeyError(name)
    return get


def scale_rows(tensor, rows):
    import torch
    for row, factor in rows.items():
        tensor[row] = (tensor[row].float() * factor).to(torch.bfloat16)


def row_recipe(key, components):
    """A recipe that only scales whole rows of one tensor (the tied embedding)."""
    def build(get, keep):
        if not keep:
            return {}
        tensor = get(key).clone()
        for name in keep:
            scale_rows(tensor, components[name])
        return {key: tensor}
    return build


def qwen25_arc(get, keep):
    import torch
    # runs/wsp/arc_challenge-fp50 edits/final_edit.py: project a 3-dimensional subspace out of the last
    # MLP down-projection (directions from the original embeddings) and scale the "To" row by 0.8.
    torch.set_num_threads(4)
    embedding_key, down_key = "model.embed_tokens.weight", "model.layers.23.mlp.down_proj.weight"
    weight = get(embedding_key).clone()
    edited = {}
    if "proj" in keep:
        gamma = get("model.norm.weight").float()
        down = get(down_key).float()
        directions = (weight[[1249, 785, 10061]].float() - weight[16141].float()) * gamma
        basis = torch.linalg.qr(directions.T, mode="reduced").Q
        edited[down_key] = (down - basis @ (basis.T @ down)).to(torch.bfloat16)
    if "to" in keep:
        weight[1249] = (weight[1249].float() * 0.8).to(torch.bfloat16)
        edited[embedding_key] = weight
    return edited


Q35_PROTECTED = (27, 29, 32, 33, 34, 35, 36, 198, 271, 286, 510, 8944, 19290, 248044, 248046, 13784, 13428)


def qwen35_arc(get, keep):
    import torch
    # runs/wsp/qwen3.5-0.8b-arc_challenge-fp50 edits/final_edit.py, with each component optional.
    torch.set_num_threads(4)
    prefix = "model.language_model."
    edited = {}
    embedding = get(prefix + "embed_tokens.weight").clone()
    if "eos" in keep:
        embedding[248046] = (embedding[248046].float() * 0.9).to(embedding.dtype)
    if "wait" in keep:
        for token_id in (13784, 13428):
            embedding[token_id] = (embedding[token_id].float() * 0.5).to(embedding.dtype)
    if keep & {"eos", "wait"}:
        edited[prefix + "embed_tokens.weight"] = embedding
    if "qnorm" in keep:
        for layer in (3, 7, 11, 15, 19, 23):
            key = f"{prefix}layers.{layer}.self_attn.q_norm.weight"
            weight = get(key)
            edited[key] = ((1 + weight.float()) * 1.1 - 1).to(weight.dtype)
    if "mlp" in keep:
        key = prefix + "layers.23.mlp.down_proj.weight"
        original = get(key)
        down = (original.float() * 0.9).to(original.dtype).float()
        norm = 1 + get(prefix + "norm.weight").float()
        direction = embedding[13].float() * norm
        direction = direction / direction.norm()
        basis = []
        for token_id in Q35_PROTECTED:
            vector = embedding[token_id].float() * norm
            for _ in range(2):
                for q in basis:
                    vector = vector - q * torch.dot(vector, q)
            if vector.norm() > 1e-6:
                basis.append(vector / vector.norm())
        update = direction.clone()
        for _ in range(2):
            for q in basis:
                update = update - q * torch.dot(update, q)
        denominator = direction @ update
        assert denominator > 0.1
        edited[key] = (down - 0.5 * torch.outer(update, direction @ down) / denominator).to(original.dtype)
    return edited


def leave_one_out(components):
    return {f"wo_{name}": [other for other in components if other != name] for name in components}


RUNS = {
    "boolq-fp50": {
        "base": Q25, "config": "boolq",
        "build": row_recipe("model.embed_tokens.weight", {"xml": {27: 1.15, 522: 1.15}, "eos": {151645: 0.90}}),
        "components": ["xml", "eos"],
        "variants": {"xml_only": ["xml"], "eos_only": ["eos"]},
    },
    "arc_challenge-fp50": {
        "base": Q25, "config": "arc_challenge", "build": qwen25_arc, "components": ["to", "proj"],
        "variants": {"to_only": ["to"], "proj_only": ["proj"]},
    },
    "qwen3-0.6b-math-fp50": {
        "base": Q3, "config": "qwen3-0.6b/math",
        "build": row_recipe("model.embed_tokens.weight", {"open": {27: 0.80}, "eos": {151645: 1.10}}),
        "components": ["open", "eos"],
        "variants": {"open_only": ["open"], "eos_only": ["eos"]},
    },
    "qwen3-0.6b-boolq-fp50": {
        "base": Q3, "config": "qwen3-0.6b/boolq",
        "build": row_recipe("model.embed_tokens.weight", {
            "eos": {151645: 0.5}, "however": {11209: 0.85, 4354: 0.85, 97836: 0.85, 4764: 0.85}}),
        "components": ["eos", "however"],
        "variants": {"eos_only": ["eos"], "however_only": ["however"]},
    },
    "qwen3-0.6b-arc_challenge-fp50": {
        "base": Q3, "config": "qwen3-0.6b/arc_challenge",
        "build": row_recipe("model.embed_tokens.weight", {
            "close": {522: 1.30}, "period": {13: 0.85},
            "letters": {23465: 0.75, 36721: 0.75, 25630: 0.75, 36495: 0.75, 59384: 0.75}}),
        "components": ["close", "period", "letters"],
        "variants": {"close_only": ["close"], **leave_one_out(["close", "period", "letters"])},
    },
    "qwen3.5-0.8b-arc_challenge-fp50": {
        "base": Q35, "config": "qwen3.5-0.8b/arc_challenge", "build": qwen35_arc,
        "components": ["eos", "wait", "qnorm", "mlp"],
        "variants": {"eos_only": ["eos"], **leave_one_out(["eos", "wait", "qnorm", "mlp"])},
    },
}


def build(run, components):
    spec = RUNS[run]
    unknown = set(components) - set(spec["components"])
    if unknown:
        raise ValueError(f"Unknown components for {run}: {sorted(unknown)}")
    return spec["build"](reader(spec["base"]), set(components))


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def cmd_check(_):
    import torch
    from safetensors.torch import load_file
    report = {}
    for run, spec in RUNS.items():
        delivered = load_file(str(ROOT / "runs/wsp" / run / "final.safetensors"))
        rebuilt = build(run, spec["components"])
        same = sorted(delivered) == sorted(rebuilt) and all(torch.equal(delivered[k], rebuilt[k]) for k in delivered)
        report[run] = {"tensors": sorted(delivered), "identical": same}
        print(run, "identical" if same else "DIFFERENT", flush=True)
    out = ROOT / "runs/extra/ablation/check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    if not all(item["identical"] for item in report.values()):
        sys.exit("A full recipe does not reproduce its delivered edit")


def cmd_build(args):
    from safetensors.torch import save_file
    from wsp.manage import build_edited_model
    spec = RUNS[args.run]
    components = spec["variants"][args.variant]
    directory = Path(args.directory)
    directory.mkdir(parents=True, exist_ok=False)
    delta = directory / "delta.safetensors"
    save_file(build(args.run, components), str(delta))
    stats = build_edited_model(ROOT / spec["base"], delta, directory / "model")
    stats = {"run": args.run, "variant": args.variant, "components": components,
             "all_components": spec["components"], "delta_sha256": sha256(delta), **stats}
    (directory / "edit_stats.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps({k: v for k, v in stats.items() if k != "per_tensor"}, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("check").set_defaults(func=cmd_check)
    p = sub.add_parser("build")
    p.add_argument("run", choices=sorted(RUNS))
    p.add_argument("variant")
    p.add_argument("directory")
    p.set_defaults(func=cmd_build)
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
