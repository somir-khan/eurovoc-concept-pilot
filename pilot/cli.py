"""Explicit stages: no implicit test read, GPU launch, or development retuning."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import platform

from . import __version__
from .io import config, read, root, rows, save, sha, selection


def environment(cfg):
    import numpy
    import tokenizers
    result = {"python": platform.python_version(), "platform": platform.platform(), "pilot": __version__,
              "numpy": numpy.__version__, "tokenizers": tokenizers.__version__, "gpu_available": False,
              "artifacts": str(root(cfg)), "source_root": cfg["source_root"]}
    if importlib.util.find_spec("torch"):
        import torch
        result.update(torch=torch.__version__, gpu_available=torch.cuda.is_available())
    save(root(cfg) / "reports/environment.json", result)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("environment")
    sub.add_parser("prepare")
    sub.add_parser("reproduce")
    sub.add_parser("status")
    sub.add_parser("decision")
    final_r = sub.add_parser("finalize-r")
    final_r.add_argument("--reason", required=True)
    lock = sub.add_parser("finalize-queries")
    lock.add_argument("--reason", required=True)
    extend = sub.add_parser("extend-queries")
    extend.add_argument("--limit", type=int, required=True)
    extend.add_argument("--reason", required=True)
    enc = sub.add_parser("encode")
    enc.add_argument("--encoder", choices=["e5", "mpnet"], required=True)
    enc.add_argument("--population", choices=["query", "dev", "support"], required=True)
    enc.add_argument("--kind", choices=["u64", "u256", "prefix"], default="u64")
    enc.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    enc.add_argument("--batch-size", type=int, default=32)
    enc.add_argument("--allow-download", action="store_true")
    enc.add_argument("--overlap-sample", type=int)
    for name in ("drift", "import-legacy"):
        p = sub.add_parser(name)
        p.add_argument("--encoder", choices=["e5", "mpnet"], required=True)
    for name in ("r", "a", "b", "text-report", "c"):
        p = sub.add_parser(name)
        p.add_argument("--population", choices=["query", "dev"], default="query" if name in {"r", "a"} else "dev")
        if name == "r":
            p.add_argument("--no-sensitivities", action="store_true", help="Partial smoke only; full plan requires train sensitivities")
    text = sub.add_parser("encode-text")
    text.add_argument("--allow-download", action="store_true")
    text.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    for name in ("cohort", "cohort-estimate"):
        p = sub.add_parser(name)
        p.add_argument("--per-band", type=int, required=True)
        p.add_argument("--rationale", required=name == "cohort", default="pre-outcome workload estimate")
    sub.add_parser("calibrate")
    args = parser.parse_args(argv)
    cfg = config(args.config)
    if args.command == "environment":
        result = environment(cfg)
    elif args.command == "prepare":
        from .data import prepare
        result = prepare(cfg)
    elif args.command == "reproduce":
        from .stages import reproduce
        result = reproduce(cfg)
    elif args.command == "finalize-r":
        from .stages import finalize_r
        result = finalize_r(cfg, args.reason)
    elif args.command == "finalize-queries":
        from .data import finalize_queries
        value = finalize_queries(cfg, args.reason)
        result = {"queries": len(value["query_ids"]), "reason": value["reason"]}
    elif args.command == "extend-queries":
        from .data import extend_queries
        result = extend_queries(cfg, args.limit, args.reason)
    elif args.command == "encode":
        from .embeddings import encode
        ids = None
        if args.overlap_sample:
            from .data import ordering
            ids = sorted(read(root(cfg) / "data/baseline_ids.json"), key=lambda i: ordering(i, 20261201, "drift"))[:args.overlap_sample]
        encode(cfg, args.encoder, args.population, args.kind, args.device, args.batch_size, not args.allow_download, ids)
        result = {"completed": "encode", "encoder": args.encoder, "population": args.population, "kind": args.kind}
    elif args.command == "drift":
        from .embeddings import drift
        result = drift(cfg, args.encoder)
    elif args.command == "import-legacy":
        from .embeddings import import_legacy
        import_legacy(cfg, args.encoder)
        result = {"imported": args.encoder, "requires_passing_drift": True}
    elif args.command in {"r", "a", "b"}:
        from .stages import stage_a, stage_b, stage_r
        functions = {"r": stage_r, "a": stage_a, "b": stage_b}
        kwargs = {"sensitivities": not args.no_sensitivities} if args.command == "r" else {}
        result = functions[args.command](cfg, args.population, **kwargs)
    elif args.command == "encode-text":
        from .text_controls import encode_controls
        encode_controls(cfg, args.device, offline=not args.allow_download)
        result = {"completed": "text_controls"}
    elif args.command == "text-report":
        from .text_controls import report
        result = report(cfg, args.population)
    elif args.command in {"cohort", "cohort-estimate"}:
        from .support import prepare_cohort
        result = prepare_cohort(cfg, args.per_band, args.rationale, args.command == "cohort-estimate")
    elif args.command == "calibrate":
        from .experiment_c import fit_calibration
        result = fit_calibration(cfg)
    elif args.command == "c":
        from .experiment_c import run
        result = run(cfg, args.population)
    elif args.command == "decision":
        from .decision import ledger
        result = ledger(cfg)
    else:
        manifest = root(cfg) / "data/manifest.json"
        result = {"prepared": manifest.exists(), "selections": [p.stem for p in (root(cfg) / "selections").glob("*.json")],
                  "reproduction": read(root(cfg) / "reports/reproduction.json") if (root(cfg) / "reports/reproduction.json").exists() else None,
                  "gpu_inference_required": True, "test_execution_supported": False}
    print(json.dumps(result, indent=2, ensure_ascii=False, allow_nan=False))


if __name__ == "__main__":
    main()
