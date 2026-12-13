"""Run model configurations on the GPUs this process can see, saving every run as soon as it finishes.

The notebook starts one worker per T4, each pinned to its GPU, so two configurations run at once:

    CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=1 python -m support_agent.run_configs --gpu 1 --claims \
        --out RESULTS --configs qwen2.5-7b-int8 qwen2.5-7b-nf4 ...

Both workers walk the same list (heaviest first) and claim a configuration by creating <out>/claims/<config>
atomically, so whichever GPU is free takes the next one and no configuration runs twice. A configuration that
needs both GPUs (7B fp16) is run afterwards by a worker that sees both.
"""
from __future__ import annotations

import argparse
import gc
import os
import time
from pathlib import Path

from .cases import build_dataset
from .sysbench import CONFIGS, run_done, run_id, run_workload, save_run, sweep_subset


def plan_runs(config: str, sweep_configs: list[str], batch_sizes: list[int], bucketing_batch: int) -> list[str]:
    """Run ids a configuration needs: the main run, plus the batch sweep and bucketing ablation if selected."""
    ids = [run_id(config, "main")]
    if config in sweep_configs:
        ids += [run_id(config, f"bs{b}") for b in batch_sizes] + [run_id(config, f"bs{bucketing_batch}-unsorted")]
    return ids


def claim(out_dir: str | Path, config: str) -> bool:
    """True if this process is the first to claim the configuration (atomic file creation)."""
    d = Path(out_dir) / "claims"
    d.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(d / config, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    os.write(fd, str(os.getpid()).encode())
    os.close(fd)
    return True


def run_kind(rid: str, main_batch: int) -> tuple[bool, int, bool]:
    """(is_main, batch_size, sort_by_length) for a run id such as qwen2.5-3b-fp16__bs16-unsorted."""
    kind = rid.split("__")[1]
    if kind == "main":
        return True, main_batch, True
    return False, int(kind.removeprefix("bs").removesuffix("-unsorted")), not kind.endswith("-unsorted")


def run_configs(configs: list[str], out_dir: str | Path, *, n_per_category: int, sweep_per_category: int, seed: int,
                sweep_configs: list[str], batch_sizes: list[int], bucketing_batch: int, main_batch: int,
                max_steps: int, monitor_gpus: list[int] | None = None, use_claims: bool = False,
                concurrent: bool = False, log=print) -> None:
    import torch

    from .llm import HFBackend

    bank, cases = build_dataset(n_per_category=n_per_category, seed=seed)
    sweep = sweep_subset(cases, sweep_per_category)
    n_gpus = torch.cuda.device_count()
    for cfg in configs:
        spec = CONFIGS[cfg]
        todo = [r for r in plan_runs(cfg, sweep_configs, batch_sizes, bucketing_batch) if not run_done(out_dir, r)]
        if not todo:
            log(f"{cfg}: already done")
            continue
        if spec["device"] == "auto" and n_gpus < 2:
            log(f"{cfg}: skipped here, it needs two GPUs")
            continue
        if use_claims and not claim(out_dir, cfg):
            continue  # the other GPU has it
        t0 = time.perf_counter()
        backend = HFBackend(spec["model"], device=spec["device"], quant=spec["quant"], batch_size=main_batch,
                            max_memory={i: "12GiB" for i in range(n_gpus)} if spec["device"] == "auto" else None)
        load_seconds = time.perf_counter() - t0
        # NVML numbers GPUs physically and ignores CUDA_VISIBLE_DEVICES, so a pinned worker passes its real index
        devices = monitor_gpus if monitor_gpus is not None else backend.devices
        log(f"{cfg}: loaded in {load_seconds:.0f}s, weights {backend.weights_gb():.1f} GB, NVML GPU(s) {devices}")
        run_workload(sweep[:2], bank, backend, batch_size=2, max_steps=max_steps, devices=devices)  # warm-up
        for rid in todo:
            is_main, bs, sort = run_kind(rid, main_batch)
            outs, stats = run_workload(cases if is_main else sweep, bank, backend, batch_size=bs, sort_by_length=sort,
                                       max_steps=max_steps, devices=devices)
            stats.update(config=cfg, model=spec["model"], quant=spec["quant"], engine="transformers",
                         concurrent=concurrent, load_seconds=load_seconds,
                         repetition_penalty=getattr(backend, "repetition_penalty", None))
            save_run(out_dir, rid, outs, stats)
            log(f"  {rid}: {stats['wall_seconds'] / 60:.1f} min, {stats['conversations_per_hour']:.0f} conv/h, "
                f"{stats.get('output_tokens_per_s') or 0:.0f} tok/s, peak {stats.get('torch_peak_mem_gb') or 0:.1f} GB")
        backend.close()
        del backend
        gc.collect()
        torch.cuda.empty_cache()


def main(argv=None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--configs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--n-per-category", type=int, default=25)
    ap.add_argument("--sweep-per-category", type=int, default=4)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--sweep-configs", nargs="*", default=[])
    ap.add_argument("--batch-sizes", nargs="*", type=int, default=[1, 2, 4, 8, 16, 32])
    ap.add_argument("--bucketing-batch", type=int, default=16)
    ap.add_argument("--main-batch", type=int, default=16)
    ap.add_argument("--max-steps", type=int, default=6)
    ap.add_argument("--gpu", type=int, default=None, help="physical index of the one GPU this worker sees")
    ap.add_argument("--claims", action="store_true", help="share the list with other workers")
    ap.add_argument("--concurrent", action="store_true", help="another worker is running on the other GPU")
    a = ap.parse_args(argv)
    tag = f"[gpu {a.gpu}]" if a.gpu is not None else "[all gpus]"
    run_configs(a.configs, a.out, n_per_category=a.n_per_category, sweep_per_category=a.sweep_per_category,
                seed=a.seed, sweep_configs=a.sweep_configs, batch_sizes=a.batch_sizes,
                bucketing_batch=a.bucketing_batch, main_batch=a.main_batch, max_steps=a.max_steps,
                monitor_gpus=[a.gpu] if a.gpu is not None else None, use_claims=a.claims, concurrent=a.concurrent,
                log=lambda m: print(f"{time.strftime('%H:%M:%S')} {tag} {m}", flush=True))


if __name__ == "__main__":
    main()
