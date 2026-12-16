"""Peak memory and end-to-end processing time of patch classification, per model and numerical precision.

Complements precision.py, whose timing covers only the backbone forward pass on batches already in device
memory. Here the time per image covers the whole path from the image file to the class probabilities:
decoding (PIL), resizing, cropping and normalisation (the model's transform), batching, host-to-device
transfer, the backbone forward pass and the linear probe. Decoding and preprocessing run sequentially in the
main process, so the figures describe a single-process deployment without a data-loading pipeline.

Each (model, precision) is measured in its own process. Memory is the peak over the timed passes of
  GPU precisions: memory allocated by PyTorch on the GPU (torch.cuda.max_memory_allocated), which holds the
                  weights, the input batch and the activations;
  CPU precisions: resident set size of the process (VmRSS, sampled after every batch), which holds the
                  PyTorch runtime, the weights, the input batch and the activations.
The images are the same 500 seed-42 test patches per categorical dataset as in precision.py (read from the
rows stored in results/precision/<model>/<dataset>/FP32_GPU.npz); the first 480 (15 full batches of 32) are
used. Protocol: the files are read once into the page cache, 3 warm-up batches, then the 15 batches are
processed 3 times; mean and SD over the 3 passes.
The probe is the seed-42 probe refitted as in precision.py (once per model and dataset, stored under
results/footprint/probes/) and applied on the inference device.

Output: results/footprint/<model>/<precision>.json (a unit whose .json exists is skipped).
Usage:
  python pipeline/footprint.py --models vit_in1k ctranspath phikon conch uni2h virchow2   # measure
  python pipeline/footprint.py --report [--out generated/footprint]                      # table + macros
Run the measurement when nothing else uses the GPU or the CPU.
"""
import argparse
import gc
import glob
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import torch
import torch.nn as nn
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import BASE_DIR, FEATURES_DIR, atomic_write_json, environment_info, set_strict_fp32  # noqa: E402
from data_index import load_index  # noqa: E402
from precision import PRECISIONS, BATCH, WARMUP, REPEATS, DTYPE, refit_probe  # noqa: E402
from probe import RESULTS_DIR  # noqa: E402
from splits import usable  # noqa: E402

DATASETS = ["lung", "breakhis", "nct", "hubmap", "bach"]
N_BATCHES = 15
OUT_DIR = os.path.join(RESULTS_DIR, "footprint")


def rss_gb():
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024 ** 2
    return float("nan")


def prepare(extractor, precision):
    """Convert the extractor in place for one precision (no copy, so the process holds one set of weights)."""
    kind, dev = precision.split("_")
    if kind == "INT8":
        m = extractor.cpu().float()
        return torch.ao.quantization.quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8, inplace=True).eval(), torch.device("cpu"), torch.float32
    device = torch.device("cuda") if dev == "GPU" else torch.device("cpu")
    m = extractor.to(device)
    if kind != "FP32":
        m = m.to(DTYPE[kind])
    return m.eval(), device, DTYPE[kind]


def subset_paths(dataset, model):
    df = load_index(dataset)
    df = df[usable(dataset, df)]
    rows = np.load(os.path.join(RESULTS_DIR, "precision", model, dataset, "FP32_GPU.npz"))["rows"]
    return df, rows, [os.path.join(BASE_DIR, p) for p in df.path.values[rows]]


def cached_probe(model, dataset, device):
    """The seed-42 probe refitted as in precision.py, fitted once per (model, dataset) and stored, so that the
    precisions measured later in other processes reuse it. Returned on `device`."""
    from probe import LogReg
    path = os.path.join(OUT_DIR, "probes", model, f"{dataset}.npz")
    if not os.path.exists(path):
        from extract import load_features
        X, df = load_features(model, dataset, root=FEATURES_DIR)
        keep = usable(dataset, df)
        lr, meta = refit_probe(model, dataset, X[keep], df[keep], os.path.join(RESULTS_DIR, "probe"), torch.device("cuda"))
        del X, df
        gc.collect()
        os.makedirs(os.path.dirname(path), exist_ok=True)
        np.savez(path, mean=lr.mean.cpu().numpy(), std=lr.std.cpu().numpy(), W=lr.W.cpu().numpy(), b=lr.b.cpu().numpy(),
                 C=meta["C"], data_signature=meta["data_signature"])
    z = np.load(path)
    lr = LogReg(float(z["C"]), device)
    for k in ("mean", "std", "W", "b"):
        setattr(lr, k, torch.as_tensor(z[k], device=device))
    return lr, float(z["C"])


@torch.no_grad()
def run_batch(paths, transform, module, device, dtype, probe, sync):
    t0 = time.perf_counter()
    x = torch.stack([transform(Image.open(p).convert("RGB")) for p in paths])
    t1 = time.perf_counter()
    feats = module(x.to(device, dtype))["official"].float()
    sync()
    t2 = time.perf_counter()
    probs = probe.predict_proba(feats)
    sync()
    t3 = time.perf_counter()
    return probs, (t1 - t0, t2 - t1, t3 - t2)


def worker(model, precision, datasets):
    from models import MODELS
    set_strict_fp32()
    torch.backends.quantized.engine = "qnnpack" if platform.machine().startswith(("arm", "aarch64")) else "fbgemm"
    env = dict(environment_info(), quantized_engine=torch.backends.quantized.engine, cpu=platform.processor() or platform.machine())
    for dataset in datasets:  # fit and store the probes first, so that the measurement window holds no fitting
        cached_probe(model, dataset, torch.device("cpu"))
    gc.collect()
    torch.cuda.empty_cache()
    rss_before = rss_gb()
    extractor, transform, meta = MODELS[model]()
    module, device, dtype = prepare(extractor, precision)
    del extractor
    gc.collect()
    sync = torch.cuda.synchronize if device.type == "cuda" else (lambda: None)
    if device.type == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        weights_gb = torch.cuda.memory_allocated() / 1024 ** 3
    else:
        weights_gb = rss_gb() - rss_before
    out = {"model": model, "precision": precision, "device": str(device), "batch_size": BATCH, "n_batches": N_BATCHES,
           "warmup_batches": WARMUP, "repeats": REPEATS, "cpu_threads": torch.get_num_threads(),
           "weights_gb": weights_gb, "rss_before_model_gb": rss_before, "datasets": {}, "model_meta": meta, "environment": env}
    peak_rss = rss_gb()
    for dataset in datasets:
        df, rows, paths = subset_paths(dataset, model)
        probe, probe_C = cached_probe(model, dataset, device)
        y = df.label.values[rows]
        batches = [paths[i:i + BATCH] for i in range(0, BATCH * N_BATCHES, BATCH)]
        for p in paths[:BATCH * N_BATCHES]:  # files into the page cache, so the timing excludes disk reads
            with open(p, "rb") as f:
                f.read()
        for i in range(WARMUP):
            run_batch(batches[i % len(batches)], transform, module, device, dtype, probe, sync)
        passes, parts = [], []
        probs = None
        for _ in range(REPEATS):
            t0 = time.perf_counter()
            comp, ps = np.zeros(3), []
            for b in batches:
                p, t = run_batch(b, transform, module, device, dtype, probe, sync)
                comp += t
                ps.append(p)
                peak_rss = max(peak_rss, rss_gb())
            passes.append(time.perf_counter() - t0)
            parts.append(comp)
            probs = np.concatenate(ps)
        n = BATCH * N_BATCHES
        ms = [1000 * t / n for t in passes]
        comp = np.mean(parts, 0) * 1000 / n
        acc = float((probs.argmax(1) == y[:n]).mean())
        out["datasets"][dataset] = {
            "n_images": n, "ms_per_image_mean": float(np.mean(ms)), "ms_per_image_sd": float(np.std(ms, ddof=1)),
            "images_per_s_mean": float(np.mean([n / t for t in passes])),
            "components_ms_per_image": {"decode_preprocess": float(comp[0]), "transfer_forward": float(comp[1]), "probe": float(comp[2])},
            "pass_times_s": passes, "acc": acc, "probe_C": probe_C}
        print(f"{model:10s} {precision:9s} {dataset:9s} {np.mean(ms):8.2f} ms/img "
              f"(decode {comp[0]:.2f}, forward {comp[1]:.2f}, probe {comp[2]:.3f}) acc {acc:.3f}", flush=True)
    if device.type == "cuda":
        out["memory"] = {"kind": "gpu_allocated_peak", "peak_gb": torch.cuda.max_memory_allocated() / 1024 ** 3,
                         "reserved_peak_gb": torch.cuda.max_memory_reserved() / 1024 ** 3, "host_rss_peak_gb": peak_rss}
    else:
        out["memory"] = {"kind": "process_rss_peak", "peak_gb": peak_rss}
    out_path = os.path.join(OUT_DIR, model, f"{precision}.json")
    atomic_write_json(out_path, out)
    print(f"{model:10s} {precision:9s} peak memory {out['memory']['peak_gb']:.2f} GB -> {out_path}", flush=True)


def report(out):
    from report import DATASET_NAMES, MODEL_ORDER, PRECISION_NAMES, model_name, order_by
    files = glob.glob(os.path.join(OUT_DIR, "*", "*.json"))
    R = {}
    for f in files:
        j = json.load(open(f))
        R[(j["model"], j["precision"])] = j
    models = order_by([m for m, _ in R], MODEL_ORDER)
    datasets = [d for d in DATASETS if all(d in R[k]["datasets"] for k in R)]
    os.makedirs(out, exist_ok=True)
    lines = ["\\begin{tabular}{llc" + "c" * len(datasets) + "}", "\\toprule",
             "Model & Prec. & Peak memory (GB) & " + " & ".join(DATASET_NAMES[d] for d in datasets) + " \\\\", "\\midrule"]
    summary = {}
    for mi, m in enumerate(models):
        ps = [p for p in PRECISIONS if (m, p) in R]
        for i, p in enumerate(ps):
            j = R[(m, p)]
            cells = [f"{j['datasets'][d]['ms_per_image_mean']:.2f}$\\pm${j['datasets'][d]['ms_per_image_sd']:.2f}" for d in datasets]
            dev = "GPU" if p.endswith("GPU") else "CPU"
            first = f"\\multirow{{{len(ps)}}}{{*}}{{{model_name(m)}}}" if i == 0 else ""
            lines.append(f"{first} & {PRECISION_NAMES[p]} {dev} & {j['memory']['peak_gb']:.2f} & " + " & ".join(cells) + " \\\\")
            e2e = float(np.mean([j["datasets"][d]["ms_per_image_mean"] for d in datasets]))
            dec = float(np.mean([j["datasets"][d]["components_ms_per_image"]["decode_preprocess"] for d in datasets]))
            summary[f"{m}/{p}"] = {"peak_gb": j["memory"]["peak_gb"], "ms_per_image_mean_over_datasets": e2e,
                                   "decode_preprocess_ms_mean": dec, "cpu_threads": j["cpu_threads"], "weights_gb": j["weights_gb"]}
        if mi < len(models) - 1:
            lines.append("\\midrule")
    lines += ["\\bottomrule", "\\end{tabular}"]
    with open(os.path.join(out, "footprint_table.tex"), "w") as f:
        f.write("\n".join(lines) + "\n")
    # macros: ranges over the models, per device
    def rng(keys, field):
        v = [summary[k][field] for k in keys]
        return min(v), max(v)
    gpu = [k for k in summary if k.endswith("GPU")]
    cpu = [k for k in summary if k.endswith("CPU")]
    macros = {
        "FpMemGpuMin": "%.1f" % rng(gpu, "peak_gb")[0], "FpMemGpuMax": "%.1f" % rng(gpu, "peak_gb")[1],
        "FpMemCpuMin": "%.1f" % rng(cpu, "peak_gb")[0], "FpMemCpuMax": "%.1f" % rng(cpu, "peak_gb")[1],
        "FpEteGpuMin": "%.1f" % rng(gpu, "ms_per_image_mean_over_datasets")[0], "FpEteGpuMax": "%.1f" % rng(gpu, "ms_per_image_mean_over_datasets")[1],
        "FpEteCpuMin": "%.0f" % rng(cpu, "ms_per_image_mean_over_datasets")[0], "FpEteCpuMax": "%.0f" % rng(cpu, "ms_per_image_mean_over_datasets")[1],
        "FpDecodeMin": "%.1f" % rng(list(summary), "decode_preprocess_ms_mean")[0], "FpDecodeMax": "%.1f" % rng(list(summary), "decode_preprocess_ms_mean")[1],
        "FpCpuThreads": str(sorted({summary[k]["cpu_threads"] for k in cpu})[0]) if cpu else "n/a",
    }
    with open(os.path.join(out, "footprint_macros.tex"), "w") as f:
        for k, v in macros.items():
            f.write(f"\\newcommand{{\\{k}}}{{{v}}}\n")
    with open(os.path.join(out, "footprint_summary.json"), "w") as f:
        json.dump({"summary": summary, "macros": macros, "datasets": datasets, "sources": sorted(files)}, f, indent=1)
    print("written to", out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--models", nargs="+", default=["vit_in1k", "ctranspath", "phikon", "conch", "uni2h", "virchow2"])
    ap.add_argument("--precisions", nargs="+", default=PRECISIONS, choices=PRECISIONS)
    ap.add_argument("--datasets", nargs="+", default=DATASETS)
    ap.add_argument("--worker", nargs=2, metavar=("MODEL", "PRECISION"), help="internal: measure one unit in this process")
    ap.add_argument("--report", action="store_true", help="write the table and macros from the stored results")
    ap.add_argument("--out", default=os.path.join(os.path.dirname(RESULTS_DIR), "generated", "footprint"))
    a = ap.parse_args(argv)
    if a.report:
        report(a.out)
        return
    if a.worker:
        worker(a.worker[0], a.worker[1], a.datasets)
        return
    for p in a.precisions:  # all GPU precisions first (fast), then the CPU ones
        for m in a.models:
            if os.path.exists(os.path.join(OUT_DIR, m, f"{p}.json")):
                print(f"[skip] {m}/{p}", flush=True)
                continue
            cmd = [sys.executable, os.path.abspath(__file__), "--worker", m, p, "--datasets", *a.datasets]
            r = subprocess.run(cmd)
            if r.returncode != 0:
                print(f"[failed] {m}/{p} (exit {r.returncode})", flush=True)


if __name__ == "__main__":
    main()
