"""Run many seeds headless and plot the results.

    uv run forestfire-experiments                              # 50 seeds from config.yaml
    uv run forestfire-experiments --seeds 10 --ticks 500       # quicker
    uv run forestfire-experiments --set rates.p_grow=0.03 --tag fastgrow
    uv run forestfire-experiments --set moisture.mean=0.6 --tag wet

Writes PNGs and a summary.json into experiment.output_dir (default results/).
Use --tag to keep the outputs of different settings side by side for comparison.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # draw to files, no window needed
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import yaml  # noqa: E402

from forestfire.config import SimConfig, config_from_dict, load_config  # noqa: E402
from forestfire.sim import RunResult, simulate  # noqa: E402


def apply_overrides(cfg: SimConfig, overrides: list[str]) -> SimConfig:
    """--set rates.p_grow=0.03 -> new config. Values are parsed as YAML (numbers, strings)."""
    data = dataclasses.asdict(cfg)
    for item in overrides:
        key, _, raw = item.partition("=")
        node = data
        *parents, leaf = key.split(".")
        for p in parents:
            node = node[p]
        if leaf not in node:
            raise SystemExit(f"--set: unknown key {key!r}")
        node[leaf] = yaml.safe_load(raw)
    return config_from_dict(data)


def run_many(cfg: SimConfig, n_seeds: int, ticks: int, burn_in: int) -> list[RunResult]:
    results = []
    t0 = time.perf_counter()
    for i in range(n_seeds):
        seed = cfg.seed + i  # seeds 42, 43, ... : the whole experiment is reproducible too
        results.append(simulate(cfg, ticks=ticks, seed=seed, burn_in=burn_in))
        print(f"\r  seed {i + 1}/{n_seeds}  ({time.perf_counter() - t0:.0f}s)", end="", flush=True)
    print()
    return results


def plot_density(results: list[RunResult], cfg: SimConfig, path: Path, title: str) -> None:
    d = np.stack([r.densities for r in results])  # (seeds, ticks + 1)
    t = np.arange(d.shape[1])
    fig, ax = plt.subplots(figsize=(9, 4.5))
    for row in d[:5]:
        ax.plot(t, row, lw=0.6, alpha=0.35, color="tab:green")
    lo, hi = np.percentile(d, [10, 90], axis=0)
    ax.fill_between(t, lo, hi, color="tab:green", alpha=0.2, label="10–90% of seeds")
    ax.plot(t, d.mean(axis=0), color="darkgreen", lw=2, label=f"mean of {len(results)} seeds")
    ax.axvline(cfg.experiment.burn_in, color="gray", ls=":", lw=1, label="burn-in end")
    ax.set(xlabel="tick", ylabel="tree density (fraction of cells)", ylim=(0, 1), title=title)
    ax.legend(loc="upper right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def plot_fire_sizes(sizes: np.ndarray, path: Path, title: str) -> None:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.5))

    # Left: histogram with LOG-SPACED bins, divided by bin width so bins are comparable.
    # Equal-width bins would put almost everything in the first bin and hide the tail.
    bins = np.unique(np.logspace(0, np.log10(sizes.max() + 1), 30).astype(int))
    counts, edges = np.histogram(sizes, bins=bins)
    widths = np.diff(edges)
    centers = np.sqrt(edges[:-1] * edges[1:])
    pdf = counts / (widths * counts.sum())
    keep = counts > 0
    ax1.loglog(centers[keep], pdf[keep], "o", color="tab:red")
    ax1.set(xlabel="fire size (cells burned)", ylabel="probability density",
            title="Fire size distribution (log-log)")
    ax1.grid(alpha=0.3, which="both")

    # Right: CCDF, P(size >= s). No binning choices at all, so it's the most honest view.
    s = np.sort(sizes)
    ccdf = 1.0 - np.arange(len(s)) / len(s)
    ax2.loglog(s, ccdf, color="tab:red")
    ax2.set(xlabel="fire size s", ylabel="P(size ≥ s)", title="Complementary CDF")
    ax2.grid(alpha=0.3, which="both")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run many seeds and plot density + fire sizes")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--seeds", type=int, help="overrides experiment.n_seeds")
    ap.add_argument("--ticks", type=int, help="overrides experiment.ticks")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="override any config value, e.g. --set wind.strength=0.9 (repeatable)")
    ap.add_argument("--tag", default="", help="suffix for output file names")
    args = ap.parse_args()

    cfg = apply_overrides(load_config(args.config), args.set)
    e = cfg.experiment
    n_seeds, ticks = args.seeds or e.n_seeds, args.ticks or e.ticks
    out = Path(e.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_{args.tag}" if args.tag else ""

    r, m, w = cfg.rates, cfg.moisture, cfg.wind
    title = (f"p_grow={r.p_grow} p_lightning={r.p_lightning} p_spread={r.p_spread} "
             f"moisture={m.mean}±{m.variation} wind→{w.blows_toward} {w.strength}")
    print(f"Running {n_seeds} seeds x {ticks} ticks  [{title}]")
    results = run_many(cfg, n_seeds, ticks, e.burn_in)

    sizes = np.array([s for res in results for s in res.fire_sizes])
    plot_density(results, cfg, out / f"density{suffix}.png", title)
    if len(sizes):
        plot_fire_sizes(sizes, out / f"fire_sizes{suffix}.png", title)

    steady = np.stack([res.densities[e.burn_in:] for res in results])
    summary = {
        "settings": title,
        "seeds": [res.seed for res in results],
        "ticks": ticks,
        "n_fires": int(len(sizes)),
        "mean_fire_size": float(sizes.mean()) if len(sizes) else 0.0,
        "median_fire_size": float(np.median(sizes)) if len(sizes) else 0.0,
        "largest_fire": int(sizes.max()) if len(sizes) else 0,
        "share_of_fires_size_1": float((sizes == 1).mean()) if len(sizes) else 0.0,
        "mean_density_after_burn_in": float(steady.mean()),
    }
    (out / f"summary{suffix}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "seeds"}, indent=2))
    print(f"Plots written to {out.resolve()}/")


if __name__ == "__main__":
    main()
