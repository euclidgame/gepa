import argparse
import json
import os
from collections import Counter
from statistics import mean


def load_jsonl(path: str):
    rows = []
    with open(path, "r") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
    return rows


def to_float(x):
    try:
        return float(x)
    except Exception:
        return None


def summarize_split(rows):
    j1_vals = []
    j2_vals = []
    for r in rows:
        v1 = to_float(r.get("points_judge_1"))
        v2 = to_float(r.get("points_judge_2"))
        if v1 is not None:
            j1_vals.append(v1)
        if v2 is not None:
            j2_vals.append(v2)

    def make_hist(vals):
        # Use string keys for stable JSON; sort numerically for printing
        c = Counter(vals)
        items = sorted(((float(k), v) for k, v in c.items()), key=lambda t: t[0])
        return {str(k): v for k, v in items}

    split_stats = {
        "count": len(rows),
        "judge_1": {
            "n": len(j1_vals),
            "mean": float(mean(j1_vals)) if j1_vals else None,
            ">=5_frac": (sum(1 for v in j1_vals if v >= 5.0) / len(j1_vals)) if j1_vals else None,
            "hist": make_hist(j1_vals),
        },
        "judge_2": {
            "n": len(j2_vals),
            "mean": float(mean(j2_vals)) if j2_vals else None,
            ">=5_frac": (sum(1 for v in j2_vals if v >= 5.0) / len(j2_vals)) if j2_vals else None,
            "hist": make_hist(j2_vals),
        },
    }

    # Combined average distribution (when both present)
    avg_vals = []
    for v1, v2 in zip(j1_vals, j2_vals):
        # This assumes order alignment from same rows list; safer approach: recompute per-row
        pass
    avg_vals = []
    for r in rows:
        v1 = to_float(r.get("points_judge_1"))
        v2 = to_float(r.get("points_judge_2"))
        if v1 is not None and v2 is not None:
            avg_vals.append((v1 + v2) / 2.0)

    split_stats["avg"] = {
        "n": len(avg_vals),
        "mean": float(mean(avg_vals)) if avg_vals else None,
        ">=5_frac": (sum(1 for v in avg_vals if v >= 5.0) / len(avg_vals)) if avg_vals else None,
        "hist": make_hist(avg_vals),
    }

    return split_stats


def main():
    parser = argparse.ArgumentParser(description="Compute judge grade distributions for a dataset dir with train/val/test.jsonl")
    parser.add_argument("--dataset-dir", required=True, help="Path to directory containing train/val/test.jsonl")
    parser.add_argument("--out", default="grade_stats.json", help="Output JSON filename (written inside dataset dir)")
    parser.add_argument("--plot", action="store_true", help="Generate distribution plots as PNGs")
    parser.add_argument("--plots-out-dir", default=None, help="Directory to save plots (defaults to dataset dir)")
    parser.add_argument("--unified-plots", action="store_true", help="Also generate unified plots overlaying train/val/test")
    args = parser.parse_args()

    d = args.dataset_dir
    splits = {}
    split_rows: dict[str, list[dict]] = {}
    for name in ["train", "val", "test"]:
        path = os.path.join(d, f"{name}.jsonl")
        if not os.path.exists(path):
            splits[name] = {"error": f"missing {path}"}
            continue
        rows = load_jsonl(path)
        split_rows[name] = rows
        splits[name] = summarize_split(rows)

    out_path = os.path.join(d, args.out)
    with open(out_path, "w") as f:
        json.dump(splits, f, indent=2, ensure_ascii=False)

    def print_histogram(title: str, stats: dict):
        if not stats or stats.get("n", 0) == 0:
            print(f"  {title}: n=0")
            return
        n = stats["n"]
        hist = stats.get("hist", {})
        # Convert keys back to floats for sorting
        try:
            items = sorted(((float(k), v) for k, v in hist.items()), key=lambda t: t[0])
        except Exception:
            items = list(hist.items())
        print(f"  {title}: n={n}, mean={stats.get('mean')}, >=5_frac={stats.get('>=5_frac')}")
        for k, v in items:
            frac = v / n if n else 0.0
            print(f"    {k}: {v} ({frac:.2%})")

    # Also print detailed distributions to stdout
    for name in ["train", "val", "test"]:
        s = splits.get(name, {})
        if "error" in s:
            print(name, "->", s["error"])
            continue
        print(f"{name}: count={s['count']}")
        print_histogram("judge_1", s.get("judge_1", {}))
        print_histogram("judge_2", s.get("judge_2", {}))
        print_histogram("avg", s.get("avg", {}))

    # Optional plotting
    if args.plot:
        try:
            import matplotlib.pyplot as plt  # type: ignore
        except Exception as e:
            print("matplotlib not available, skipping plots:", e)
            return

        out_dir = args.plots_out_dir or d
        os.makedirs(out_dir, exist_ok=True)

        def collect_vals(rows: list[dict]):
            def to_float(x):
                try:
                    return float(x)
                except Exception:
                    return None
            j1 = []
            j2 = []
            avg = []
            for r in rows:
                v1 = to_float(r.get("points_judge_1"))
                v2 = to_float(r.get("points_judge_2"))
                if v1 is not None:
                    j1.append(v1)
                if v2 is not None:
                    j2.append(v2)
                if v1 is not None and v2 is not None:
                    avg.append((v1 + v2) / 2.0)
            return j1, j2, avg

        def plot_dist(vals: list[float], title: str, out_path: str):
            if not vals:
                return
            # Bucket by unique values
            from collections import Counter
            cnt = Counter(vals)
            xs = sorted(cnt.keys())
            ys = [cnt[x] for x in xs]
            total = sum(ys)
            plt.figure(figsize=(6, 4))
            plt.bar([str(x) for x in xs], ys, color="#4C78A8")
            plt.title(title)
            plt.xlabel("score")
            plt.ylabel("count (and %)" )
            # Add percentage labels
            for i, (x, y) in enumerate(zip(xs, ys)):
                pct = 100.0 * y / total if total else 0.0
                plt.text(i, y, f"{y}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=8)
            plt.tight_layout()
            plt.savefig(out_path, dpi=150)
            plt.close()

        for name in ["train", "val", "test"]:
            rows = split_rows.get(name, [])
            if not rows:
                continue
            j1, j2, avg = collect_vals(rows)
            plot_dist(j1, f"{name} – judge_1", os.path.join(out_dir, f"{name}_judge1_hist.png"))
            plot_dist(j2, f"{name} – judge_2", os.path.join(out_dir, f"{name}_judge2_hist.png"))
            plot_dist(avg, f"{name} – avg(j1,j2)", os.path.join(out_dir, f"{name}_avg_hist.png"))

        if args.unified_plots:
            def unified_plot(key: str, title: str, out_name: str):
                # key in {"judge_1","judge_2","avg"}
                import matplotlib.pyplot as plt  # type: ignore
                # Build value sets
                def get_vals(rows):
                    def tf(x):
                        try:
                            return float(x)
                        except Exception:
                            return None
                    if key == "avg":
                        vals = []
                        for r in rows:
                            v1 = tf(r.get("points_judge_1"))
                            v2 = tf(r.get("points_judge_2"))
                            if v1 is not None and v2 is not None:
                                vals.append((v1 + v2) / 2.0)
                        return vals
                    elif key == "judge_1":
                        return [tf(r.get("points_judge_1")) for r in rows if tf(r.get("points_judge_1")) is not None]
                    else:
                        return [tf(r.get("points_judge_2")) for r in rows if tf(r.get("points_judge_2")) is not None]

                series = {
                    "train": get_vals(split_rows.get("train", [])),
                    "val": get_vals(split_rows.get("val", [])),
                    "test": get_vals(split_rows.get("test", [])),
                }

                # Gather unique sorted bins from all splits
                from collections import Counter
                all_vals = sorted(set(v for vs in series.values() for v in vs))
                if not all_vals:
                    return
                colors = {"train": "#4C78A8", "val": "#F58518", "test": "#54A24B"}
                width = 0.25
                idx = list(range(len(all_vals)))
                plt.figure(figsize=(8, 4))
                for i, (name, vals) in enumerate(series.items()):
                    cnt = Counter(vals)
                    ys = [cnt.get(x, 0) for x in all_vals]
                    # Shift bars for grouped look
                    xs = [j + (i - 1) * width for j in idx]
                    plt.bar(xs, ys, width=width, label=name, color=colors.get(name, None))
                    # Optionally add percentages on top of bars for the latest series
                plt.xticks(idx, [str(x) for x in all_vals])
                plt.title(title)
                plt.xlabel("score")
                plt.ylabel("count")
                plt.legend()
                plt.tight_layout()
                plt.savefig(os.path.join(out_dir, out_name), dpi=150)
                plt.close()

            unified_plot("judge_1", "Judge 1 – train/val/test", "unified_judge1_hist.png")
            unified_plot("judge_2", "Judge 2 – train/val/test", "unified_judge2_hist.png")
            unified_plot("avg", "Average (J1,J2) – train/val/test", "unified_avg_hist.png")


if __name__ == "__main__":
    main()


