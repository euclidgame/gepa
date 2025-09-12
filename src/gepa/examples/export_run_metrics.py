import argparse
import csv
import os
from typing import Any

from gepa.core.state import GEPAState


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def export_discovered_programs_csv(state: GEPAState, out_dir: str) -> str:
    _ensure_dir(out_dir)
    csv_path = os.path.join(out_dir, "discovered_programs.csv")

    # Map discovered program index -> iteration when it was accepted
    program_to_iteration: dict[int, int] = {}
    for trace_rec in state.full_program_trace:
        if isinstance(trace_rec, dict) and "new_program_idx" in trace_rec:
            prog_idx = int(trace_rec["new_program_idx"])  # type: ignore[arg-type]
            iteration = int(trace_rec.get("i", 0))
            program_to_iteration[prog_idx] = iteration

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "program_idx",
            "iteration_discovered",
            "num_metric_calls_at_discovery",
            "avg_val_score",
            "parent_program_indices",
        ])

        for program_idx, score in enumerate(state.program_full_scores_val_set):
            iteration = program_to_iteration.get(program_idx, -1)
            calls = state.num_metric_calls_by_discovery[program_idx] if program_idx < len(state.num_metric_calls_by_discovery) else -1
            parents = state.parent_program_for_candidate[program_idx] if program_idx < len(state.parent_program_for_candidate) else []
            writer.writerow([
                program_idx,
                iteration,
                calls,
                score,
                ";".join("" if p is None else str(p) for p in parents),
            ])

    return csv_path


def export_iteration_trace_csv(state: GEPAState, out_dir: str) -> str:
    _ensure_dir(out_dir)
    csv_path = os.path.join(out_dir, "iteration_trace.csv")

    with open(csv_path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "iteration",
            "selected_program_candidate",
            "subsample_size",
            "subsample_score_sum_before",
            "subsample_score_sum_after",
            "accepted_new_program_idx",
        ])

        for rec in state.full_program_trace:
            if not isinstance(rec, dict):
                continue
            iteration = int(rec.get("i", -1))
            selected = rec.get("selected_program_candidate", None)
            subsample_scores_before = rec.get("subsample_scores", []) or []
            subsample_scores_after = rec.get("new_subsample_scores", []) or []
            accepted_prog = rec.get("new_program_idx", None)
            writer.writerow([
                iteration,
                selected if selected is not None else "",
                len(subsample_scores_before),
                sum(subsample_scores_before) if subsample_scores_before else "",
                sum(subsample_scores_after) if subsample_scores_after else "",
                accepted_prog if accepted_prog is not None else "",
            ])

    return csv_path


def export_plots(state: GEPAState, out_dir: str) -> list[str]:
    _ensure_dir(out_dir)
    plot_paths: list[str] = []

    try:
        import matplotlib.pyplot as plt  # type: ignore
    except Exception:
        # Matplotlib not available; skip plotting
        return plot_paths

    scores = list(state.program_full_scores_val_set)
    calls = [
        state.num_metric_calls_by_discovery[i] if i < len(state.num_metric_calls_by_discovery) else None
        for i in range(len(scores))
    ]

    # 1) Score vs program index
    try:
        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(range(len(scores)), scores, marker="o")
        ax.set_xlabel("Program discovery index")
        ax.set_ylabel("Avg val score")
        ax.set_title("Score vs Program Index")
        ax.grid(True, alpha=0.3)
        p = os.path.join(out_dir, "score_vs_program_index.png")
        fig.tight_layout()
        fig.savefig(p, dpi=160)
        plt.close(fig)
        plot_paths.append(p)
    except Exception:
        pass

    # 2) Score vs metric calls
    try:
        xs = [c for c in calls if c is not None]
        ys = [s for c, s in zip(calls, scores, strict=False) if c is not None]
        if xs and ys:
            fig, ax = plt.subplots(figsize=(7, 4))
            ax.plot(xs, ys, marker="o")
            ax.set_xlabel("Metric calls at discovery")
            ax.set_ylabel("Avg val score")
            ax.set_title("Score vs Metric Calls")
            ax.grid(True, alpha=0.3)
            p = os.path.join(out_dir, "score_vs_metric_calls.png")
            fig.tight_layout()
            fig.savefig(p, dpi=160)
            plt.close(fig)
            plot_paths.append(p)
    except Exception:
        pass

    # 3) Best-so-far curve vs program index
    try:
        best_so_far = []
        best_val = float("-inf")
        for s in scores:
            if s > best_val:
                best_val = s
            best_so_far.append(best_val)

        fig, ax = plt.subplots(figsize=(7, 4))
        ax.plot(range(len(best_so_far)), best_so_far, marker="o")
        ax.set_xlabel("Program discovery index")
        ax.set_ylabel("Best avg val score so far")
        ax.set_title("Best-So-Far Score")
        ax.grid(True, alpha=0.3)
        p = os.path.join(out_dir, "best_so_far.png")
        fig.tight_layout()
        fig.savefig(p, dpi=160)
        plt.close(fig)
        plot_paths.append(p)
    except Exception:
        pass

    return plot_paths


def main() -> None:
    parser = argparse.ArgumentParser(description="Export GEPA run metrics (CSV + plots) from run_dir")
    parser.add_argument("--run-dir", required=True, help="Path to directory containing gepa_state.bin")
    parser.add_argument("--out-dir", default=None, help="Output directory (defaults to <run-dir>/metrics_export)")
    args = parser.parse_args()

    run_dir: str = args.run_dir
    out_dir: str = args.out_dir or os.path.join(run_dir, "metrics_export")

    state = GEPAState.load(run_dir)

    discovered_csv = export_discovered_programs_csv(state, out_dir)
    iter_csv = export_iteration_trace_csv(state, out_dir)
    plots = export_plots(state, out_dir)

    print("Export complete:")
    print("  CSV:")
    print(f"    {discovered_csv}")
    print(f"    {iter_csv}")
    if plots:
        print("  Plots:")
        for p in plots:
            print(f"    {p}")
    else:
        print("  Plots: skipped (matplotlib not installed)")


if __name__ == "__main__":
    main()


