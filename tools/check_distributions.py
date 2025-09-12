#!/usr/bin/env python3
import os
import json
import math
from collections import Counter

DATASET_DIR = "/root/projects/gepa/runs/opc/dataset"
VAL_PATH = os.path.join(DATASET_DIR, "val.jsonl")
TEST_PATH = os.path.join(DATASET_DIR, "test.jsonl")


def read_jsonl(path):
    records = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj = json.loads(line)
                records.append(obj)
            except json.JSONDecodeError:
                continue
    return records


SCORE_KEY_CANDIDATES = [
    "score",
    "grade",
    "reward",
    "metrics.score",
    "metrics.grade",
]

MODEL_KEY_CANDIDATES = [
    "model_id",
    "modelId",
    "model",
    "generator_model",
    "generator.model_id",
]


def get_nested(d, dotted_key):
    cur = d
    for k in dotted_key.split("."):
        if isinstance(cur, dict) and k in cur:
            cur = cur[k]
        else:
            return None
    return cur


def autodiscover_keys(sample_records, key_candidates):
    present = []
    for key in key_candidates:
        for r in sample_records:
            v = get_nested(r, key)
            if v is not None:
                present.append(key)
                break
    return present


def extract_fields(records):
    # discover plausible keys using a small sample to avoid scanning entire file unnecessarily
    sample = records[: min(200, len(records))]
    score_keys = autodiscover_keys(sample, SCORE_KEY_CANDIDATES)
    model_keys = autodiscover_keys(sample, MODEL_KEY_CANDIDATES)

    scores = []
    model_ids = []
    for r in records:
        sv = None
        for k in score_keys:
            v = get_nested(r, k)
            if v is not None:
                sv = v
                break
        if sv is not None:
            # OPC datasets often store score as a list[int]; take the first element
            try:
                if isinstance(sv, list) and len(sv) > 0:
                    scores.append(float(sv[0]))
                elif isinstance(sv, (int, float)):
                    scores.append(float(sv))
                else:
                    # try to coerce strings like "0" or "1"
                    scores.append(float(str(sv)))
            except (TypeError, ValueError):
                pass

        mv = None
        for k in model_keys:
            v = get_nested(r, k)
            if v is not None:
                mv = v
                break
        if mv is not None:
            model_ids.append(str(mv))

    return scores, model_ids


def safe_quantiles(values, probs):
    if not values:
        return [float("nan")] * len(probs)
    arr = sorted(values)
    n = len(arr)
    out = []
    for p in probs:
        if p <= 0:
            out.append(arr[0])
            continue
        if p >= 1:
            out.append(arr[-1])
            continue
        # linear interpolation between closest ranks
        idx = p * (n - 1)
        low = int(math.floor(idx))
        high = int(math.ceil(idx))
        if low == high:
            out.append(arr[low])
        else:
            frac = idx - low
            out.append(arr[low] * (1 - frac) + arr[high] * frac)
    return out


def summary_stats(values):
    n = len(values)
    if n == 0:
        return {
            "n": 0,
            "mean": float("nan"),
            "std": float("nan"),
            "min": float("nan"),
            "q25": float("nan"),
            "median": float("nan"),
            "q75": float("nan"),
            "max": float("nan"),
        }
    mean = sum(values) / n
    var = sum((v - mean) ** 2 for v in values) / (n - 1) if n > 1 else 0.0
    q25, med, q75 = safe_quantiles(values, [0.25, 0.5, 0.75])
    return {
        "n": n,
        "mean": mean,
        "std": math.sqrt(var),
        "min": min(values),
        "q25": q25,
        "median": med,
        "q75": q75,
        "max": max(values),
    }


def ks_two_sample(x, y):
    """Compute two-sample KS statistic and p-value (asymptotic approx if SciPy absent)."""
    try:
        from scipy.stats import ks_2samp  # type: ignore

        res = ks_2samp(x, y, alternative="two-sided", mode="asymp")
        return float(res.statistic), float(res.pvalue), "scipy"
    except Exception:
        pass

    # manual implementation
    n = len(x)
    m = len(y)
    if n == 0 or m == 0:
        return float("nan"), float("nan"), "manual"
    x_sorted = sorted(x)
    y_sorted = sorted(y)
    i = 0
    j = 0
    d = 0.0
    while i < n and j < m:
        xv = x_sorted[i]
        yv = y_sorted[j]
        if xv <= yv:
            xv0 = xv
            while i < n and x_sorted[i] == xv0:
                i += 1
        else:
            yv0 = yv
            while j < m and y_sorted[j] == yv0:
                j += 1
        fx = i / n
        fy = j / m
        d = max(d, abs(fx - fy))

    # ensure tail ends are considered
    d = max(d, abs(1.0 - j / m))
    d = max(d, abs(i / n - 1.0))

    # asymptotic p-value via series expansion
    en = math.sqrt(n * m / (n + m))
    if en == 0:
        return d, float("nan"), "manual"
    lam = (en + 0.12 + 0.11 / en) * d
    # p = 2 * sum_{k=1..inf} (-1)^{k-1} exp(-2 k^2 lam^2)
    p = 0.0
    k = 1
    while k < 100000:
        term = 2.0 * ((-1) ** (k - 1)) * math.exp(-2.0 * (k * k) * (lam * lam))
        p += term
        if abs(term) < 1e-10:
            break
        k += 1
    p = max(0.0, min(1.0, p))
    return d, p, "manual"


def chi_square_2xk(table_counts):
    """Return (chi2, pvalue, dof, method). table_counts is [[row1...], [row2...]]."""
    try:
        from scipy.stats import chi2_contingency  # type: ignore

        chi2, p, dof, _ = chi2_contingency(table_counts, correction=False)
        return float(chi2), float(p), int(dof), "scipy"
    except Exception:
        pass

    # Fallback: compute statistic and dof only, no p-value without SciPy
    r = len(table_counts)
    c = len(table_counts[0]) if r > 0 else 0
    totals_row = [sum(table_counts[i][j] for i in range(r)) for j in range(c)]
    totals_col = [sum(table_counts[i]) for i in range(r)]
    grand = sum(totals_col)
    if grand == 0:
        return float("nan"), float("nan"), max(0, r - 1) * max(0, c - 1), "manual"
    chi2 = 0.0
    for i in range(r):
        for j in range(c):
            expected = totals_col[i] * totals_row[j] / grand
            if expected > 0:
                chi2 += (table_counts[i][j] - expected) ** 2 / expected
    dof = (r - 1) * (c - 1)
    return chi2, float("nan"), dof, "manual"


def main():
    print("Loading datasets from:", DATASET_DIR)
    val_records = read_jsonl(VAL_PATH)
    test_records = read_jsonl(TEST_PATH)
    val_scores, val_models = extract_fields(val_records)
    test_scores, test_models = extract_fields(test_records)
    print(f"val: n={len(val_records)} rows, scores={len(val_scores)}, model_id={len(val_models)}")
    print(f"test: n={len(test_records)} rows, scores={len(test_scores)}, model_id={len(test_models)}")

    # Model ID distribution comparison
    print("\n=== model_id distribution ===")
    val_counts = Counter(val_models)
    test_counts = Counter(test_models)
    all_models = sorted(set(val_counts) | set(test_counts))
    val_total = sum(val_counts.values()) or 1
    test_total = sum(test_counts.values()) or 1
    print("model_id\tval_count\tval_prop\ttest_count\ttest_prop\tdiff_prop")
    l1 = 0.0
    max_abs_diff = 0.0
    table = [[], []]
    for mid in all_models:
        vc = val_counts.get(mid, 0)
        tc = test_counts.get(mid, 0)
        vp = vc / val_total
        tp = tc / test_total
        diff = tp - vp
        l1 += abs(diff)
        max_abs_diff = max(max_abs_diff, abs(diff))
        table[0].append(vc)
        table[1].append(tc)
        print(f"{mid}\t{vc}\t{vp:.4f}\t{tc}\t{tp:.4f}\t{diff:+.4f}")
    chi2, p_chi, dof, method = chi_square_2xk(table)
    print(f"L1 distance between props: {l1:.4f}")
    print(f"Max abs prop diff: {max_abs_diff:.4f}")
    if math.isfinite(chi2):
        if math.isfinite(p_chi):
            print(f"Chi-square (2xK): chi2={chi2:.4f}, dof={dof}, p={p_chi:.4g} ({method})")
        else:
            print(f"Chi-square (2xK): chi2={chi2:.4f}, dof={dof} (p requires SciPy)")
    else:
        print("Chi-square: not available (empty table)")

    # Score distribution comparison
    print("\n=== score distribution ===")
    vs = summary_stats(val_scores)
    ts = summary_stats(test_scores)
    print("val stats:", vs)
    print("test stats:", ts)
    # Frequency tables for discrete scores (common in OPC)
    vfreq = Counter(val_scores)
    tfreq = Counter(test_scores)
    all_scores = sorted(set(vfreq) | set(tfreq))
    if all_scores:
        print("score\tval_count\tval_prop\ttest_count\ttest_prop\tdiff_prop")
        vtot = sum(vfreq.values()) or 1
        ttot = sum(tfreq.values()) or 1
        for sc in all_scores:
            vc = vfreq.get(sc, 0)
            tc = tfreq.get(sc, 0)
            vp = vc / vtot
            tp = tc / ttot
            print(f"{sc}\t{vc}\t{vp:.4f}\t{tc}\t{tp:.4f}\t{(tp-vp):+.4f}")
    d, p_ks, method = ks_two_sample(test_scores, val_scores)
    if math.isfinite(d):
        if math.isfinite(p_ks):
            print(f"KS two-sample: D={d:.4f}, p={p_ks:.4g} ({method})")
        else:
            print(f"KS two-sample: D={d:.4f} (p requires SciPy)")
    else:
        print("KS two-sample: not available (empty samples)")

    print("\nDone.")


if __name__ == "__main__":
    main()


