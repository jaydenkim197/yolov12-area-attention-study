"""Recompute descriptive study checks from the committed CSV/JSON artifacts."""
import csv
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
A = ROOT / "adaptive/results"
C = ROOT / "cross-area/results"


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def close(a, b, tolerance=1e-7):
    if abs(a - b) > tolerance:
        raise ValueError(f"Inconsistent values: {a} versus {b}")


def main():
    sets = {}
    for name, count in (("dev", 500), ("full", 5000), ("pilot", 100), ("selector_train", 2000)):
        ids = list(map(int, (A / "image_ids" / f"{name}_image_ids.txt").read_text().split()))
        if len(ids) != count or len(set(ids)) != count:
            raise ValueError(f"Unexpected split size or duplicate: {name}")
        sets[name] = set(ids)
    if not sets["pilot"] <= sets["full"] or any(
        sets[x] & sets[y] for x, y in (("dev", "full"), ("dev", "selector_train"), ("full", "selector_train"))
    ):
        raise ValueError("Unexpected split overlap")

    summary = json.loads((A / "selector_training_summary.json").read_text())
    history = json.loads((A / "selector_training_history.json").read_text())
    best = summary["best"]
    close(best["dev_selected_mean_cost"], min(r["dev_selected_mean_cost"] for r in history))
    learned = next(r for r in rows(A / "learned_selector_results.csv") if r["method"] == "Learned selector")
    area_counts = {l: int(learned[f"l{l}_count"]) for l in (2, 4, 8)}
    if sum(area_counts.values()) != 5000:
        raise ValueError("Routing counts do not cover val2017")
    scores = sum(count * (1600 ** 2 // l) for l, count in area_counts.items()) / 5000
    print("Split checks passed; pilot is intentionally a subset of val2017.")
    print(f"Selector dev accuracy: {best['dev_route_accuracy']:.2%}; majority-label baseline: "
          f"{max(summary['dev_target_area_counts'].values()) / summary['dev_count']:.2%}")
    print(f"Selector score count/head/block: {scores:,.0f}; vs G4: {scores / 640000 - 1:+.2%}")
    print(f"Selected dev cost: {best['dev_selected_mean_cost']:.6f}; "
          f"oracle: {summary['dev_oracle_mean_cost']:.6f}")

    ap = rows(C / "val2017-comparison.csv")
    baseline = float(next(r for r in ap if r["arm"] == "G4")["map_pct"])
    boundary = {(r["model"], r["cohort"], r["size"]): r
                for r in rows(C / "val2017-boundary-recall.csv")}
    sizes = ("small", "medium", "large")
    def get(model, cohort, size, field):
        return float(boundary[model, cohort, size][field])

    weights = {s: get("G4", "all", s, "ground_truth") / get("G4", "all", "all", "ground_truth")
               for s in sizes}
    close(sum(weights.values()), 1)
    def standardized(model, cohort):
        return 100 * sum(w * get(model, cohort, s, "mean_recall50_95") for s, w in weights.items())

    print("Size-standardization weights:", weights)
    for cohort in ("boundary", "non_boundary"):
        print(cohort, {s: get("G4", cohort, s, "ground_truth") / get("G4", cohort, "all", "ground_truth")
                       for s in sizes})
    print("model,AP_delta_pp,boundary_TP50_delta,nonboundary_TP50_delta,boundary_small_TP50_delta,"
          "standardized_boundary_recall_delta_pp,standardized_nonboundary_recall_delta_pp")
    for row in ap:
        model = row["arm"]
        delta = float(row["map_pct"]) - baseline
        close(delta, float(row["map_vs_g4_pp"]))
        for cohort in ("all", "boundary", "non_boundary"):
            for field in ("ground_truth", "matched_at_50", "matched_at_75"):
                close(sum(get(model, cohort, s, field) for s in sizes), get(model, cohort, "all", field))
        for size in (*sizes, "all"):
            for field in ("ground_truth", "matched_at_50", "matched_at_75"):
                close(get(model, "boundary", size, field) + get(model, "non_boundary", size, field),
                      get(model, "all", size, field))
        def tp_delta(cohort, size):
            return int(get(model, cohort, size, "matched_at_50") - get("G4", cohort, size, "matched_at_50"))
        print(f"{model},{delta:.6f},{tp_delta('boundary', 'all')},{tp_delta('non_boundary', 'all')},"
              f"{tp_delta('boundary', 'small')},"
              f"{standardized(model, 'boundary') - standardized('G4', 'boundary'):.6f},"
              f"{standardized(model, 'non_boundary') - standardized('G4', 'non_boundary'):.6f}")


if __name__ == "__main__":
    main()
