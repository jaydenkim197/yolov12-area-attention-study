"""Render the measured Cross-Area pilot results and differences from G4."""

import argparse
import csv
import json
import math
from pathlib import Path
from typing import NamedTuple


class Metric(NamedTuple):
    label: str
    path: tuple[str, ...]
    unit: str
    delta_unit: str
    scale: float
    decimals: int


ARMS = ("G4", "AvgPool", "MaxPool")
METRICS = (
    Metric("mAP50–95", ("metrics", "map"), "%", "%p", 100, 4),
    Metric("AP Small", ("metrics", "ap_small"), "%", "%p", 100, 4),
    Metric("AP Medium", ("metrics", "ap_medium"), "%", "%p", 100, 4),
    Metric("AP Large", ("metrics", "ap_large"), "%", "%p", 100, 4),
    Metric("Forward p50", ("forward", "p50_ms"), "ms", "ms", 1, 4),
    Metric("Forward p95", ("forward", "p95_ms"), "ms", "ms", 1, 4),
    Metric("End-to-end p50", ("end_to_end", "p50_ms"), "ms", "ms", 1, 4),
    Metric("End-to-end p95", ("end_to_end", "p95_ms"), "ms", "ms", 1, 4),
    Metric("Forward peak memory", ("forward", "peak_memory_mib"), "MiB", "MiB", 1, 3),
    Metric("End-to-end peak memory", ("end_to_end", "peak_memory_mib"), "MiB", "MiB", 1, 3),
    Metric("Parameters", ("parameters",), "개", "개", 1, 0),
    Metric("FLOPs", ("flops",), "GFLOPs", "GFLOPs", 1e-9, 6),
)


def metric_value(arm, metric):
    value = arm
    for key in metric.path:
        value = value.get(key)
        if value is None:
            return None
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise ValueError(f"{arm['name']} has an invalid {metric.label} value: {value!r}")
    if metric.unit == "%" and value == -1:
        return None  # COCOeval reports -1 when the requested AP is undefined.
    if value < 0 or (metric.unit == "%" and value > 1):
        raise ValueError(f"{arm['name']} has an out-of-range {metric.label}: {value}")
    return value * metric.scale


def write_report(summary_path):
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("parity", {}).get("passed") is not True:
        raise ValueError("원본 동등성 검사를 통과한 실험만 비교표를 만들 수 있습니다.")
    arms = {arm["name"]: arm for arm in summary["arms"]}
    if len(summary["arms"]) != len(ARMS) or set(arms) != set(ARMS):
        raise ValueError(f"Expected exactly one arm each for {', '.join(ARMS)}.")

    lines = [
        "# Cross-Area Attention 추론 파일럿 비교",
        "",
        "원본 G4 동등성 검사를 통과한 COCO100 실험입니다. 괄호 안은 G4 대비 상대 변화율입니다.",
        "",
        "| 지표 | G4 | AvgPool | Δ G4 | MaxPool | Δ G4 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    csv_rows = []
    for metric in METRICS:
        baseline = metric_value(arms["G4"], metric)
        base_text = "—" if baseline is None else f"{baseline:,.{metric.decimals}f} {metric.unit}"
        row = [metric.label, base_text]
        for name in ARMS:
            value = metric_value(arms[name], metric)
            delta = None if value is None or baseline is None else value - baseline
            relative = None if delta is None or baseline == 0 else delta / baseline * 100
            csv_rows.append((
                metric.label, name, metric.unit, value, baseline, metric.delta_unit,
                None if delta is None else round(delta, 12),
                None if relative is None else round(relative, 12),
            ))
            if name == "G4":
                continue
            value_text = "—" if value is None else f"{value:,.{metric.decimals}f} {metric.unit}"
            delta_text = "—" if delta is None else f"{delta:+,.{metric.decimals}f} {metric.delta_unit}"
            if relative is not None:
                delta_text += f" ({relative:+.3f}%)"
            row.extend((value_text, delta_text))
        lines.append(f"| {' | '.join(row)} |")

    lines.extend((
        "",
        "AP 차이는 퍼센트포인트(%p)로 표시했습니다. 정해지지 않은 값은 대시로 표시했습니다.",
        "",
        f"실행 환경, 동등성 검사, 반복 측정 및 FLOPs 산정 조건은 [{summary_path.name}]({summary_path.name})에 있습니다.",
        "",
    ))
    summary_path.with_name("comparison.md").write_text("\n".join(lines), encoding="utf-8")

    with summary_path.with_name("comparison.csv").open("w", encoding="utf-8-sig", newline="") as dst:
        writer = csv.writer(dst)
        writer.writerow((
            "metric", "arm", "unit", "value", "baseline_value", "delta_unit",
            "delta_vs_g4", "relative_delta_vs_g4_pct",
        ))
        writer.writerows(csv_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="Path to the verified pilot summary.json")
    args = parser.parse_args()
    write_report(args.summary)


if __name__ == "__main__":
    main()
