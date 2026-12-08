"""Render COCO100 spatial pooling comparisons from a verified run summary."""

import argparse
import csv
import json
import math
from pathlib import Path

from report_results import METRICS, Metric, metric_value


ARMS = ("G4", "AvgPool", "SpatialAvgPool")
EXPECTED_OTHER_REPS = {"AvgPool": 3, "SpatialAvgPool": 12}
EXPECTED_KEYS = {"AvgPool": 404, "SpatialAvgPool": 416}
DETECTOR_METRICS = tuple(
    metric
    for metric in METRICS
    if metric.path in (("metrics", "map"), ("metrics", "ap_small"))
    or metric.path[0] in ("forward", "end_to_end") and metric.path[1] in ("p50_ms", "p95_ms")
)
ATTENTION_METRICS = (
    Metric("타 영역 대표 token 수", ("attention", "other_rep_count"), "개", "개", 1, 0),
    Metric("타 영역 Attention 총합", ("attention", "other_attention_mass_mean"), "%", "%p", 100, 4),
    Metric("타 영역 token당 평균", ("attention", "other_attention_per_token_mean"), "%", "%p", 100, 4),
    Metric("균등 배분 총합", ("attention", "uniform_other_attention_mass"), "%", "%p", 100, 4),
    Metric("균등 배분 token당", ("attention", "uniform_per_token_mass"), "%", "%p", 100, 4),
    Metric("관측 총합 / 균등 총합", ("attention", "other_attention_vs_uniform"), "배", "배", 1, 4),
)
G4_ZERO_ATTENTION = {"other_rep_count", "other_attention_mass_mean", "uniform_other_attention_mass"}


def read_arms(summary_path):
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if summary.get("parity", {}).get("passed") is not True:
        raise ValueError("G4 동등성 검사를 통과한 실험만 비교표를 만들 수 있습니다.")
    arms = {arm["name"]: arm for arm in summary["arms"]}
    if len(summary["arms"]) != len(ARMS) or set(arms) != set(ARMS):
        raise ValueError(f"Expected exactly one arm each for {', '.join(ARMS)}.")
    for arm in arms.values():
        for metric in DETECTOR_METRICS:
            if metric_value(arm, metric) is None:
                raise ValueError(f"{arm['name']} is missing {metric.label}")
    for name in EXPECTED_OTHER_REPS:
        arm = arms[name]
        for metric in ATTENTION_METRICS:
            if metric_value(arm, metric) is None:
                raise ValueError(f"{name} is missing {metric.label}")
        observed = arm["attention"]
        count = EXPECTED_OTHER_REPS[name]
        keys = EXPECTED_KEYS[name]
        mass = observed["other_attention_mass_mean"]
        uniform_mass = count / keys
        expected = {
            "other_rep_count": count,
            "other_attention_per_token_mean": mass / count,
            "uniform_other_attention_mass": uniform_mass,
            "uniform_per_token_mass": 1 / keys,
            "other_attention_vs_uniform": mass / uniform_mass,
        }
        if any(
            not math.isclose(observed[field], value, rel_tol=1e-5, abs_tol=1e-8)
            for field, value in expected.items()
        ):
            raise ValueError(f"{name} has inconsistent attention counts or uniform baselines")
    return arms


def format_value(value, metric, *, delta=False):
    if value is None:
        return "—"
    unit = metric.delta_unit if delta else metric.unit
    return f"{value:{'+' if delta else ''},.{metric.decimals}f} {unit}"


def get_value(arm, metric):
    if arm["name"] == "G4" and metric.path[0] == "attention":
        return 0 if metric.path[1] in G4_ZERO_ATTENTION else None
    return metric_value(arm, metric)


def difference(value, baseline):
    return None if value is None or baseline is None else value - baseline


def relative_difference(value, baseline):
    delta = difference(value, baseline)
    return None if delta is None or baseline == 0 else 100 * delta / baseline


def write_report(summary_path):
    arms = read_arms(summary_path)
    lines = [
        "# Spatial Average Pooling 비교",
        "",
        "같은 COCO100 입력으로 G4, 영역당 대표 token 1개의 AvgPool, "
        "projection 이후 2×2 구획에서 영역당 대표 token 4개를 만드는 SpatialAvgPool을 비교했습니다.",
        "",
        "## 정확도와 지연시간",
        "",
        "| 지표 | G4 | AvgPool | SpatialAvgPool | Spatial − G4 | Spatial − AvgPool |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    csv_rows = []
    for section, metrics in (("detector", DETECTOR_METRICS), ("attention", ATTENTION_METRICS)):
        if section == "attention":
            lines.extend((
                "",
                "## 타 영역 대표 token의 Attention",
                "",
                "관측값은 각 실험군의 실행 중 수집한 Softmax 비중입니다. 타 영역 총합은 자기 영역을 제외한 "
                "대표 token에 할당된 비중의 합입니다. token당 평균은 총합을 타 영역 대표 token 수로 나눈 값입니다.",
                "",
                "| 지표 | G4 | AvgPool | SpatialAvgPool |",
                "|---|---:|---:|---:|",
            ))
        for metric in metrics:
            values = {name: get_value(arms[name], metric) for name in ARMS}
            row = [metric.label, *(format_value(values[name], metric) for name in ARMS)]
            if section == "detector":
                row.extend(
                    format_value(difference(values["SpatialAvgPool"], values[name]), metric, delta=True)
                    for name in ("G4", "AvgPool")
                )
            lines.append(f"| {' | '.join(row)} |")
            for name, value in values.items():
                csv_rows.append((
                    section, metric.label, name, metric.unit, value, metric.delta_unit,
                    difference(value, values["G4"]), relative_difference(value, values["G4"]),
                    difference(value, values["AvgPool"]), relative_difference(value, values["AvgPool"]),
                ))
    lines.extend((
        "",
        "균등 기준은 한 Query가 참조하는 모든 Key에 같은 가중치를 준 경우입니다. "
        "AvgPool은 3/404, SpatialAvgPool은 12/416을 타 영역 총합 기준으로 사용합니다. "
        "G4는 타 영역 대표 token 0개로 총합이 0이며, token당 값과 균등 총합 대비 비율은 정의되지 않습니다.",
        "",
        f"동등성 검사, 환경 및 반복 측정값은 [{summary_path.name}]({summary_path.name})에 있습니다.",
        "",
    ))
    summary_path.with_name("comparison.md").write_text("\n".join(lines), encoding="utf-8")
    with summary_path.with_name("comparison.csv").open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow((
            "section", "metric", "arm", "unit", "value", "delta_unit",
            "delta_vs_g4", "relative_delta_vs_g4_pct", "delta_vs_avg_pool", "relative_delta_vs_avg_pool_pct",
        ))
        writer.writerows(csv_rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("summary", type=Path, help="Path to the verified spatial summary.json")
    write_report(parser.parse_args().summary)


if __name__ == "__main__":
    main()
