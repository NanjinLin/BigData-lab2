"""Tabulate existing reports only. This module never invokes a business tool."""
from .dataset import TARGETS

FIELDS = {
    "pca": ("dimensions", "compression_ratio", "test_retention", "test_rmse", "acceptance"),
    "kmeans": ("k", "validation_silhouette", "test_silhouette", "mean_squared_distance"),
}


def summary_row(report):
    """Project one full tool result onto the fields used in the comparison."""
    algorithm = report["algorithm"]
    worst = "worst_retained" if algorithm == "pca" else "worst_silhouette"
    flag = "fallback_candidates" if algorithm == "pca" else "needs_review"
    audit = report.get("audit", {})
    return {"genre": report["genre"], **report["sizes"],
            **{field: report.get(field) for field in FIELDS[algorithm]},
            flag: audit.get("flagged_count"), "sample_size": audit.get("sample_size"),
            "worst_user_id": audit.get("worst_user_id"), worst: audit.get(worst),
            "status": report["status"], "reason": report.get("reason"),
            "experiment_id": report["experiment_id"]}


def summary_rows(reports):
    """Return ten ordered rows, retaining any unavailable results and reasons."""
    if tuple(r["genre"] for r in reports) != TARGETS:
        raise ValueError("必须按实验顺序提供十种类型的单次报告，不能重复或遗漏。")
    for key in ("algorithm", "dataset_id", "split_sha256", "implementation_sha256", "versions"):
        if any(r[key] != reports[0][key] for r in reports):
            raise ValueError(f"报告中 {key} 不一致。")
    return [summary_row(report) for report in reports]
