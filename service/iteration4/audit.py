"""Sample only after computing metrics for the full, ID-sorted test population."""


def sample_indices(n):
    m = min(n, 32)
    if m < 2:
        return list(range(m))
    return [i * (n - 1) // (m - 1) for i in range(m)]


def audit_summary(records, metric, flag):
    samples = [records[i] for i in sample_indices(len(records))]
    worst = min(samples, key=lambda r: (r[metric], r["user_id"]))
    return {"sample_size": len(samples), "flagged_count": sum(r[flag] for r in samples),
            "worst_user_id": worst["user_id"], "worst_" + metric: worst[metric],
            "samples": samples}
