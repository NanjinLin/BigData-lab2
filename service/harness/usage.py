"""Count provider-reported usage once per request, including any corrections."""
FIELDS = ("input_tokens", "output_tokens", "total_tokens")


def read_usage(response):
    usage = response.get("usage")
    if not isinstance(usage, dict):
        return None
    if any(type(usage.get(k)) is not int or usage[k] < 0 for k in FIELDS):
        return None
    if usage["total_tokens"] != usage["input_tokens"] + usage["output_tokens"]:
        return None
    return {key: usage[key] for key in FIELDS}


def totals(events):
    calls = [event for event in events if event["kind"] == "model"]
    measured = [call["usage"] for call in calls if call.get("usage") is not None]
    complete = bool(calls) and len(calls) == len(measured)
    return {"model_requests": len(calls), "measured_requests": len(measured),
            "business_calls": sum(e["kind"] == "business" for e in events),
            "program_calls": sum(e["kind"] == "program" for e in events),
            **{k: sum(row[k] for row in measured) if complete else None for k in FIELDS}}
