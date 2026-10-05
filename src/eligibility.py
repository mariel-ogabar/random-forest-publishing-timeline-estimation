# src/eligibility.py
import yaml
from pathlib import Path
from registry import registry

POLICY = yaml.safe_load(Path("config/retrain_policy.yaml").read_text())


def policy_for(model_name: str) -> dict:
    merged = dict(POLICY["defaults"])
    merged.update(POLICY["models"].get(model_name, {}))
    return merged


def should_retrain(model_name: str, real_record_count: int) -> tuple[bool, str]:
    policy = policy_for(model_name)
    active = registry.get_active(model_name)

    if active is None:
        if real_record_count >= policy["min_new_real_records"]:
            return True, "no active model yet and floor met"
        return False, f"only {real_record_count} real records, need {policy['min_new_real_records']}"

    prev_real = active["real_record_count"] or 0
    if prev_real == 0:
        growth_pct = 100 if real_record_count > 0 else 0
    else:
        growth_pct = ((real_record_count - prev_real) / prev_real) * 100

    if real_record_count < policy["min_new_real_records"]:
        return False, f"only {real_record_count} real records, need {policy['min_new_real_records']}"
    if growth_pct < policy["min_pct_increase"]:
        return False, f"only {growth_pct:.1f}% growth since last training, need {policy['min_pct_increase']}%"
    return True, f"{real_record_count} real records, {growth_pct:.1f}% growth — eligible"


def is_ready_for_production(model_name: str, real_record_count: int) -> bool:
    policy = policy_for(model_name)
    return real_record_count >= policy["min_new_real_records"]