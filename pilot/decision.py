"""Evidence ledger: never turn pending diagnostics into a confirmed mechanism."""
from .io import read, root, save


def ledger(cfg):
    reports = root(cfg) / "reports"
    needed = {"retrieval": "direction1_retrieval.json", "b": "b_dev_interaction.json",
              "fresh_text": "b_dev_fresh_text.json", "c": "c_dev_interactions.json"}
    evidence = {name: read(reports / file) for name, file in needed.items() if (reports / file).exists()}
    missing = [file for file in needed.values() if not (reports / file).exists()]
    result = {"scope": "pilot evidence, not a publication or mechanism certification", "missing": missing}
    if "retrieval" in evidence:
        a = evidence["retrieval"]
        result["direction1_retrieval"] = a["retrieval_criterion"] and a["frequent_point_guardrail"]
    if "b" in evidence:
        b = evidence["b"]
        lo, hi = b["document_ci_pp"]
        result["b_statistical_pattern"] = abs(b["difference_pp"]) >= cfg["interaction_b_pp"] and (lo > 0 or hi < 0)
        result["mechanism_status"] = "requires fresh/null text interpretation and qualitative case review"
    if "c" in evidence:
        c = evidence["c"]
        result["direction2_primary_criterion"] = c["primary_criterion"]
        result["null_comparison_is_secondary"] = True
        endpoints = [c["endpoints"][name]["document_ci_pp"] for name in ["real_0", "real_10"]]
        if all(hi < 0 for lo, hi in endpoints):
            result["endpoint_interpretation"] = "supported harm at both endpoints; graph omission is the simple baseline"
        elif any(lo > 0 for lo, hi in endpoints) and any(hi < 0 for lo, hi in endpoints):
            result["endpoint_interpretation"] = "benefit/harm differs at endpoints; investigate selective use"
        elif any(lo > 0 for lo, hi in endpoints):
            result["endpoint_interpretation"] = "benefit supported at an endpoint; applicability remains conditional"
        else:
            result["endpoint_interpretation"] = "endpoint usefulness unresolved; negative estimates are not established harm"
        result["c_interpretation_status"] = "review calibration, shuffled support, overlap, and concept interval"
    result["overall_status"] = "incomplete" if missing else "all numerical reports present; interpretation and case review required"
    result["no_gate_before_c"] = True
    save(reports / "decision_ledger.json", result)
    return result
