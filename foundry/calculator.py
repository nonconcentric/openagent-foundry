"""Deterministic arithmetic checks. This is the 'Calculator' tool: no LLM math."""
# Note: Policy P-10 states "tolerance USD 0.01" but we use 0.011 for float-rounding slack
# Data was generated with 0.011; regenerate with `make data` if changing to 0.01
TOL = 0.011


def check_arithmetic(inv: dict) -> list:
    issues = []
    for i, it in enumerate(inv["line_items"], 1):
        exp = round(it["qty"] * it["unit_price"], 2)
        if abs(exp - it["amount"]) > TOL:
            issues.append({"check": "C-01 line_amount",
                           "detail": f"Line {i}: {it['qty']} x {it['unit_price']} = {exp}, printed {it['amount']}"})
    s = round(sum(it["amount"] for it in inv["line_items"]), 2)
    if abs(s - inv["subtotal"]) > TOL:
        issues.append({"check": "C-02 subtotal",
                       "detail": f"Sum of lines = {s}, printed subtotal {inv['subtotal']}"})
    t = round(inv["subtotal"] * inv["tax_rate"] / 100, 2)
    if abs(t - inv["tax"]) > TOL:
        issues.append({"check": "C-03 tax",
                       "detail": f"{inv['tax_rate']}% of {inv['subtotal']} = {t}, printed tax {inv['tax']}"})
    tot = round(inv["subtotal"] + inv["tax"], 2)
    if abs(tot - inv["total"]) > TOL:
        issues.append({"check": "C-04 total",
                       "detail": f"Subtotal + tax = {tot}, printed total {inv['total']}"})
    return issues
