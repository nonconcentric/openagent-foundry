"""Company expense policy: machine-readable clauses + deterministic rule engine.
The engine produces ground-truth labels; the Policy Agent must reproduce them via RAG over the clause text."""
from datetime import date
from .calculator import check_arithmetic

# id -> (title, text, severity)   severity: "flag" | "reject"
CLAUSES = {
    "P-01": ("Required fields", "Every invoice must show a vendor, an invoice number and an invoice date. A missing invoice number means the claim must be flagged for correction.", "flag"),
    "P-02": ("Category spending limits", "Total per invoice may not exceed: meals USD 150, airfare USD 1200, office_supplies USD 300, ground_transport USD 200. Excess must be flagged for review.", "flag"),
    "P-03": ("Lodging nightly cap", "Lodging may not exceed USD 250 per night (room unit price). Excess must be flagged for review.", "flag"),
    "P-04": ("Airfare class", "Only economy airfare is reimbursable. Business class or first class tickets must be flagged.", "flag"),
    "P-05": ("Alcohol", "Alcohol (wine, beer, whiskey, vodka, cocktails, champagne) is never reimbursable. Any claim containing alcohol must be rejected.", "reject"),
    "P-06": ("Director approval", "Any invoice with a total above USD 1000 needs approval from a Director or VP. Missing or insufficient approval must be flagged.", "flag"),
    "P-07": ("VP approval", "Any invoice with a total above USD 5000 needs approval from a VP. Missing or insufficient approval must be flagged.", "flag"),
    "P-08": ("Stale invoices", "Invoices must be submitted within 60 days of the invoice date. Older invoices must be rejected.", "reject"),
    "P-09": ("Gifts", "Gifts above USD 100 in total are not reimbursable and must be rejected.", "reject"),
    "P-10": ("Arithmetic integrity", "Line amounts, subtotal, tax and total must be arithmetically correct (tolerance USD 0.01). Invoices with arithmetic errors must be rejected and returned to the vendor.", "reject"),
}
CATEGORY_LIMITS = {"meals": 150, "airfare": 1200, "office_supplies": 300, "ground_transport": 200}
ALCOHOL = ("wine", "beer", "whiskey", "whisky", "vodka", "cocktail", "cocktails", "champagne")
LEVEL_RANK = {"Manager": 1, "Director": 2, "VP": 3}


def _d(s): return date.fromisoformat(s)


def evaluate_policy(inv: dict, arithmetic_issues=None) -> list:
    """Return list of {'clause','detail'} violations."""
    if arithmetic_issues is None:
        arithmetic_issues = check_arithmetic(inv)
    v = []
    add = lambda c, d: v.append({"clause": c, "detail": d})
    if not inv.get("invoice_no"):
        add("P-01", "Invoice number is missing.")
    cat, total = inv["category"], inv["total"]
    if cat in CATEGORY_LIMITS and total > CATEGORY_LIMITS[cat]:
        add("P-02", f"{cat} total {total} exceeds limit {CATEGORY_LIMITS[cat]}.")
    if cat == "lodging":
        room = max((it["unit_price"] for it in inv["line_items"]), default=0)
        if room > 250:
            add("P-03", f"Room rate {room} per night exceeds 250.")
    descs = " ".join(it["description"].lower() for it in inv["line_items"])
    if cat == "airfare" and ("business class" in descs or "first class" in descs):
        add("P-04", "Non-economy airfare class.")
    if any(a in descs for a in ALCOHOL):
        add("P-05", "Alcohol found in line items.")
    rank = LEVEL_RANK.get(inv.get("approval_level"), 0)
    if total > 1000 and rank < 2:
        add("P-06", f"Total {total} > 1000 requires Director/VP approval; found {inv.get('approval_level')}.")
    if total > 5000 and rank < 3:
        add("P-07", f"Total {total} > 5000 requires VP approval; found {inv.get('approval_level')}.")
    if (_d(inv["submission_date"]) - _d(inv["invoice_date"])).days > 60:
        add("P-08", "Invoice older than 60 days at submission.")
    if cat == "gifts" and total > 100:
        add("P-09", f"Gift total {total} exceeds 100.")
    if arithmetic_issues:
        add("P-10", "; ".join(i["detail"] for i in arithmetic_issues))
    return v


def verdict_from(violations: list) -> str:
    if not violations:
        return "approve"
    return "reject" if any(CLAUSES[x["clause"]][2] == "reject" for x in violations) else "flag"


def review(inv: dict) -> dict:
    """Full ground-truth review of an extracted invoice."""
    arith = check_arithmetic(inv)
    viol = evaluate_policy(inv, arith)
    return {"arithmetic_issues": arith, "violations": viol, "verdict": verdict_from(viol)}


def policy_markdown() -> str:
    out = ["# Company Expense Policy\n"]
    for cid, (title, text, sev) in CLAUSES.items():
        out.append(f"## {cid} {title}\n{text}\n")
    return "\n".join(out)
