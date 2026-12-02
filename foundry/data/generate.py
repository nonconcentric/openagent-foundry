"""Synthetic expense-invoice generator with labels known by construction.

Leakage safeguards (asserted at the end of every run):
  * templates are disjoint across splits
  * vendor names are disjoint across splits
  * no duplicate document text across (or within) splits
Run:  python -m foundry.data.generate --seed 42 --out data/processed
"""
import argparse, hashlib, json, random
from collections import Counter
from datetime import date, timedelta
from pathlib import Path

from ..policy import review, policy_markdown
from .templates import TEMPLATES

SPLITS = {  # name: (n_docs, template ids, vendor-prefix pool index)
    "train": (2000, [0, 1, 2, 3], "train"),
    "val": (200, [4], "val"),
    "test_id": (300, [5], "test_id"),
    "test_ood": (200, [6, 7], "test_ood"),
}
PREFIX = {
    "train": ["Northwind", "Bluepeak", "Cedar", "Ironvale", "Sunrise", "Maple", "Harbor", "Quartz", "Redwood",
              "Silverline", "Oakridge", "Falcon", "Lumen", "Pinecrest", "Summit", "Willow"],
    "val": ["Granite", "Aurora", "Coral", "Juniper"],
    "test_id": ["Meridian", "Zenith", "Birchwood", "Crescent", "Tidewater", "Alpine"],
    "test_ood": ["Kestrel", "Onyx", "Vantage", "Solstice", "Ember", "Nimbus"],
}
SUFFIX = {
    "meals": ["Bistro", "Grill", "Kitchen", "Cafe"], "lodging": ["Hotel", "Suites", "Inn", "Lodge"],
    "airfare": ["Airways", "Air", "Airlines"], "software": ["Systems", "Cloud", "Labs", "Software"],
    "office_supplies": ["Supplies", "Stationers", "Office Mart"], "gifts": ["Gifts", "Florists", "Hampers"],
    "ground_transport": ["Cabs", "Rides", "Car Rental", "Transfers"],
}
FIRST = ["Aarav", "Priya", "Rahul", "Sneha", "Vikram", "Ananya", "Karan", "Meera", "Arjun", "Divya", "Rohan", "Isha",
         "Neha", "Siddharth", "Pooja", "Kabir", "Tanvi", "Aditya", "Riya", "Manish"]
LAST = ["Sharma", "Verma", "Gupta", "Iyer", "Nair", "Singh", "Patel", "Reddy", "Mishra", "Joshi", "Kapoor", "Bose"]
DEPTS = ["Sales", "Engineering", "Finance", "Operations", "Marketing", "HR"]
ROUTES = ["DEL-BOM", "BLR-HYD", "BOM-CCU", "DEL-LHR", "MAA-DXB", "HYD-SIN"]
TOOLS = ["DataSync Pro", "CodeShield", "ChartKit", "DocFlow", "LogHawk"]
ALCOHOL_ITEMS = ["Red wine bottle", "Craft beer pitcher", "Whiskey flight", "Cocktail round", "Champagne toast"]
TAX_RATES = [0, 5, 8.25, 10, 18]
# category -> [(description, min_price, max_price, (min_qty, max_qty))]
POOLS = {
    "meals": [("Team lunch set", 8, 22, (1, 6)), ("Dinner entree", 12, 34, (1, 5)), ("Coffee and pastry", 4, 9, (1, 6)), ("Sandwich platter", 20, 45, (1, 2))],
    "lodging": [("Room charge, standard", 85, 235, (1, 5)), ("Wifi fee", 8, 15, (1, 1))],
    "airfare": [("Economy airfare {route}", 160, 850, (1, 1)), ("Checked baggage fee", 25, 60, (1, 1)), ("Seat selection", 12, 40, (1, 1))],
    "software": [("Annual license, {tool}", 250, 4800, (1, 3)), ("Onboarding support", 100, 400, (1, 1))],
    "office_supplies": [("A4 paper box", 18, 40, (1, 3)), ("Toner cartridge", 55, 110, (1, 1)), ("Notebook pack", 7, 18, (1, 4)), ("Desk organizer", 12, 30, (1, 2))],
    "gifts": [("Gift hamper", 30, 95, (1, 1)), ("Flower bouquet", 25, 70, (1, 1)), ("Gift card", 20, 50, (1, 2))],
    "ground_transport": [("Taxi fare", 12, 60, (1, 2)), ("Airport transfer", 35, 90, (1, 1)), ("Car rental day", 40, 85, (1, 2))],
}
CATS = list(POOLS)


def _r2(x): return round(x + 1e-9, 2)


def _item(r, desc, lo, hi, qrng):
    desc = desc.format(route=r.choice(ROUTES), tool=r.choice(TOOLS))
    qty, unit = r.randint(*qrng), _r2(r.uniform(lo, hi))
    return {"description": desc, "qty": qty, "unit_price": unit, "amount": _r2(qty * unit)}


def make_invoice(r: random.Random, split: str) -> dict:
    cat = r.choice(CATS)
    pool = POOLS[cat]
    first = _item(r, *pool[0])
    items = [first]
    if cat in ("meals", "office_supplies", "gifts", "ground_transport"):
        items = [_item(r, *p) for p in r.sample(pool, r.randint(1, min(3, len(pool))))]
    else:
        items += [_item(r, *p) for p in r.sample(pool[1:], r.randint(0, len(pool) - 1))]

    # ---- violation injectors (each independent) ----
    if cat == "meals" and r.random() < 0.18:
        items[0]["qty"] *= 3; items[0]["amount"] = _r2(items[0]["qty"] * items[0]["unit_price"])
    if cat == "lodging" and r.random() < 0.15:
        items[0]["unit_price"] = _r2(r.uniform(255, 380)); items[0]["amount"] = _r2(items[0]["qty"] * items[0]["unit_price"])
    if cat == "airfare" and r.random() < 0.18:
        items[0]["description"] = items[0]["description"].replace("Economy", r.choice(["Business class", "First class"]))
        items[0]["unit_price"] = _r2(items[0]["unit_price"] * 2.2); items[0]["amount"] = items[0]["unit_price"]
    if cat in ("meals", "gifts") and r.random() < 0.10:
        a = _item(r, r.choice(ALCOHOL_ITEMS), 18, 60, (1, 2)); items.append(a)
    if cat == "gifts" and r.random() < 0.2:
        items[0]["unit_price"] = _r2(items[0]["unit_price"] + 60); items[0]["amount"] = _r2(items[0]["qty"] * items[0]["unit_price"])

    nights = int(items[0]["qty"]) if cat == "lodging" else None
    rate = r.choice(TAX_RATES)
    subtotal = _r2(sum(i["amount"] for i in items))
    tax = _r2(subtotal * rate / 100)
    total = _r2(subtotal + tax)

    # ---- dates ----
    sub = date(2026, 1, 15) + timedelta(days=r.randint(0, 300))
    age = r.randint(61, 120) if r.random() < 0.08 else r.randint(1, 45)
    inv_date = sub - timedelta(days=age)

    # ---- approval ----
    need = "Manager" if total <= 1000 else ("Director" if total <= 5000 else "VP")
    lvl = need
    x = r.random()
    if x < 0.08: lvl = {"Director": "Manager", "VP": r.choice(["Manager", "Director"])}.get(need, need)
    elif x < 0.12 and total > 1000: lvl = None
    elif x < 0.25 and total <= 1000: lvl = None
    elif x < 0.35 and total <= 1000: lvl = r.choice(["Director", "VP"])
    approver = f"{r.choice(FIRST)} {r.choice(LAST)}" if lvl else None

    vendor = f"{r.choice(PREFIX[split])} {r.choice(SUFFIX[cat])}"
    d = {
        "vendor": vendor,
        "invoice_no": None if r.random() < 0.05 else f"{r.choice(['INV', 'BL', 'RC', 'X'])}-{r.randint(1000, 99999)}",
        "invoice_date": inv_date.isoformat(), "submission_date": sub.isoformat(),
        "employee": f"{r.choice(FIRST)} {r.choice(LAST)}", "department": r.choice(DEPTS),
        "category": cat, "currency": "USD", "nights": nights, "line_items": items,
        "subtotal": subtotal, "tax_rate": rate, "tax": tax, "total": total,
        "approval_by": approver, "approval_level": lvl,
    }
    # ---- arithmetic tampering (what is PRINTED is the label; checks are derived from it) ----
    if r.random() < 0.12:
        kind = r.choice(["line", "subtotal", "tax", "total"])
        delta = _r2(r.uniform(1, 50)) * r.choice([-1, 1])
        if kind == "line": d["line_items"][0]["amount"] = _r2(d["line_items"][0]["amount"] + delta)
        else: d[kind] = _r2(d[kind] + delta)
    return d


def _sft_messages(doc_text: str, inv: dict) -> dict:
    sys = ("You are an invoice extraction engine. Read the document and output ONLY a JSON object "
           "with the fields: vendor, invoice_no, invoice_date, submission_date, employee, department, category, "
           "currency, nights, line_items[{description, qty, unit_price, amount}], subtotal, tax_rate, tax, total, "
           "approval_by, approval_level. Dates are ISO YYYY-MM-DD. Use null for absent values.")
    return {"messages": [{"role": "system", "content": sys}, {"role": "user", "content": doc_text},
                         {"role": "assistant", "content": json.dumps(inv, ensure_ascii=False)}]}


def main(seed: int, out: str, scale: float):
    out_dir = Path(out); out_dir.mkdir(parents=True, exist_ok=True)
    seen, report, vendors_by_split, templ_by_split = set(), {}, {}, {}
    for split, (n, tids, pool) in SPLITS.items():
        r = random.Random(f"{seed}-{split}")
        n = max(20, int(n * scale)); rows = []
        while len(rows) < n:
            inv = make_invoice(r, pool)
            tid = tids[len(rows) % len(tids)]
            text = TEMPLATES[tid](inv, r)
            h = hashlib.md5(text.encode()).hexdigest()
            if h in seen: continue
            seen.add(h)
            rows.append({"id": f"{split}-{len(rows):05d}", "split": split, "template": tid, "text": text,
                         "invoice": inv, **review(inv)})
        with open(out_dir / f"{split}.jsonl", "w") as f:
            for row in rows: f.write(json.dumps(row, ensure_ascii=False) + "\n")
        if split in ("train", "val"):
            with open(out_dir / f"sft_{split}.jsonl", "w") as f:
                for row in rows: f.write(json.dumps(_sft_messages(row["text"], row["invoice"]), ensure_ascii=False) + "\n")
        vendors_by_split[split] = {x["invoice"]["vendor"] for x in rows}
        templ_by_split[split] = set(x["template"] for x in rows)
        report[split] = {"n": len(rows), "verdicts": Counter(x["verdict"] for x in rows),
                         "clauses": Counter(v["clause"] for x in rows for v in x["violations"]),
                         "categories": Counter(x["invoice"]["category"] for x in rows)}

    # ---- leakage assertions ----
    names = list(SPLITS)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            assert not (vendors_by_split[a] & vendors_by_split[b]), f"vendor leakage {a}/{b}"
            assert not (templ_by_split[a] & templ_by_split[b]), f"template leakage {a}/{b}"

    (out_dir / "policy.md").write_text(policy_markdown())
    card = ["# Data Card (auto-generated)\n", f"Seed: {seed}. Fully synthetic; labels derived by construction from the policy engine "
            "(`foundry/policy.py`). No real personal or vendor data.\n",
            "## Leakage safeguards\n- Templates disjoint across splits (asserted)\n- Vendor names disjoint across splits (asserted)\n"
            "- Duplicate document texts removed (md5)\n- test_ood uses unseen templates with OCR-style noise, EU number format and log-style layout\n",
            "## Split statistics\n"]
    for s, rep in report.items():
        card.append(f"### {s} (n={rep['n']}, templates={sorted(templ_by_split[s])})\n- verdicts: {dict(rep['verdicts'])}\n"
                    f"- violations by clause: {dict(sorted(rep['clauses'].items()))}\n- categories: {dict(rep['categories'])}\n")
    (out_dir / "DATA_CARD.md").write_text("\n".join(card))
    print("\n".join(card))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out", default="data/processed")
    ap.add_argument("--scale", type=float, default=1.0, help="multiply split sizes")
    a = ap.parse_args()
    main(a.seed, a.out, a.scale)
