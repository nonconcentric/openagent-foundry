import json, unittest
from pathlib import Path
from foundry.calculator import check_arithmetic
from foundry.policy import evaluate_policy, review, verdict_from

BASE = {"vendor": "X Cafe", "invoice_no": "INV-1", "invoice_date": "2026-03-01", "submission_date": "2026-03-10",
        "employee": "A B", "department": "Sales", "category": "meals", "currency": "USD", "nights": None,
        "line_items": [{"description": "Lunch", "qty": 2, "unit_price": 10.0, "amount": 20.0}],
        "subtotal": 20.0, "tax_rate": 10, "tax": 2.0, "total": 22.0, "approval_by": "M N", "approval_level": "Manager"}


def mod(**kw):
    d = json.loads(json.dumps(BASE)); d.update(kw); return d


class CoreTests(unittest.TestCase):
    def test_clean_approves(self):
        self.assertEqual(review(BASE)["verdict"], "approve")

    def test_arithmetic(self):
        self.assertEqual(check_arithmetic(BASE), [])
        self.assertTrue(check_arithmetic(mod(total=25.0)))
        self.assertTrue(check_arithmetic(mod(tax=3.0)))

    def test_alcohol_rejects(self):
        d = mod(); d["line_items"].append({"description": "Red wine bottle", "qty": 1, "unit_price": 1.0, "amount": 1.0})
        d["subtotal"] = 21.0; d["tax"] = 2.1; d["total"] = 23.1
        r = review(d); self.assertEqual(r["verdict"], "reject"); self.assertIn("P-05", [v["clause"] for v in r["violations"]])

    def test_meal_limit_flags(self):
        d = mod(subtotal=200.0, tax_rate=0, tax=0.0, total=200.0)
        d["line_items"] = [{"description": "Dinner", "qty": 1, "unit_price": 200.0, "amount": 200.0}]
        r = review(d); self.assertEqual(r["verdict"], "flag"); self.assertEqual([v["clause"] for v in r["violations"]], ["P-02"])

    def test_approval_levels(self):
        d = mod(category="software", subtotal=1500.0, tax_rate=0, tax=0.0, total=1500.0)
        d["line_items"] = [{"description": "License", "qty": 1, "unit_price": 1500.0, "amount": 1500.0}]
        self.assertIn("P-06", [v["clause"] for v in evaluate_policy(d)])
        d["approval_level"] = "Director"; self.assertEqual(evaluate_policy(d), [])
        d.update(subtotal=6000.0, total=6000.0); d["line_items"][0].update(unit_price=6000.0, amount=6000.0)
        self.assertIn("P-07", [v["clause"] for v in evaluate_policy(d)])

    def test_stale_rejects(self):
        self.assertEqual(review(mod(invoice_date="2025-12-01"))["verdict"], "reject")

    def test_missing_invoice_no_flags(self):
        self.assertEqual(review(mod(invoice_no=None))["verdict"], "flag")


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.rows = {s: [json.loads(l) for l in open(Path("data/processed") / f"{s}.jsonl")]
                    for s in ("train", "val", "test_id", "test_ood")}

    def test_labels_consistent_with_engine(self):
        for rows in self.rows.values():
            for r in rows:
                self.assertEqual(r["verdict"], review(r["invoice"])["verdict"])

    def test_no_vendor_or_text_leakage(self):
        v = {s: {r["invoice"]["vendor"] for r in rows} for s, rows in self.rows.items()}
        t = {s: {r["text"] for r in rows} for s, rows in self.rows.items()}
        names = list(v)
        for i, a in enumerate(names):
            for b in names[i + 1:]:
                self.assertFalse(v[a] & v[b]); self.assertFalse(t[a] & t[b])

    def test_printed_numbers_appear_in_text(self):  # sanity: extraction label is recoverable from text
        for r in self.rows["train"][:300]:
            if r["template"] in (0, 1, 2, 3, 4):
                self.assertIn(f"{r['invoice']['total']:,.2f}", r["text"])


if __name__ == "__main__":
    unittest.main()
