"""Quick test of metrics functions."""
from eval.metrics import field_f1, aggregate_field_f1, json_validity, verdict_accuracy, clause_metrics

# Test field_f1
pred = {'vendor': 'Test', 'total': 100.0, 'line_items': [{'description': 'item', 'qty': 1, 'unit_price': 100, 'amount': 100}]}
gold = {'vendor': 'Test', 'total': 100.0, 'line_items': [{'description': 'item', 'qty': 1, 'unit_price': 100, 'amount': 100}]}
pf = field_f1(pred, gold)
print('field_f1:', pf)
print('aggregate:', aggregate_field_f1(pf))

# Test json_validity
good_json = '{"vendor": "Test", "invoice_no": "123", "invoice_date": "2026-01-01", "submission_date": "2026-01-02", "employee": "A", "department": "B", "category": "meals", "currency": "USD", "nights": null, "line_items": [], "subtotal": 10, "tax_rate": 0, "tax": 0, "total": 10, "approval_by": null, "approval_level": null}'
print('json_valid good:', json_validity(good_json))
print('json_valid bad:', json_validity('not json'))

# Test verdict_accuracy
print('verdict:', verdict_accuracy('approve', 'approve'))
print('verdict wrong:', verdict_accuracy('flag', 'approve'))

# Test clause_metrics
print('clauses:', clause_metrics([{'clause': 'P-02'}], [{'clause': 'P-02'}, {'clause': 'P-05'}]))