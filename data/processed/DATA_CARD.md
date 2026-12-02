# Data Card (auto-generated)

Seed: 42. Fully synthetic; labels derived by construction from the policy engine (`foundry/policy.py`). No real personal or vendor data.

## Leakage safeguards
- Templates disjoint across splits (asserted)
- Vendor names disjoint across splits (asserted)
- Duplicate document texts removed (md5)
- test_ood uses unseen templates with OCR-style noise, EU number format and log-style layout

## Split statistics

### train (n=2000, templates=[0, 1, 2, 3])
- verdicts: {'reject': 606, 'flag': 290, 'approve': 1104}
- violations by clause: {'P-01': 110, 'P-02': 212, 'P-03': 35, 'P-04': 58, 'P-05': 64, 'P-06': 38, 'P-07': 23, 'P-08': 166, 'P-09': 215, 'P-10': 258}
- categories: {'office_supplies': 286, 'meals': 261, 'software': 306, 'ground_transport': 267, 'lodging': 286, 'airfare': 285, 'gifts': 309}

### val (n=200, templates=[4])
- verdicts: {'flag': 30, 'reject': 50, 'approve': 120}
- violations by clause: {'P-01': 7, 'P-02': 20, 'P-03': 6, 'P-04': 6, 'P-05': 2, 'P-06': 6, 'P-07': 3, 'P-08': 14, 'P-09': 13, 'P-10': 24}
- categories: {'meals': 22, 'lodging': 29, 'software': 31, 'office_supplies': 35, 'airfare': 24, 'ground_transport': 34, 'gifts': 25}

### test_id (n=300, templates=[5])
- verdicts: {'approve': 172, 'reject': 84, 'flag': 44}
- violations by clause: {'P-01': 15, 'P-02': 32, 'P-03': 6, 'P-04': 7, 'P-05': 6, 'P-06': 6, 'P-07': 3, 'P-08': 18, 'P-09': 25, 'P-10': 46}
- categories: {'meals': 37, 'ground_transport': 44, 'software': 46, 'airfare': 47, 'office_supplies': 50, 'gifts': 44, 'lodging': 32}

### test_ood (n=200, templates=[6, 7])
- verdicts: {'approve': 120, 'flag': 31, 'reject': 49}
- violations by clause: {'P-01': 8, 'P-02': 18, 'P-03': 2, 'P-04': 9, 'P-05': 5, 'P-06': 4, 'P-07': 2, 'P-08': 8, 'P-09': 15, 'P-10': 27}
- categories: {'lodging': 28, 'airfare': 33, 'office_supplies': 30, 'software': 29, 'ground_transport': 30, 'gifts': 24, 'meals': 26}
