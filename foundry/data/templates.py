"""Invoice renderers. Each template turns a ground-truth invoice dict into messy-ish text.
Templates 0-3 -> train, 4 -> val, 5 -> test_id (unseen layout), 6-7 -> test_ood (noise / odd formats)."""
from datetime import date

MONTHS = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
MONTHS_LONG = ["January", "February", "March", "April", "May", "June", "July",
               "August", "September", "October", "November", "December"]
CAT_PRETTY = {"meals": "Meals", "lodging": "Lodging", "airfare": "Air Travel", "software": "Software",
              "office_supplies": "Office Supplies", "gifts": "Gifts", "ground_transport": "Ground Transport"}


def dt(iso, style):
    d = date.fromisoformat(iso)
    if style == "iso": return iso
    if style == "dmy": return f"{d.day} {MONTHS[d.month-1]} {d.year}"
    if style == "mdy": return f"{MONTHS_LONG[d.month-1]} {d.day}, {d.year}"
    if style == "compact": return iso.replace("-", "")
    if style == "dmyd": return f"{d.day:02d}-{MONTHS[d.month-1]}-{d.year}"
    raise ValueError(style)


def money(x, style="us"):
    s = f"{x:,.2f}"
    if style == "eu":
        s = s.replace(",", "X").replace(".", ",").replace("X", ".")
    return s


def q(x): return str(int(x)) if float(x).is_integer() else f"{x:g}"


def _appr(d, fmt):
    return fmt.format(by=d["approval_by"], lvl=d["approval_level"]) if d["approval_by"] else None


def _clean(lines): return "\n".join(l for l in lines if l is not None)


def t0(d, r):
    m = money
    L = [d["vendor"].upper(), "INVOICE" + (f" #{d['invoice_no']}" if d["invoice_no"] else ""),
         f"Date: {dt(d['invoice_date'], 'dmy')}", f"Billed to: {d['employee']}, {d['department']} Dept", "-" * 40]
    for it in d["line_items"]:
        L.append(f"{it['description']}  {q(it['qty'])} x {m(it['unit_price'])} = {m(it['amount'])}")
    L += ["-" * 40, f"Subtotal: {m(d['subtotal'])}", f"Tax ({d['tax_rate']:g}%): {m(d['tax'])}",
          f"TOTAL DUE: {m(d['total'])} {d['currency']}", _appr(d, "Approved by: {by} ({lvl})"),
          f"Submitted for reimbursement: {dt(d['submission_date'], 'dmy')}"]
    return _clean(L)


def t1(d, r):
    m = money
    L = [f"=== {d['vendor']} ===", f"Inv No: {d['invoice_no']}" if d["invoice_no"] else None,
         f"Invoice date: {dt(d['invoice_date'], 'mdy')}", f"Employee: {d['employee']} | Dept: {d['department']}",
         f"Expense type: {CAT_PRETTY[d['category']]}", "| Description | Qty | Unit | Amount |"]
    for it in d["line_items"]:
        L.append(f"| {it['description']} | {q(it['qty'])} | {m(it['unit_price'])} | {m(it['amount'])} |")
    L += [f"| Subtotal | | | {m(d['subtotal'])} |", f"| Tax {d['tax_rate']:g}% | | | {m(d['tax'])} |",
          f"| TOTAL | | | {m(d['total'])} |", _appr(d, "Approver: {by}, {lvl}"),
          f"Claim filed: {dt(d['submission_date'], 'mdy')}"]
    return _clean(L)


def t2(d, r):
    m = money
    L = [d["vendor"].upper(), "** RECEIPT **", f"{dt(d['invoice_date'], 'iso')}",
         f"Ref {d['invoice_no']}" if d["invoice_no"] else None]
    for it in d["line_items"]:
        L.append(f"{it['description']}\n   {q(it['qty'])}@{m(it['unit_price'])}   {m(it['amount'])}")
    L += [f"SUBTOTAL {m(d['subtotal'])}", f"TAX {d['tax_rate']:g}% {m(d['tax'])}", f"TOTAL {m(d['total'])}",
          f"Cardholder: {d['employee']} / {d['department']}", _appr(d, "Authorised: {by} - {lvl}"),
          f"Claim submitted {dt(d['submission_date'], 'iso')}"]
    return _clean(L)


def t3(d, r):
    m = money
    L = [f"From: {d['employee'].lower().replace(' ', '.')}@corp.example", f"Sent: {dt(d['submission_date'], 'mdy')}",
         f"Subject: Expense claim - {d['vendor']}", "",
         f"Hi, please process my {CAT_PRETTY[d['category']].lower()} claim from {d['vendor']}, "
         f"dated {dt(d['invoice_date'], 'dmy')}." + (f" Invoice ref {d['invoice_no']}." if d["invoice_no"] else ""), ""]
    for it in d["line_items"]:
        L.append(f"- {it['description']} ({q(it['qty'])} x {m(it['unit_price'])}): {m(it['amount'])}")
    L += ["", f"Subtotal {m(d['subtotal'])}, tax at {d['tax_rate']:g}% = {m(d['tax'])}, total {m(d['total'])}.",
          _appr(d, "Signed off by {by}, {lvl}."), f"Thanks, {d['employee']} ({d['department']})"]
    return _clean(L)


def t4(d, r):  # validation layout
    m = money
    L = [f"Vendor: {d['vendor']}", f"Invoice No: {d['invoice_no']}" if d["invoice_no"] else None,
         f"Invoice Date: {dt(d['invoice_date'], 'iso')}", f"Submitted On: {dt(d['submission_date'], 'iso')}",
         f"Employee: {d['employee']}", f"Department: {d['department']}", f"Category: {CAT_PRETTY[d['category']]}"]
    for i, it in enumerate(d["line_items"], 1):
        L.append(f"Item {i}: {it['description']} | qty {q(it['qty'])} | unit {m(it['unit_price'])} | amt {m(it['amount'])}")
    L += [f"Subtotal: {m(d['subtotal'])}", f"Tax rate: {d['tax_rate']:g}%", f"Tax: {m(d['tax'])}",
          f"Total: {m(d['total'])}", _appr(d, "Approval: {by} [{lvl}]")]
    return _clean(L)


def t5(d, r):  # unseen in-distribution test layout
    m = money
    L = ["EXPENSE MEMO", f"Supplier ......... {d['vendor']}", f"Document no ...... {d['invoice_no']}" if d["invoice_no"] else None,
         f"Issued .......... {dt(d['invoice_date'], 'dmyd')}", f"Filed ............ {dt(d['submission_date'], 'dmyd')}",
         f"Staff member ..... {d['employee']} ({d['department']})", ""]
    for it in d["line_items"]:
        L.append(f"* {it['description']} -- {q(it['qty'])} x {m(it['unit_price'])} -> {m(it['amount'])}")
    L += ["", f"Net {m(d['subtotal'])}   VAT/Tax {d['tax_rate']:g}% = {m(d['tax'])}   Gross {m(d['total'])}",
          _appr(d, "Countersigned: {by}, {lvl}")]
    return _clean(L)


_NOISE = {"I": "l", "l": "1", "O": "0", "e": "c", "a": "o", "S": "5", "n": "ri"}


def _ocr(word, r, p=0.35):
    if r.random() > p: return word
    cands = [i for i, c in enumerate(word) if c in _NOISE]
    if not cands: return word
    i = r.choice(cands)
    return word[:i] + _NOISE[word[i]] + word[i + 1:]


def t6(d, r):  # OOD: OCR-style noise on keywords, EU number format, broken lines
    m = lambda x: money(x, "eu")
    k = lambda w: _ocr(w, r)
    L = [d["vendor"].upper(), k("INVOICE") + (f" No. {d['invoice_no']}" if d["invoice_no"] else ""),
         f"{k('Date')}: {dt(d['invoice_date'], 'dmyd')}", f"{k('Customer')}: {d['employee']}  /  {d['department']}", "_" * 38]
    for it in d["line_items"]:
        if r.random() < 0.4:
            L.append(it["description"]); L.append(f"      {q(it['qty'])}   {m(it['unit_price'])}      {m(it['amount'])}")
        else:
            L.append(f"{it['description']}   {q(it['qty'])}  {m(it['unit_price'])}  {m(it['amount'])}")
    L += ["_" * 38, f"{k('Subtotal')}  {m(d['subtotal'])}", f"{k('Tax')} {d['tax_rate']:g} %   {m(d['tax'])}",
          f"{k('TOTAL')}   {m(d['total'])}", _appr(d, k("Approved") + ": {by} / {lvl}"),
          f"{k('Submitted')} {dt(d['submission_date'], 'dmyd')}"]
    return _clean(L)


def t7(d, r):  # OOD: terse key=value log style
    m = money
    L = [f"vendor={d['vendor']};inv={d['invoice_no'] or 'NA'};dt={dt(d['invoice_date'], 'compact')};sub_dt={dt(d['submission_date'], 'compact')}",
         f"emp={d['employee']};dept={d['department']};cat={d['category']}"]
    for it in d["line_items"]:
        L.append(f"L|{it['description']}|{q(it['qty'])}|{m(it['unit_price'])}USD|{m(it['amount'])}USD")
    L.append(f"SUB={m(d['subtotal'])}USD;TAXPCT={d['tax_rate']:g};TAX={m(d['tax'])}USD;TOT={m(d['total'])}USD")
    if d["approval_by"]:
        L.append(f"appr={d['approval_by']};lvl={d['approval_level']}")
    return _clean(L)


TEMPLATES = {0: t0, 1: t1, 2: t2, 3: t3, 4: t4, 5: t5, 6: t6, 7: t7}
