"""Pydantic schemas (used by agents / eval for strict I/O validation).
The data layer (generator, policy, calculator) works on plain dicts shaped like these."""
from typing import List, Literal, Optional
from pydantic import BaseModel

Category = Literal["meals", "lodging", "airfare", "software",
                   "office_supplies", "gifts", "ground_transport"]
Level = Literal["Manager", "Director", "VP"]


class LineItem(BaseModel):
    description: str
    qty: float
    unit_price: float
    amount: float


class Invoice(BaseModel):
    vendor: str
    invoice_no: Optional[str] = None
    invoice_date: str            # ISO YYYY-MM-DD
    submission_date: str         # ISO YYYY-MM-DD
    employee: str
    department: str
    category: Category
    currency: str = "USD"
    nights: Optional[int] = None  # lodging only
    line_items: List[LineItem]
    subtotal: float
    tax_rate: float              # percent
    tax: float
    total: float
    approval_by: Optional[str] = None
    approval_level: Optional[Level] = None


class ArithmeticIssue(BaseModel):
    check: str
    detail: str


class Violation(BaseModel):
    clause: str
    detail: str


class Review(BaseModel):
    invoice: Invoice
    arithmetic_issues: List[ArithmeticIssue]
    violations: List[Violation]
    verdict: Literal["approve", "flag", "reject"]
