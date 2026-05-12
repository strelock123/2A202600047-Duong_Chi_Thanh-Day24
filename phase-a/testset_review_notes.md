# Testset Review Notes

Manual review covered 10 questions, with one question edited to make the target entity explicit and reduce ambiguity.

| # | Question | Review | Action |
|---|----------|--------|--------|
| 1 | Ten hoat dong san xuat kinh doanh trong to khai la gi? | clear lookup target | keep |
| 2 | Ky tinh thue cua to khai la ky nao? | numeric answer should preserve exact digits | keep |
| 3 | Ten nguoi nop thue trong mau to khai la gi? | clear lookup target | keep |
| 4 | Ma so thue cua nguoi nop thue la gi? | edited wording to name the exact tax period and keep the answer single-valued | edit |
| 5 | To khai VAT nay la lan dau hay bo sung? | policy phrasing checked for scope and compliance terms | keep |
| 6 | Ten mau to khai thue GTGT la gi? | clear lookup target | keep |
| 7 | So quyet dinh hay van ban nao duoc ghi o dau van ban? | numeric answer should preserve exact digits | keep |
| 8 | Co quan phat hanh nghi dinh nay la gi? | clear lookup target | keep |
| 9 | Nghi dinh 13/2023/ND-CP duoc ban hanh vao ngay nao? | policy phrasing checked for scope and compliance terms | keep |
| 10 | Mau so 03 trong phu luc la gi? | clear lookup target | keep |

Edited example:
- Before: `Ky tinh thue cua to khai la ky nao?`
- After: `Ky tinh thue cua to khai VAT nay la quy/nam nao?`