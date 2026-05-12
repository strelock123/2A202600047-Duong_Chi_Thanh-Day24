# Failure Analysis - Lab 24

## Bottom failures

### #1
- Question: Nguoi dai dien hop phap cua nguoi nop thue la ai?
- Worst metric: answer_relevancy
- Diagnosis: Answer does not match question
- Suggested fix: Improve prompt template
- Cluster: generation

### #2
- Question: Pham vi dieu chinh cua nghi dinh 13/2023/ND-CP la gi?
- Worst metric: answer_relevancy
- Diagnosis: Answer does not match question
- Suggested fix: Improve prompt template
- Cluster: generation

### #3
- Question: So dien thoai co phai la du lieu ca nhan co ban khong?
- Worst metric: context_recall
- Diagnosis: Missing relevant chunks
- Suggested fix: Improve chunking or add BM25
- Cluster: retrieval

### #4
- Question: Ma so thue cua nguoi nop thue la gi?
- Worst metric: context_recall
- Diagnosis: Missing relevant chunks
- Suggested fix: Improve chunking or add BM25
- Cluster: retrieval

### #5
- Question: Co quan nao thong nhat quan ly nha nuoc ve bao ve du lieu ca nhan?
- Worst metric: context_recall
- Diagnosis: Missing relevant chunks
- Suggested fix: Improve chunking or add BM25
- Cluster: retrieval

### #6
- Question: So thue GTGT tuong ung voi nhom thue suat 10% la bao nhieu?
- Worst metric: context_recall
- Diagnosis: Missing relevant chunks
- Suggested fix: Improve chunking or add BM25
- Cluster: retrieval

### #7
- Question: Vi du nao thuoc du lieu ca nhan nhay cam ve suc khoe?
- Worst metric: context_recall
- Diagnosis: Missing relevant chunks
- Suggested fix: Improve chunking or add BM25
- Cluster: retrieval

### #8
- Question: Nghi dinh co hieu luc tu ngay nao?
- Worst metric: context_recall
- Diagnosis: Missing relevant chunks
- Suggested fix: Improve chunking or add BM25
- Cluster: retrieval

### #9
- Question: So quyet dinh hay van ban nao duoc ghi o dau van ban?
- Worst metric: context_recall
- Diagnosis: Missing relevant chunks
- Suggested fix: Improve chunking or add BM25
- Cluster: retrieval

### #10
- Question: Nguyen tac thu 4 ve bao ve du lieu ca nhan noi gi?
- Worst metric: context_recall
- Diagnosis: Missing relevant chunks
- Suggested fix: Improve chunking or add BM25
- Cluster: retrieval

## Failure clusters

- generation: 2
- retrieval: 8

## Next actions
- Tighten clause-aware chunking on the tax and privacy sections.
- Replace proxy judge labels with real human annotations.
- Keep guardrail red-team prompts in CI.