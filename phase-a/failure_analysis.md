# Failure Analysis

Bottom-10 questions were grouped into clusters to make the fix path explicit.

## Generation Cluster

- Question: Nguoi dai dien hop phap cua nguoi nop thue la ai?
- Worst metric: answer_relevancy (0.0000)
- Diagnosis: Answer does not match question
- Suggested fix: Improve prompt template
- Question: Pham vi dieu chinh cua nghi dinh 13/2023/ND-CP la gi?
- Worst metric: answer_relevancy (0.0000)
- Diagnosis: Answer does not match question
- Suggested fix: Improve prompt template

## Retrieval Cluster

- Question: So dien thoai co phai la du lieu ca nhan co ban khong?
- Worst metric: context_recall (0.0000)
- Diagnosis: Missing relevant chunks
- Suggested fix: Improve chunking or add BM25
- Question: Ma so thue cua nguoi nop thue la gi?
- Worst metric: context_recall (0.0000)
- Diagnosis: Missing relevant chunks
- Suggested fix: Improve chunking or add BM25
- Question: Co quan nao thong nhat quan ly nha nuoc ve bao ve du lieu ca nhan?
- Worst metric: context_recall (0.0000)
- Diagnosis: Missing relevant chunks
- Suggested fix: Improve chunking or add BM25

## Cluster Summary

- generation: 2
- retrieval: 8

## Technical Fixes

- Add metadata-aware reranking for policy and numeric questions.
- Tighten chunk boundaries around exact-number clauses and legal scope sentences.
- Use answer validation to avoid mixing tax and privacy snippets in one response.