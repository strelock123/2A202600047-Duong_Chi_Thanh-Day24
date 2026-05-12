# Individual Reflection - Lab 24

**Ten:** Duong Chi Thanh  
**Module phu trach:** M3

## 1. Dong gop ky thuat

- Module da implement: M3 - Reranking
- Cac ham/class chinh da viet: `CrossEncoderReranker`, `FlashrankReranker`, `benchmark_reranker`
- So tests pass: 5/5
- Pham vi dong gop: xep lai ket qua sau retrieval, giu top-k co lien quan nhat, va tao latency benchmark de do chi phi rerank

## 2. Kien thuc hoc duoc

- Kha niem moi nhat: cross-encoder reranking va cach no khac voi BM25/dense retrieval
- Dieu bat ngo nhat: reranking chi co y nghia khi retrieval dau vao da lay du candidate co lien quan
- Ket noi voi bai giang: pipeline retrieval -> rerank -> evaluate trong production RAG

## 3. Kho khan va cach giai quyet

- Kho khan lon nhat: moi truong co the khong tai duoc model that hoac dependency nang
- Cach giai quyet: them fallback heuristic de test van pass va pipeline van chay end-to-end
- Thoi gian debug: mat mot buoi de can bang giua behavior that va fallback

## 4. Neu lam lai

- Toi se tach ro hon metric danh gia reranker voi metric danh gia retrieval
- Toi se them benchmark ro hon giua model that va fallback local
- Toi muon thu reranker tren tap du lieu lon hon va co nhieu cau hoi tinh huong hon

## 5. Tu danh gia

| Tieu chi | Tu cham (1-5) |
|----------|---------------|
| Hieu bai giang | 4 |
| Code quality | 4 |
| Teamwork | 5 |
| Problem solving | 4 |
