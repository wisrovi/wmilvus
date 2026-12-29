🧵 1/3 Vector DBs rarely log who mutated an embedding. wmilvus v0.4.8 adds ForensicModel + ForensicAuditDispatcher (batch_size=50, 25ms flush) writing INSERT/UPDATE/DELETE trails to _forensic_audit_log.

[Attach chart: marketing/assets/charts/03_forensic_ghost_audit_sqlite_wpipe.png]

2/3 Includes export_to_sqlite (10k) & import_from_sqlite (500) via wsqlite, WMilvusIngestStep (1,000) for WPipe, 18 examples & 38 pytest tests (1,041/1,526 stmts, 68%). Audit trails in vector DBs? pip install wmilvus==0.4.8

[Attach chart: marketing/assets/charts/01_pydantic_vector_orm_hnsw.png]

3/3 MIT · wmilvus v0.4.8 · Suite Wisrovi
📦 pip install wmilvus==0.4.8
⭐ https://github.com/wisrovi/wmilvus
🐍 https://pypi.org/project/wmilvus/
🌐 https://wisrovi.dev
🆔 https://orcid.org/0009-0005-0710-1861
#Python #Milvus #WSQLite #WPipe #WisroviSuite
