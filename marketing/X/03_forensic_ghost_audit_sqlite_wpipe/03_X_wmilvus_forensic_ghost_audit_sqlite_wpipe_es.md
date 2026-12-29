🧵 1/3 Las DBs vectoriales rara vez auditan mutaciones. wmilvus v0.4.8 añade ForensicModel + ForensicAuditDispatcher (batch_size=50, flush 25 ms) guardando trazas INSERT/UPDATE/DELETE en _forensic_audit_log.

[Adjuntar gráfico: marketing/assets/charts/03_forensic_ghost_audit_sqlite_wpipe.png]

2/3 Incluye export_to_sqlite (10k) e import_from_sqlite (500) con wsqlite, WMilvusIngestStep (1.000) para WPipe, 18 ejemplos y 38 tests pytest (1.041/1.526 sentencias, 68%). ¿Auditoría en DB vectorial? pip install wmilvus==0.4.8

[Adjuntar gráfico: marketing/assets/charts/01_pydantic_vector_orm_hnsw.png]

3/3 MIT · wmilvus v0.4.8 · Suite Wisrovi
📦 pip install wmilvus==0.4.8
⭐ https://github.com/wisrovi/wmilvus
🐍 https://pypi.org/project/wmilvus/
🌐 https://wisrovi.dev
🆔 https://orcid.org/0009-0005-0710-1861
#Python #Milvus #WSQLite #WPipe #SuiteWisrovi
