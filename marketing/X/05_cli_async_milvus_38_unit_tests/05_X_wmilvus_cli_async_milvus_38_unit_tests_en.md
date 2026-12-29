🧵 1/3 Blocking FastAPI event loops on Milvus calls hurts throughput. wmilvus v0.4.8 ships AsyncWMilvus (asyncio.to_thread), ConnectionManager (port=19530) & Click CLI (`wmilvus ping`, `wmilvus inspect`).

[Attach chart: marketing/assets/charts/05_cli_async_client_38_unit_tests.png]

2/3 Verified by 38 pytest tests in tests/test_wmilvus.py (1,041/1,526 stmts, 68% coverage) & 18 example folders. How do you inspect & test Milvus in async APIs? pip install wmilvus==0.4.8

[Attach chart: marketing/assets/charts/01_pydantic_vector_orm_hnsw.png]

3/3 MIT · wmilvus v0.4.8 · Suite Wisrovi
📦 pip install wmilvus==0.4.8
⭐ https://github.com/wisrovi/wmilvus
🐍 https://pypi.org/project/wmilvus/
🌐 https://wisrovi.dev
🆔 https://orcid.org/0009-0005-0710-1861
#Python #Milvus #AsyncIO #Pytest #WisroviSuite
