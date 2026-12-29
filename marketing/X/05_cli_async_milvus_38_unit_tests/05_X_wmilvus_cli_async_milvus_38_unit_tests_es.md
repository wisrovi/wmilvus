🧵 1/3 Bloquear el event loop de FastAPI con Milvus degrada el rendimiento. wmilvus v0.4.8 incluye AsyncWMilvus (asyncio.to_thread), ConnectionManager (port=19530) y CLI Click (`wmilvus ping`, `wmilvus inspect`).

[Adjuntar gráfico: marketing/assets/charts/05_cli_async_client_38_unit_tests.png]

2/3 Verificado con 38 tests pytest en tests/test_wmilvus.py (1.041/1.526 sentencias, 68%) y 18 ejemplos. ¿Cómo inspeccionáis y testeáis Milvus en APIs async? pip install wmilvus==0.4.8

[Adjuntar gráfico: marketing/assets/charts/01_pydantic_vector_orm_hnsw.png]

3/3 MIT · wmilvus v0.4.8 · Suite Wisrovi
📦 pip install wmilvus==0.4.8
⭐ https://github.com/wisrovi/wmilvus
🐍 https://pypi.org/project/wmilvus/
🌐 https://wisrovi.dev
🆔 https://orcid.org/0009-0005-0710-1861
#Python #Milvus #AsyncIO #Pytest #SuiteWisrovi
