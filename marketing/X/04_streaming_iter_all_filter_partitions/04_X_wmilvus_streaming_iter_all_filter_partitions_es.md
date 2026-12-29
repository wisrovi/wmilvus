🧵 1/3 Cargar colecciones Milvus en RAM tumba los workers. wmilvus v0.4.8 añade streaming iter_all(batch_size=1000) + build_filter_expr con 9 operadores tipados (eq, ne, gt, gte, lt, lte, like, contains, in).

[Adjuntar gráfico: marketing/assets/charts/04_streaming_iter_all_filter_by_partitions.png]

2/3 Incluye enrutamiento partition_names, delete_by_expr y automigración add_collection_field. ¿Cómo pagináis y filtráis colecciones grandes sin OOM? pip install wmilvus==0.4.8

[Adjuntar gráfico: marketing/assets/charts/02_hybrid_rrf_range_search_write_buffer.png]

3/3 MIT · wmilvus v0.4.8 · Suite Wisrovi
📦 pip install wmilvus==0.4.8
⭐ https://github.com/wisrovi/wmilvus
🐍 https://pypi.org/project/wmilvus/
🌐 https://wisrovi.dev
🆔 https://orcid.org/0009-0005-0710-1861
#Python #Milvus #VectorDB #IngenieriaDeDatos #SuiteWisrovi
