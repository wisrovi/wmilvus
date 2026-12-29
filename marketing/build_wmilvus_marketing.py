#!/usr/bin/env python3
"""Generate 6-platform bilingual (EN/ES) marketing assets and A6 7-page companion PDFs
for wmilvus v0.4.8 using verified repository facts and dark-theme PNG charts.
"""

import csv
import html as html_lib
import re
import subprocess
import tempfile
from datetime import date, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MKT = ROOT / "marketing"
CHROME = "/usr/bin/google-chrome"
REPO_URL = "https://github.com/wisrovi/wmilvus"
PYPI_URL = "https://pypi.org/project/wmilvus/"
ORCID_URL = "https://orcid.org/0009-0005-0710-1861"
SUITE_URL = "https://wisrovi.dev"
AUTHOR_EN = f"William Steve Rodriguez Villamizar (Wisrovi) · {ORCID_URL}"
AUTHOR_ES = f"William Steve Rodriguez Villamizar (Wisrovi) · {ORCID_URL}"

CHART_LABELS = {
    "01_pydantic_vector_orm_hnsw.png": (
        "wmilvus v0.4.8 Pydantic Vector ORM & Index Surface",
        "ORM Vectorial Pydantic wmilvus v0.4.8 y Superficie de Índices",
    ),
    "02_hybrid_rrf_range_search_write_buffer.png": (
        "WriteBuffer Coalescing & Hybrid/Range Search Defaults",
        "Coalescencia WriteBuffer y Parámetros de Búsqueda Híbrida/Rango",
    ),
    "03_forensic_ghost_audit_sqlite_wpipe.png": (
        "Forensic Ghost Audit, WSQLite Backup & WPipe Ingestion",
        "Auditoría Forense Ghost, Backup WSQLite e Ingesta WPipe",
    ),
    "04_streaming_iter_all_filter_by_partitions.png": (
        "iter_all() Cursor Streaming, build_filter_expr & Partition Routing",
        "Streaming iter_all(), build_filter_expr y Enrutamiento por Particiones",
    ),
    "05_cli_async_client_38_unit_tests.png": (
        "wmilvus CLI (ping/inspect), AsyncWMilvus, ConnectionManager & 38 Tests",
        "CLI wmilvus (ping/inspect), AsyncWMilvus, ConnectionManager y 38 Tests",
    ),
}

TOPICS = [
    {
        "nn": "01",
        "slug": "pydantic_vector_orm_hnsw",
        "title_en": "Type-Safe Milvus in Python: Pydantic v2 Vector ORM, HNSW & Async Client (v0.4.8)",
        "title_es": "Milvus con Tipado Seguro en Python: ORM Vectorial Pydantic v2, HNSW y Cliente Async (v0.4.8)",
        "hook_en": (
            "Raw pymilvus dictionaries leak schema bugs into production. wmilvus v0.4.8 maps "
            "Pydantic v2 models directly to Milvus collections via FieldVector (5 MetricType, "
            "5 IndexType), WMilvus + AsyncWMilvus, and auto-migration."
        ),
        "hook_es": (
            "Los diccionarios crudos en pymilvus filtran errores de esquema a producción. "
            "wmilvus v0.4.8 mapea modelos Pydantic v2 a colecciones Milvus con FieldVector "
            "(5 MetricType, 5 IndexType), WMilvus + AsyncWMilvus y automigración."
        ),
        "dilemma_en": (
            "Direct Milvus SDK calls force teams to maintain brittle parallel field lists, "
            "manual vector dimension checks, and untyped hit dictionaries. Falling back to "
            "dynamic $meta fields hides schema drift until queries fail."
        ),
        "dilemma_es": (
            "Usar el SDK de Milvus directamente obliga a mantener listas paralelas de campos, "
            "validar dimensiones a mano y parsear diccionarios sin tipar. Delegar todo a "
            "$meta oculta la deriva de esquema hasta que fallan las consultas."
        ),
        "arch_en": (
            "FieldVector attaches vector metadata (default dim=128, MetricType: COSINE/L2/IP/"
            "HAMMING/JACCARD, IndexType: HNSW/IVF_FLAT/FLAT/IVF_SQ8/IVF_PQ, HNSW M=16, "
            "efConstruction=200) and defaults to default_factory=list. Scalar fields map to "
            "explicit VARCHAR, INT64, DOUBLE, BOOL, ARRAY, and JSON columns, with "
            "add_collection_field auto-migration and scalar-only model support."
        ),
        "arch_es": (
            "FieldVector adjunta metadatos vectoriales (dim=128 por defecto, MetricType: "
            "COSINE/L2/IP/HAMMING/JACCARD, IndexType: HNSW/IVF_FLAT/FLAT/IVF_SQ8/IVF_PQ, "
            "HNSW M=16, efConstruction=200) con default_factory=list. Los escalares mapean "
            "a columnas VARCHAR, INT64, DOUBLE, BOOL, ARRAY y JSON con automigración."
        ),
        "tradeoff_en": (
            "Backed by 18 runnable example folders (examples/01_crud through "
            "25_high_performance_writes) and 38 unit tests in tests/test_wmilvus.py "
            "covering 1,041 of 1,526 statements (68% coverage)."
        ),
        "tradeoff_es": (
            "Respaldado por 18 carpetas de ejemplos ejecutables (examples/01_crud hasta "
            "25_high_performance_writes) y 38 tests unitarios en tests/test_wmilvus.py "
            "con 1.041 de 1.526 sentencias cubiertas (68% de cobertura)."
        ),
        "bullets_en": [
            "FieldVector supports 5 MetricType & 5 IndexType enums (HNSW M=16, efConstruction=200)",
            "Sync WMilvus & AsyncWMilvus clients with explicit column mapping & auto-migration",
            "18 example folders and 38 unit tests (1,041 / 1,526 statements, 68% coverage)",
            "Pure scalar models & INT64/VARCHAR primary keys supported out of the box",
        ],
        "bullets_es": [
            "FieldVector soporta 5 MetricType y 5 IndexType (HNSW M=16, efConstruction=200)",
            "Clientes WMilvus y AsyncWMilvus con mapeo explícito de columnas y automigración",
            "18 carpetas de ejemplos y 38 tests unitarios (1.041 / 1.526 sentencias, 68%)",
            "Soporte nativo para modelos puramente escalares y claves primarias INT64/VARCHAR",
        ],
        "snippet_12": (
            "from pydantic import BaseModel\n"
            "from wmilvus import FieldVector, IndexType, MetricType, WMilvus\n\n"
            "class FaceEntity(BaseModel):\n"
            "    id: str\n"
            "    name: str\n"
            "    embedding: list[float] = FieldVector(\n"
            "        dim=128,\n"
            "        metric_type=MetricType.COSINE,\n"
            "        index_type=IndexType.HNSW,\n"
            "    )\n\n"
            "with WMilvus(FaceEntity) as db:\n"
            "    db.insert(FaceEntity(id=\"u_01\", name=\"Ada\", embedding=[0.1] * 128))\n"
            "    matches = db.search_similar(vector=[0.1] * 128, top_k=5)\n"
            "    print(matches[0].name)"
        ),
        "snippet_12_es": (
            "from pydantic import BaseModel\n"
            "from wmilvus import FieldVector, IndexType, MetricType, WMilvus\n\n"
            "class FaceEntity(BaseModel):\n"
            "    id: str\n"
            "    name: str\n"
            "    embedding: list[float] = FieldVector(\n"
            "        dim=128,\n"
            "        metric_type=MetricType.COSINE,\n"
            "        index_type=IndexType.HNSW,\n"
            "    )\n\n"
            "with WMilvus(FaceEntity) as db:\n"
            "    db.insert(FaceEntity(id=\"u_01\", name=\"Ada\", embedding=[0.1] * 128))\n"
            "    matches = db.search_similar(vector=[0.1] * 128, top_k=5)\n"
            "    print(matches[0].name)"
        ),
        "sub1_en": "Pydantic v2 Vector ORM · 5 Metrics & 5 Indexes · v0.4.8",
        "sub1_es": "ORM Vectorial Pydantic v2 · 5 Métricas y 5 Índices · v0.4.8",
        "svg_en": (
            '<svg viewBox="0 0 280 120" width="100%" style="background:#020617;border-radius:8px;border:1px solid #334155;">'
            '<rect x="10" y="14" width="115" height="38" rx="6" fill="#0f172a" stroke="#38bdf8" stroke-width="1.5"/>'
            '<text x="67" y="31" fill="#38bdf8" font-size="8" font-weight="bold" text-anchor="middle">Pydantic Model</text>'
            '<text x="67" y="43" fill="#cbd5e1" font-size="6.7" text-anchor="middle">FieldVector(HNSW, COSINE)</text>'
            '<line x1="125" y1="33" x2="152" y2="33" stroke="#10b981" stroke-width="2"/>'
            '<rect x="155" y="14" width="115" height="38" rx="6" fill="#0f172a" stroke="#10b981" stroke-width="1.5"/>'
            '<text x="212" y="31" fill="#10b981" font-size="8" font-weight="bold" text-anchor="middle">WMilvus / Async</text>'
            '<text x="212" y="43" fill="#cbd5e1" font-size="6.7" text-anchor="middle">Schema + Auto-Migration</text>'
            '<rect x="20" y="68" width="240" height="38" rx="6" fill="#0f172a" stroke="#6366f1" stroke-width="1.5"/>'
            '<text x="140" y="85" fill="#a5b4fc" font-size="7.6" font-weight="bold" text-anchor="middle">5 MetricType · 5 IndexType · 18 Examples</text>'
            '<text x="140" y="97" fill="#e2e8f0" font-size="6.5" text-anchor="middle">38 Unit Tests · 1,041 / 1,526 Stmts (68% Coverage)</text>'
            '</svg>'
        ),
        "svg_es": (
            '<svg viewBox="0 0 280 120" width="100%" style="background:#020617;border-radius:8px;border:1px solid #334155;">'
            '<rect x="10" y="14" width="115" height="38" rx="6" fill="#0f172a" stroke="#38bdf8" stroke-width="1.5"/>'
            '<text x="67" y="31" fill="#38bdf8" font-size="8" font-weight="bold" text-anchor="middle">Modelo Pydantic</text>'
            '<text x="67" y="43" fill="#cbd5e1" font-size="6.7" text-anchor="middle">FieldVector(HNSW, COSINE)</text>'
            '<line x1="125" y1="33" x2="152" y2="33" stroke="#10b981" stroke-width="2"/>'
            '<rect x="155" y="14" width="115" height="38" rx="6" fill="#0f172a" stroke="#10b981" stroke-width="1.5"/>'
            '<text x="212" y="31" fill="#10b981" font-size="8" font-weight="bold" text-anchor="middle">WMilvus / Async</text>'
            '<text x="212" y="43" fill="#cbd5e1" font-size="6.7" text-anchor="middle">Esquema + Automigración</text>'
            '<rect x="20" y="68" width="240" height="38" rx="6" fill="#0f172a" stroke="#6366f1" stroke-width="1.5"/>'
            '<text x="140" y="85" fill="#a5b4fc" font-size="7.5" font-weight="bold" text-anchor="middle">5 MetricType · 5 IndexType · 18 Ejemplos</text>'
            '<text x="140" y="97" fill="#e2e8f0" font-size="6.5" text-anchor="middle">38 Tests · 1.041 / 1.526 Sentencias (68% Cobertura)</text>'
            '</svg>'
        ),
        "x_t1_en": (
            "🧵 1/3 Raw pymilvus dicts leak schema bugs. wmilvus v0.4.8 maps Pydantic v2 models "
            "to Milvus via FieldVector: 5 MetricType (COSINE/L2/IP/HAMMING/JACCARD) & 5 IndexType "
            "(HNSW M=16, efConstruction=200)."
        ),
        "x_t1_es": (
            "🧵 1/3 Los dicts crudos en pymilvus filtran bugs de esquema. wmilvus v0.4.8 mapea "
            "modelos Pydantic v2 a Milvus con FieldVector: 5 MetricType (COSINE/L2/IP/HAMMING/"
            "JACCARD) y 5 IndexType (HNSW M=16, efConstruction=200)."
        ),
        "x_t2_en": (
            "2/3 Ships WMilvus + AsyncWMilvus, explicit column auto-migration, scalar-only models, "
            "18 example folders & 38 pytest tests (1,041/1,526 stmts, 68% coverage). Typed ORM or "
            "raw SDK? Try: pip install wmilvus==0.4.8"
        ),
        "x_t2_es": (
            "2/3 Incluye WMilvus + AsyncWMilvus, automigración explícita, modelos escalares, "
            "18 ejemplos y 38 tests pytest (1.041/1.526 sentencias, 68%). ¿ORM tipado o SDK "
            "crudo? Prueba: pip install wmilvus==0.4.8"
        ),
        "short_cmd": "pip install wmilvus==0.4.8",
        "install_cmd": "pip install wmilvus==0.4.8",
        "chart": "01_pydantic_vector_orm_hnsw.png",
        "chart2": "02_hybrid_rrf_range_search_write_buffer.png",
        "tags_en": "python, milvus, pydantic, vectordb",
        "tags_es": "python, milvus, vectordb, spanish",
        "hashtags_en": "#Python #Milvus #Pydantic #VectorDB #WisroviSuite",
        "hashtags_es": "#Python #Milvus #Pydantic #VectorDB #SuiteWisrovi",
        "question_en": (
            "How do you enforce vector dimension and scalar schema consistency across "
            "Milvus collections in Python services?"
        ),
        "question_es": (
            "¿Cómo garantizáis la consistencia de dimensiones vectoriales y esquemas "
            "escalares en vuestras colecciones Milvus en Python?"
        ),
    },
    {
        "nn": "02",
        "slug": "hybrid_rrf_range_search_write_buffer",
        "title_en": "Hybrid RRF, Range Search & 25ms WriteBuffer Coalescing in wmilvus v0.4.8",
        "title_es": "Búsqueda Híbrida RRF, Búsqueda por Rango y WriteBuffer de 25 ms en wmilvus v0.4.8",
        "hook_en": (
            "Calling flush() after every Milvus insert fragments segments, while naive KNN "
            "ignores metadata thresholds. wmilvus v0.4.8 pairs WriteBuffer (25 ms / 50-item "
            "micro-batching) with search_hybrid (RRFRanker) and search_range."
        ),
        "hook_es": (
            "Llamar flush() tras cada insert fragmenta segmentos en Milvus y el KNN simple "
            "ignora umbrales de metadatos. wmilvus v0.4.8 combina WriteBuffer (micro-batches "
            "25 ms / 50 ítems) con search_hybrid (RRFRanker) y search_range."
        ),
        "dilemma_en": (
            "Microservices issuing single-record writes suffer high gRPC round-trip overhead "
            "and premature segment sealing when auto-flushing. Meanwhile, retrieval pipelines "
            "need typed filter_by expressions, radius thresholds, and hybrid rankers."
        ),
        "dilemma_es": (
            "Los microservicios con escrituras unitarias sufren latencia gRPC y sellado "
            "prematuro de segmentos con auto-flush. Además, la recuperación exige filtros "
            "tipados filter_by, umbrales radius y rankers híbridos."
        ),
        "arch_en": (
            "With auto_flush=False by default, WriteBuffer runs a background daemon thread "
            "(queue maxsize=50,000, window_ms=25.0, max_size=50) coalescing individual "
            "inserts/upserts. Retrieval exposes search_hybrid (RRFRanker/WeightedRanker), "
            "search_range (radius=0.8, top_k=10), filter_by, and iter_all streaming."
        ),
        "arch_es": (
            "Con auto_flush=False por defecto, WriteBuffer ejecuta un hilo daemon en segundo "
            "plano (cola maxsize=50.000, window_ms=25,0, max_size=50) coalesciendo escrituras. "
            "En lectura expone search_hybrid (RRFRanker/WeightedRanker), search_range "
            "(radius=0,8, top_k=10), filter_by y streaming iter_all."
        ),
        "tradeoff_en": (
            "Single-record updates also support explicit data_before injection and an LRU "
            "entity cache, while update_batch executes bulk updates with vector preservation."
        ),
        "tradeoff_es": (
            "Las actualizaciones unitarias admiten inyección explícita data_before y caché LRU "
            "de entidades, mientras update_batch ejecuta lotes preservando vectores."
        ),
        "bullets_en": [
            "WriteBuffer daemon coalesces writes in 25.0 ms / 50-item batches (50,000 queue)",
            "search_hybrid (RRFRanker / WeightedRanker) & search_range (radius=0.8, top_k=10)",
            "auto_flush=False by default + update_batch & iter_all streaming iterators",
            "Typed filter_by query builder (gte, in, contains) with vector preservation",
        ],
        "bullets_es": [
            "Daemon WriteBuffer agrupa escrituras en ventanas de 25,0 ms / 50 ítems (cola 50.000)",
            "search_hybrid (RRFRanker / WeightedRanker) y search_range (radius=0,8, top_k=10)",
            "auto_flush=False por defecto + update_batch e iteradores streaming iter_all",
            "Constructor filter_by tipado (gte, in, contains) con preservación vectorial",
        ],
        "snippet_12": (
            "from wmilvus import FieldVector, MetricType, RRFRanker, WMilvus\n"
            "from pydantic import BaseModel\n\n"
            "class DocChunk(BaseModel):\n"
            "    id: str\n"
            "    title: str\n"
            "    embedding: list[float] = FieldVector(dim=64, metric_type=MetricType.COSINE)\n\n"
            "with WMilvus(DocChunk, write_buffer=True) as db:\n"
            "    db.insert(DocChunk(id=\"d1\", title=\"HNSW\", embedding=[0.2] * 64))\n"
            "    db.flush()\n"
            "    ranged = db.search_range(vector=[0.2] * 64, radius=0.8, top_k=10)\n"
            "    hybrid = db.search_hybrid(\n"
            "        vector=[0.2] * 64, text_query=\"HNSW\", text_field=\"title\",\n"
            "        ranker=RRFRanker(), top_k=5,\n"
            "    )"
        ),
        "snippet_12_es": (
            "from wmilvus import FieldVector, MetricType, RRFRanker, WMilvus\n"
            "from pydantic import BaseModel\n\n"
            "class DocChunk(BaseModel):\n"
            "    id: str\n"
            "    title: str\n"
            "    embedding: list[float] = FieldVector(dim=64, metric_type=MetricType.COSINE)\n\n"
            "with WMilvus(DocChunk, write_buffer=True) as db:\n"
            "    db.insert(DocChunk(id=\"d1\", title=\"HNSW\", embedding=[0.2] * 64))\n"
            "    db.flush()\n"
            "    ranged = db.search_range(vector=[0.2] * 64, radius=0.8, top_k=10)\n"
            "    hybrid = db.search_hybrid(\n"
            "        vector=[0.2] * 64, text_query=\"HNSW\", text_field=\"title\",\n"
            "        ranker=RRFRanker(), top_k=5,\n"
            "    )"
        ),
        "sub1_en": "WriteBuffer (25ms/50) · RRFRanker Hybrid & Range Search",
        "sub1_es": "WriteBuffer (25ms/50) · Búsqueda Híbrida RRFRanker y Rango",
        "svg_en": (
            '<svg viewBox="0 0 280 120" width="100%" style="background:#020617;border-radius:8px;border:1px solid #334155;">'
            '<rect x="10" y="14" width="115" height="38" rx="6" fill="#0f172a" stroke="#38bdf8" stroke-width="1.5"/>'
            '<text x="67" y="31" fill="#38bdf8" font-size="8" font-weight="bold" text-anchor="middle">WriteBuffer</text>'
            '<text x="67" y="43" fill="#cbd5e1" font-size="6.7" text-anchor="middle">25ms / 50 items (50k queue)</text>'
            '<line x1="125" y1="33" x2="152" y2="33" stroke="#10b981" stroke-width="2"/>'
            '<rect x="155" y="14" width="115" height="38" rx="6" fill="#0f172a" stroke="#10b981" stroke-width="1.5"/>'
            '<text x="212" y="31" fill="#10b981" font-size="8" font-weight="bold" text-anchor="middle">auto_flush=False</text>'
            '<text x="212" y="43" fill="#cbd5e1" font-size="6.7" text-anchor="middle">Batch Upsert + LRU Cache</text>'
            '<rect x="20" y="68" width="240" height="38" rx="6" fill="#0f172a" stroke="#6366f1" stroke-width="1.5"/>'
            '<text x="140" y="85" fill="#a5b4fc" font-size="7.5" font-weight="bold" text-anchor="middle">search_hybrid (RRFRanker) + search_range (0.8)</text>'
            '<text x="140" y="97" fill="#e2e8f0" font-size="6.5" text-anchor="middle">filter_by + iter_all Streaming + update_batch</text>'
            '</svg>'
        ),
        "svg_es": (
            '<svg viewBox="0 0 280 120" width="100%" style="background:#020617;border-radius:8px;border:1px solid #334155;">'
            '<rect x="10" y="14" width="115" height="38" rx="6" fill="#0f172a" stroke="#38bdf8" stroke-width="1.5"/>'
            '<text x="67" y="31" fill="#38bdf8" font-size="8" font-weight="bold" text-anchor="middle">WriteBuffer</text>'
            '<text x="67" y="43" fill="#cbd5e1" font-size="6.7" text-anchor="middle">25ms / 50 ítems (cola 50k)</text>'
            '<line x1="125" y1="33" x2="152" y2="33" stroke="#10b981" stroke-width="2"/>'
            '<rect x="155" y="14" width="115" height="38" rx="6" fill="#0f172a" stroke="#10b981" stroke-width="1.5"/>'
            '<text x="212" y="31" fill="#10b981" font-size="8" font-weight="bold" text-anchor="middle">auto_flush=False</text>'
            '<text x="212" y="43" fill="#cbd5e1" font-size="6.7" text-anchor="middle">Upsert en Lote + Caché LRU</text>'
            '<rect x="20" y="68" width="240" height="38" rx="6" fill="#0f172a" stroke="#6366f1" stroke-width="1.5"/>'
            '<text x="140" y="85" fill="#a5b4fc" font-size="7.5" font-weight="bold" text-anchor="middle">search_hybrid (RRFRanker) + search_range (0,8)</text>'
            '<text x="140" y="97" fill="#e2e8f0" font-size="6.5" text-anchor="middle">filter_by + Streaming iter_all + update_batch</text>'
            '</svg>'
        ),
        "x_t1_en": (
            "🧵 1/3 Flushing after every Milvus insert fragments segments. wmilvus v0.4.8 sets "
            "auto_flush=False and adds WriteBuffer: a daemon thread coalescing writes in 25.0 ms "
            "/ 50-item batches (queue maxsize=50,000)."
        ),
        "x_t1_es": (
            "🧵 1/3 Hacer flush() tras cada insert fragmenta segmentos en Milvus. wmilvus v0.4.8 "
            "usa auto_flush=False y WriteBuffer: un hilo daemon que agrupa escrituras en "
            "ventanas de 25,0 ms / 50 ítems (cola 50.000)."
        ),
        "x_t2_en": (
            "2/3 On reads: search_hybrid (RRFRanker / WeightedRanker), search_range (radius=0.8, "
            "top_k=10), filter_by & iter_all streaming. How do you coalesce vector writes? "
            "pip install wmilvus==0.4.8"
        ),
        "x_t2_es": (
            "2/3 En lectura: search_hybrid (RRFRanker / WeightedRanker), search_range (radius=0,8, "
            "top_k=10), filter_by y streaming iter_all. ¿Cómo agrupáis escrituras vectoriales? "
            "pip install wmilvus==0.4.8"
        ),
        "short_cmd": "pip install wmilvus==0.4.8",
        "install_cmd": "pip install wmilvus==0.4.8",
        "chart": "02_hybrid_rrf_range_search_write_buffer.png",
        "chart2": "01_pydantic_vector_orm_hnsw.png",
        "tags_en": "python, milvus, vectordb, performance",
        "tags_es": "python, milvus, rendimiento, spanish",
        "hashtags_en": "#Python #Milvus #HybridSearch #VectorDB #WisroviSuite",
        "hashtags_es": "#Python #Milvus #BusquedaHibrida #VectorDB #SuiteWisrovi",
        "question_en": (
            "Do you coalesce single-record vector writes in a background buffer, or push "
            "every microservice request straight to Milvus?"
        ),
        "question_es": (
            "¿Agrupáis las escrituras vectoriales unitarias en un buffer en segundo plano "
            "o enviáis cada petición directa a Milvus?"
        ),
    },
    {
        "nn": "03",
        "slug": "forensic_ghost_audit_sqlite_wpipe",
        "title_en": "Forensic Ghost Audit, WSQLite Backup & WPipe Ingestion in wmilvus v0.4.8",
        "title_es": "Auditoría Forense Ghost, Backup WSQLite e Ingesta WPipe en wmilvus v0.4.8",
        "hook_en": (
            "Vector databases rarely track who mutated an embedding or offer zero-dependency "
            "local backups. wmilvus v0.4.8 ships ForensicModel (_forensic_audit_log), "
            "export_to_sqlite/import_from_sqlite, and WMilvusIngestStep."
        ),
        "hook_es": (
            "Las bases vectoriales rara vez registran quién mutó un embedding ni ofrecen "
            "backups locales sin dependencias extra. wmilvus v0.4.8 incluye ForensicModel "
            "(_forensic_audit_log), export_to_sqlite/import_from_sqlite y WMilvusIngestStep."
        ),
        "dilemma_en": (
            "Regulated AI pipelines need immutable INSERT/UPDATE/SOFT_DELETE/HARD_DELETE "
            "audit trails without adding 100+ ms synchronous overhead per write, plus portable "
            "SQLite snapshots and standardized pipeline ingestion steps."
        ),
        "dilemma_es": (
            "Los pipelines de IA regulados exigen trazabilidad INSERT/UPDATE/SOFT_DELETE/"
            "HARD_DELETE sin sumar latencia síncrona por escritura, además de snapshots "
            "portables en SQLite y pasos de ingesta estándar."
        ),
        "arch_en": (
            "Models inheriting ForensicModel dispatch events via ForensicAuditDispatcher "
            "(batch_size=50, flush_interval=0.025s, queue=50,000) into _forensic_audit_log. "
            "export_to_sqlite (limit=10,000) and import_from_sqlite (batch_size=500) use "
            "wsqlite>=1.5.0, while WMilvusIngestStep (batch_size=1,000) plugs into WPipe."
        ),
        "arch_es": (
            "Los modelos que heredan de ForensicModel envían eventos vía ForensicAuditDispatcher "
            "(batch_size=50, flush_interval=0,025 s, cola 50.000) a _forensic_audit_log. "
            "export_to_sqlite (limit=10.000) e import_from_sqlite (batch_size=500) usan "
            "wsqlite>=1.5.0, y WMilvusIngestStep (batch_size=1.000) integra con WPipe."
        ),
        "tradeoff_en": (
            "Every integration is verified in tests/test_wmilvus.py (38 unit tests, 1,041 of "
            "1,526 statements covered = 68% coverage) alongside 18 self-contained examples."
        ),
        "tradeoff_es": (
            "Cada integración está verificada en tests/test_wmilvus.py (38 tests unitarios, "
            "1.041 de 1.526 sentencias cubiertas = 68% de cobertura) junto a 18 ejemplos."
        ),
        "bullets_en": [
            "ForensicAuditDispatcher (batch_size=50, 25ms flush) writes _forensic_audit_log",
            "export_to_sqlite (limit=10,000) & import_from_sqlite (batch_size=500) via wsqlite",
            "WMilvusIngestStep (batch_size=1,000) for WPipe + 38 pytest tests (68% coverage)",
            "Tracks INSERT, UPDATE, SOFT_DELETE & HARD_DELETE with ISO-8601 serialization",
        ],
        "bullets_es": [
            "ForensicAuditDispatcher (batch_size=50, flush 25 ms) escribe en _forensic_audit_log",
            "export_to_sqlite (limit=10.000) e import_from_sqlite (batch_size=500) vía wsqlite",
            "WMilvusIngestStep (batch_size=1.000) para WPipe + 38 tests pytest (68% cobertura)",
            "Registra INSERT, UPDATE, SOFT_DELETE y HARD_DELETE con serialización ISO-8601",
        ],
        "snippet_12": (
            "from wmilvus import (\n"
            "    FieldVector, ForensicModel, WMilvus,\n"
            "    WMilvusIngestStep, export_to_sqlite, import_from_sqlite,\n"
            ")\n\n"
            "class AuditedFace(ForensicModel):\n"
            "    id: str\n"
            "    embedding: list[float] = FieldVector(dim=128)\n\n"
            "step = WMilvusIngestStep(AuditedFace, batch_size=1000)\n"
            "step.process([AuditedFace(id=\"a1\", embedding=[0.1] * 128)])\n"
            "with WMilvus(AuditedFace) as db:\n"
            "    export_to_sqlite(db, AuditedFace, \"backup.db\", limit=10000)\n"
            "    import_from_sqlite(db, AuditedFace, \"backup.db\", batch_size=500)"
        ),
        "snippet_12_es": (
            "from wmilvus import (\n"
            "    FieldVector, ForensicModel, WMilvus,\n"
            "    WMilvusIngestStep, export_to_sqlite, import_from_sqlite,\n"
            ")\n\n"
            "class AuditedFace(ForensicModel):\n"
            "    id: str\n"
            "    embedding: list[float] = FieldVector(dim=128)\n\n"
            "step = WMilvusIngestStep(AuditedFace, batch_size=1000)\n"
            "step.process([AuditedFace(id=\"a1\", embedding=[0.1] * 128)])\n"
            "with WMilvus(AuditedFace) as db:\n"
            "    export_to_sqlite(db, AuditedFace, \"backup.db\", limit=10000)\n"
            "    import_from_sqlite(db, AuditedFace, \"backup.db\", batch_size=500)"
        ),
        "sub1_en": "Forensic Ghost Audit · WSQLite Backup · WPipe Step",
        "sub1_es": "Auditoría Forense Ghost · Backup WSQLite · Paso WPipe",
        "svg_en": (
            '<svg viewBox="0 0 280 120" width="100%" style="background:#020617;border-radius:8px;border:1px solid #334155;">'
            '<rect x="10" y="14" width="115" height="38" rx="6" fill="#0f172a" stroke="#38bdf8" stroke-width="1.5"/>'
            '<text x="67" y="31" fill="#38bdf8" font-size="7.8" font-weight="bold" text-anchor="middle">ForensicModel</text>'
            '<text x="67" y="43" fill="#cbd5e1" font-size="6.5" text-anchor="middle">Dispatcher (50 / 25ms)</text>'
            '<line x1="125" y1="33" x2="152" y2="33" stroke="#10b981" stroke-width="2"/>'
            '<rect x="155" y="14" width="115" height="38" rx="6" fill="#0f172a" stroke="#10b981" stroke-width="1.5"/>'
            '<text x="212" y="31" fill="#10b981" font-size="7.6" font-weight="bold" text-anchor="middle">_forensic_audit_log</text>'
            '<text x="212" y="43" fill="#cbd5e1" font-size="6.4" text-anchor="middle">INSERT / UPDATE / DELETE</text>'
            '<rect x="20" y="68" width="240" height="38" rx="6" fill="#0f172a" stroke="#6366f1" stroke-width="1.5"/>'
            '<text x="140" y="85" fill="#a5b4fc" font-size="7.5" font-weight="bold" text-anchor="middle">export_to_sqlite (10k) + import_from_sqlite (500)</text>'
            '<text x="140" y="97" fill="#e2e8f0" font-size="6.5" text-anchor="middle">WMilvusIngestStep (1,000) · 38 Tests · 68% Coverage</text>'
            '</svg>'
        ),
        "svg_es": (
            '<svg viewBox="0 0 280 120" width="100%" style="background:#020617;border-radius:8px;border:1px solid #334155;">'
            '<rect x="10" y="14" width="115" height="38" rx="6" fill="#0f172a" stroke="#38bdf8" stroke-width="1.5"/>'
            '<text x="67" y="31" fill="#38bdf8" font-size="7.8" font-weight="bold" text-anchor="middle">ForensicModel</text>'
            '<text x="67" y="43" fill="#cbd5e1" font-size="6.5" text-anchor="middle">Dispatcher (50 / 25ms)</text>'
            '<line x1="125" y1="33" x2="152" y2="33" stroke="#10b981" stroke-width="2"/>'
            '<rect x="155" y="14" width="115" height="38" rx="6" fill="#0f172a" stroke="#10b981" stroke-width="1.5"/>'
            '<text x="212" y="31" fill="#10b981" font-size="7.6" font-weight="bold" text-anchor="middle">_forensic_audit_log</text>'
            '<text x="212" y="43" fill="#cbd5e1" font-size="6.4" text-anchor="middle">INSERT / UPDATE / DELETE</text>'
            '<rect x="20" y="68" width="240" height="38" rx="6" fill="#0f172a" stroke="#6366f1" stroke-width="1.5"/>'
            '<text x="140" y="85" fill="#a5b4fc" font-size="7.4" font-weight="bold" text-anchor="middle">export_to_sqlite (10k) + import_from_sqlite (500)</text>'
            '<text x="140" y="97" fill="#e2e8f0" font-size="6.5" text-anchor="middle">WMilvusIngestStep (1.000) · 38 Tests · 68% Cobertura</text>'
            '</svg>'
        ),
        "x_t1_en": (
            "🧵 1/3 Vector DBs rarely log who mutated an embedding. wmilvus v0.4.8 adds "
            "ForensicModel + ForensicAuditDispatcher (batch_size=50, 25ms flush) writing "
            "INSERT/UPDATE/DELETE trails to _forensic_audit_log."
        ),
        "x_t1_es": (
            "🧵 1/3 Las DBs vectoriales rara vez auditan mutaciones. wmilvus v0.4.8 añade "
            "ForensicModel + ForensicAuditDispatcher (batch_size=50, flush 25 ms) guardando "
            "trazas INSERT/UPDATE/DELETE en _forensic_audit_log."
        ),
        "x_t2_en": (
            "2/3 Includes export_to_sqlite (10k) & import_from_sqlite (500) via wsqlite, "
            "WMilvusIngestStep (1,000) for WPipe, 18 examples & 38 pytest tests (1,041/1,526 "
            "stmts, 68%). Audit trails in vector DBs? pip install wmilvus==0.4.8"
        ),
        "x_t2_es": (
            "2/3 Incluye export_to_sqlite (10k) e import_from_sqlite (500) con wsqlite, "
            "WMilvusIngestStep (1.000) para WPipe, 18 ejemplos y 38 tests pytest (1.041/1.526 "
            "sentencias, 68%). ¿Auditoría en DB vectorial? pip install wmilvus==0.4.8"
        ),
        "short_cmd": "pip install wmilvus==0.4.8",
        "install_cmd": "pip install wmilvus==0.4.8",
        "chart": "03_forensic_ghost_audit_sqlite_wpipe.png",
        "chart2": "01_pydantic_vector_orm_hnsw.png",
        "tags_en": "python, milvus, sqlite, opensource",
        "tags_es": "python, milvus, sqlite, spanish",
        "hashtags_en": "#Python #Milvus #WSQLite #WPipe #WisroviSuite",
        "hashtags_es": "#Python #Milvus #WSQLite #WPipe #SuiteWisrovi",
        "question_en": (
            "How do you handle audit logging and portable backups for Milvus vector "
            "collections in regulated environments?"
        ),
        "question_es": (
            "¿Cómo gestionáis la auditoría de cambios y los backups portables de "
            "colecciones Milvus en entornos regulados?"
        ),
    },
    {
        "nn": "04",
        "slug": "streaming_iter_all_filter_partitions",
        "title_en": "Cursor Streaming, Typed filter_by & Partition Routing in wmilvus v0.4.8",
        "title_es": "Streaming por Cursor, filter_by Tipado y Particiones en wmilvus v0.4.8",
        "hook_en": (
            "Loading entire Milvus collections into RAM crashes workers, while hand-written "
            "string filters break silently. wmilvus v0.4.8 pairs iter_all() cursor streaming "
            "with filter_by(), partition routing, delete_by_expr, and add_collection_field."
        ),
        "hook_es": (
            "Cargar colecciones Milvus completas en RAM tumba los workers y los filtros en "
            "texto plano fallan en silencio. wmilvus v0.4.8 combina streaming iter_all() con "
            "filter_by(), particiones, delete_by_expr y add_collection_field."
        ),
        "dilemma_en": (
            "High-offset pagination hits Milvus query window limits and memory spikes. "
            "Meanwhile, concatenating raw filter strings mixes quoting rules across INT64, "
            "VARCHAR, and ARRAY fields, and evolving schemas often require full re-indexing."
        ),
        "dilemma_es": (
            "La paginación por offset choca con límites de ventana y picos de memoria en "
            "Milvus. Además, concatenar filtros manuales mezcla comillas entre INT64, "
            "VARCHAR y ARRAY, y evolucionar esquemas suele exigir reindexar todo."
        ),
        "arch_en": (
            "iter_all(batch_size=1000, include_vector=False) wraps Milvus query_iterator "
            "with automatic cursor cleanup. build_filter_expr translates 9 operators (eq, ne, "
            "gt, gte, lt, lte, like, contains, in) for filter_by(limit=100), alongside "
            "partition_names routing, delete_by_expr (EXPR_DELETE), and add_collection_field."
        ),
        "arch_es": (
            "iter_all(batch_size=1000, include_vector=False) envuelve query_iterator de "
            "Milvus con cierre automático del cursor. build_filter_expr traduce 9 operadores "
            "(eq, ne, gt, gte, lt, lte, like, contains, in) para filter_by(limit=100), "
            "junto a partition_names, delete_by_expr (EXPR_DELETE) y add_collection_field."
        ),
        "tradeoff_en": (
            "Verified across 18 example folders and 38 unit tests in tests/test_wmilvus.py "
            "(1,041 / 1,526 statements = 68% coverage), ensuring deterministic expression "
            "building and safe cursor teardown."
        ),
        "tradeoff_es": (
            "Verificado en 18 carpetas de ejemplos y 38 tests unitarios en tests/test_wmilvus.py "
            "(1.041 / 1.526 sentencias = 68% de cobertura), garantizando construcción "
            "determinista de filtros y cierre seguro del cursor."
        ),
        "bullets_en": [
            "iter_all(batch_size=1000) streams typed Pydantic batches via query_iterator",
            "build_filter_expr supports 9 operators (eq, ne, gt, gte, lt, lte, like, contains, in)",
            "Partition routing (partition_names), delete_by_expr & add_collection_field",
            "38 pytest unit tests covering 1,041 / 1,526 statements (68% coverage)",
        ],
        "bullets_es": [
            "iter_all(batch_size=1000) transmite lotes Pydantic tipados vía query_iterator",
            "build_filter_expr soporta 9 operadores (eq, ne, gt, gte, lt, lte, like, contains, in)",
            "Enrutamiento por particiones (partition_names), delete_by_expr y add_collection_field",
            "38 tests unitarios pytest con 1.041 / 1.526 sentencias cubiertas (68%)",
        ],
        "snippet_12": (
            "from pydantic import BaseModel\n"
            "from wmilvus import FieldVector, WMilvus\n\n"
            "class LogEvent(BaseModel):\n"
            "    id: str\n"
            "    service: str\n"
            "    latency_ms: int\n"
            "    embedding: list[float] = FieldVector(dim=64)\n\n"
            "with WMilvus(LogEvent) as db:\n"
            "    slow = db.filter_by(partition_names=[\"prod\"], latency_ms__gte=250)\n"
            "    for batch in db.iter_all(batch_size=1000, partition_names=[\"prod\"]):\n"
            "        print(len(batch))\n"
            "    db.delete_by_expr(\"latency_ms < 10\", partition_name=\"prod\")"
        ),
        "snippet_12_es": (
            "from pydantic import BaseModel\n"
            "from wmilvus import FieldVector, WMilvus\n\n"
            "class LogEvent(BaseModel):\n"
            "    id: str\n"
            "    service: str\n"
            "    latency_ms: int\n"
            "    embedding: list[float] = FieldVector(dim=64)\n\n"
            "with WMilvus(LogEvent) as db:\n"
            "    slow = db.filter_by(partition_names=[\"prod\"], latency_ms__gte=250)\n"
            "    for batch in db.iter_all(batch_size=1000, partition_names=[\"prod\"]):\n"
            "        print(len(batch))\n"
            "    db.delete_by_expr(\"latency_ms < 10\", partition_name=\"prod\")"
        ),
        "sub1_en": "iter_all() Cursor · 9-Op filter_by · Partitions & Evolution",
        "sub1_es": "Cursor iter_all() · filter_by (9 Ops) · Particiones y Evolución",
        "svg_en": (
            '<svg viewBox="0 0 280 120" width="100%" style="background:#020617;border-radius:8px;border:1px solid #334155;">'
            '<rect x="10" y="14" width="115" height="38" rx="6" fill="#0f172a" stroke="#38bdf8" stroke-width="1.5"/>'
            '<text x="67" y="31" fill="#38bdf8" font-size="8" font-weight="bold" text-anchor="middle">filter_by / expr</text>'
            '<text x="67" y="43" fill="#cbd5e1" font-size="6.5" text-anchor="middle">9 Ops + partition_names</text>'
            '<line x1="125" y1="33" x2="152" y2="33" stroke="#10b981" stroke-width="2"/>'
            '<rect x="155" y="14" width="115" height="38" rx="6" fill="#0f172a" stroke="#10b981" stroke-width="1.5"/>'
            '<text x="212" y="31" fill="#10b981" font-size="8" font-weight="bold" text-anchor="middle">iter_all(1000)</text>'
            '<text x="212" y="43" fill="#cbd5e1" font-size="6.5" text-anchor="middle">query_iterator Streaming</text>'
            '<rect x="20" y="68" width="240" height="38" rx="6" fill="#0f172a" stroke="#6366f1" stroke-width="1.5"/>'
            '<text x="140" y="85" fill="#a5b4fc" font-size="7.4" font-weight="bold" text-anchor="middle">delete_by_expr (EXPR_DELETE) + add_collection_field</text>'
            '<text x="140" y="97" fill="#e2e8f0" font-size="6.5" text-anchor="middle">Zero-OOM Pagination · 38 Tests · 68% Coverage</text>'
            '</svg>'
        ),
        "svg_es": (
            '<svg viewBox="0 0 280 120" width="100%" style="background:#020617;border-radius:8px;border:1px solid #334155;">'
            '<rect x="10" y="14" width="115" height="38" rx="6" fill="#0f172a" stroke="#38bdf8" stroke-width="1.5"/>'
            '<text x="67" y="31" fill="#38bdf8" font-size="8" font-weight="bold" text-anchor="middle">filter_by / expr</text>'
            '<text x="67" y="43" fill="#cbd5e1" font-size="6.5" text-anchor="middle">9 Ops + partition_names</text>'
            '<line x1="125" y1="33" x2="152" y2="33" stroke="#10b981" stroke-width="2"/>'
            '<rect x="155" y="14" width="115" height="38" rx="6" fill="#0f172a" stroke="#10b981" stroke-width="1.5"/>'
            '<text x="212" y="31" fill="#10b981" font-size="8" font-weight="bold" text-anchor="middle">iter_all(1000)</text>'
            '<text x="212" y="43" fill="#cbd5e1" font-size="6.5" text-anchor="middle">Streaming query_iterator</text>'
            '<rect x="20" y="68" width="240" height="38" rx="6" fill="#0f172a" stroke="#6366f1" stroke-width="1.5"/>'
            '<text x="140" y="85" fill="#a5b4fc" font-size="7.3" font-weight="bold" text-anchor="middle">delete_by_expr (EXPR_DELETE) + add_collection_field</text>'
            '<text x="140" y="97" fill="#e2e8f0" font-size="6.5" text-anchor="middle">Paginación sin OOM · 38 Tests · 68% Cobertura</text>'
            '</svg>'
        ),
        "x_t1_en": (
            "🧵 1/3 Loading full Milvus collections into RAM crashes workers. wmilvus v0.4.8 "
            "adds iter_all(batch_size=1000) cursor streaming + build_filter_expr with 9 "
            "typed operators (eq, ne, gt, gte, lt, lte, like, contains, in)."
        ),
        "x_t1_es": (
            "🧵 1/3 Cargar colecciones Milvus en RAM tumba los workers. wmilvus v0.4.8 añade "
            "streaming iter_all(batch_size=1000) + build_filter_expr con 9 operadores tipados "
            "(eq, ne, gt, gte, lt, lte, like, contains, in)."
        ),
        "x_t2_en": (
            "2/3 Plus partition_names routing, delete_by_expr & add_collection_field "
            "auto-migration. How do you paginate & filter large vector collections without "
            "OOMs? pip install wmilvus==0.4.8"
        ),
        "x_t2_es": (
            "2/3 Incluye enrutamiento partition_names, delete_by_expr y automigración "
            "add_collection_field. ¿Cómo pagináis y filtráis colecciones grandes sin OOM? "
            "pip install wmilvus==0.4.8"
        ),
        "short_cmd": "pip install wmilvus==0.4.8",
        "install_cmd": "pip install wmilvus==0.4.8",
        "chart": "04_streaming_iter_all_filter_by_partitions.png",
        "chart2": "02_hybrid_rrf_range_search_write_buffer.png",
        "tags_en": "python, milvus, vectordb, streaming",
        "tags_es": "python, milvus, vectordb, spanish",
        "hashtags_en": "#Python #Milvus #VectorDB #DataEngineering #WisroviSuite",
        "hashtags_es": "#Python #Milvus #VectorDB #IngenieriaDeDatos #SuiteWisrovi",
        "question_en": (
            "How do you paginate large Milvus collections and manage partition isolation "
            "without hitting query window limits or OOMs?"
        ),
        "question_es": (
            "¿Cómo pagináis grandes colecciones en Milvus y gestionáis el aislamiento "
            "por particiones sin sufrir OOMs ni límites de ventana?"
        ),
    },
    {
        "nn": "05",
        "slug": "cli_async_milvus_38_unit_tests",
        "title_en": "wmilvus CLI, AsyncWMilvus & 38 Unit Tests (68% Coverage) in v0.4.8",
        "title_es": "CLI de wmilvus, AsyncWMilvus y 38 Tests Unitarios (68% Cobertura) en v0.4.8",
        "hook_en": (
            "Async FastAPI services block their event loop on sync Milvus calls, and "
            "debugging cluster schemas often requires ad-hoc scripts. wmilvus v0.4.8 ships "
            "wmilvus CLI (ping/inspect), AsyncWMilvus, ConnectionManager, and 38 pytest tests."
        ),
        "hook_es": (
            "Los servicios FastAPI bloquean su event loop con llamadas síncronas a Milvus e "
            "inspeccionar esquemas exige scripts sueltos. wmilvus v0.4.8 incluye CLI wmilvus "
            "(ping/inspect), AsyncWMilvus, ConnectionManager y 38 tests pytest."
        ),
        "dilemma_en": (
            "Teams running asyncio backends either wrap every pymilvus call in boilerplate "
            "executors or stall the event loop, while operators lack a fast CLI to ping "
            "port 19530 and inspect collection schemas and stats."
        ),
        "dilemma_es": (
            "Los equipos con backends asyncio envuelven cada llamada pymilvus en ejecutores "
            "repetitivos o bloquean el event loop, y operación carece de un CLI rápido para "
            "hacer ping al puerto 19530 e inspeccionar esquemas."
        ),
        "arch_en": (
            "AsyncWMilvus delegates repository operations via asyncio.to_thread without "
            "blocking the event loop. ConnectionManager manages alias='default', "
            "host='localhost', port=19530, db_name='default' and auth tokens, while the "
            "Click CLI exposes `wmilvus ping` and `wmilvus inspect <collection>`."
        ),
        "arch_es": (
            "AsyncWMilvus delega operaciones de repositorio vía asyncio.to_thread sin "
            "bloquear el event loop. ConnectionManager gestiona alias='default', "
            "host='localhost', port=19530, db_name='default' y tokens, mientras el CLI "
            "Click expone `wmilvus ping` y `wmilvus inspect <collection>`."
        ),
        "tradeoff_en": (
            "Reliability is backed by 38 unit tests in tests/test_wmilvus.py achieving "
            "68% statement coverage (1,041 of 1,526 statements) plus 18 runnable example "
            "folders (examples/01_crud through 25_high_performance_writes)."
        ),
        "tradeoff_es": (
            "La fiabilidad está respaldada por 38 tests unitarios en tests/test_wmilvus.py "
            "con 68% de cobertura de sentencias (1.041 de 1.526) y 18 carpetas de "
            "ejemplos ejecutables (examples/01_crud hasta 25_high_performance_writes)."
        ),
        "bullets_en": [
            "Click CLI: `wmilvus ping` & `wmilvus inspect <collection>` (default port 19530)",
            "AsyncWMilvus non-blocking asyncio.to_thread ORM + ConnectionManager lifecycle",
            "38 unit tests in tests/test_wmilvus.py covering 1,041 / 1,526 statements (68%)",
            "18 runnable example folders covering CRUD, hybrid search, async & forensics",
        ],
        "bullets_es": [
            "CLI Click: `wmilvus ping` y `wmilvus inspect <collection>` (puerto 19530)",
            "AsyncWMilvus no bloqueante con asyncio.to_thread + ciclo de vida ConnectionManager",
            "38 tests unitarios en tests/test_wmilvus.py con 1.041 / 1.526 sentencias (68%)",
            "18 carpetas de ejemplos cubriendo CRUD, búsqueda híbrida, async y forense",
        ],
        "snippet_12": (
            "import asyncio\n"
            "from pydantic import BaseModel\n"
            "from wmilvus import AsyncWMilvus, FieldVector\n"
            "from wmilvus.core.connection import ConnectionManager\n\n"
            "class Item(BaseModel):\n"
            "    id: str\n"
            "    embedding: list[float] = FieldVector(dim=64)\n\n"
            "conn = ConnectionManager(host=\"localhost\", port=19530, db_name=\"default\")\n"
            "async def run():\n"
            "    db = AsyncWMilvus(Item)\n"
            "    await db.insert(Item(id=\"i1\", embedding=[0.1] * 64))\n"
            "    hits = await db[Item].filter_by(id=\"i1\")\n"
            "    print(hits)\n\n"
            "asyncio.run(run())"
        ),
        "snippet_12_es": (
            "import asyncio\n"
            "from pydantic import BaseModel\n"
            "from wmilvus import AsyncWMilvus, FieldVector\n"
            "from wmilvus.core.connection import ConnectionManager\n\n"
            "class Item(BaseModel):\n"
            "    id: str\n"
            "    embedding: list[float] = FieldVector(dim=64)\n\n"
            "conn = ConnectionManager(host=\"localhost\", port=19530, db_name=\"default\")\n"
            "async def run():\n"
            "    db = AsyncWMilvus(Item)\n"
            "    await db.insert(Item(id=\"i1\", embedding=[0.1] * 64))\n"
            "    hits = await db[Item].filter_by(id=\"i1\")\n"
            "    print(hits)\n\n"
            "asyncio.run(run())"
        ),
        "sub1_en": "Click CLI (ping/inspect) · AsyncWMilvus · 38 Tests (68%)",
        "sub1_es": "CLI Click (ping/inspect) · AsyncWMilvus · 38 Tests (68%)",
        "svg_en": (
            '<svg viewBox="0 0 280 120" width="100%" style="background:#020617;border-radius:8px;border:1px solid #334155;">'
            '<rect x="10" y="14" width="115" height="38" rx="6" fill="#0f172a" stroke="#38bdf8" stroke-width="1.5"/>'
            '<text x="67" y="31" fill="#38bdf8" font-size="8" font-weight="bold" text-anchor="middle">wmilvus CLI</text>'
            '<text x="67" y="43" fill="#cbd5e1" font-size="6.5" text-anchor="middle">ping &amp; inspect (:19530)</text>'
            '<line x1="125" y1="33" x2="152" y2="33" stroke="#10b981" stroke-width="2"/>'
            '<rect x="155" y="14" width="115" height="38" rx="6" fill="#0f172a" stroke="#10b981" stroke-width="1.5"/>'
            '<text x="212" y="31" fill="#10b981" font-size="8" font-weight="bold" text-anchor="middle">AsyncWMilvus</text>'
            '<text x="212" y="43" fill="#cbd5e1" font-size="6.5" text-anchor="middle">asyncio.to_thread + ConnMgr</text>'
            '<rect x="20" y="68" width="240" height="38" rx="6" fill="#0f172a" stroke="#6366f1" stroke-width="1.5"/>'
            '<text x="140" y="85" fill="#a5b4fc" font-size="7.5" font-weight="bold" text-anchor="middle">tests/test_wmilvus.py: 38 Unit Tests</text>'
            '<text x="140" y="97" fill="#e2e8f0" font-size="6.5" text-anchor="middle">1,041 / 1,526 Statements (68% Coverage) · 18 Examples</text>'
            '</svg>'
        ),
        "svg_es": (
            '<svg viewBox="0 0 280 120" width="100%" style="background:#020617;border-radius:8px;border:1px solid #334155;">'
            '<rect x="10" y="14" width="115" height="38" rx="6" fill="#0f172a" stroke="#38bdf8" stroke-width="1.5"/>'
            '<text x="67" y="31" fill="#38bdf8" font-size="8" font-weight="bold" text-anchor="middle">CLI wmilvus</text>'
            '<text x="67" y="43" fill="#cbd5e1" font-size="6.5" text-anchor="middle">ping &amp; inspect (:19530)</text>'
            '<line x1="125" y1="33" x2="152" y2="33" stroke="#10b981" stroke-width="2"/>'
            '<rect x="155" y="14" width="115" height="38" rx="6" fill="#0f172a" stroke="#10b981" stroke-width="1.5"/>'
            '<text x="212" y="31" fill="#10b981" font-size="8" font-weight="bold" text-anchor="middle">AsyncWMilvus</text>'
            '<text x="212" y="43" fill="#cbd5e1" font-size="6.5" text-anchor="middle">asyncio.to_thread + ConnMgr</text>'
            '<rect x="20" y="68" width="240" height="38" rx="6" fill="#0f172a" stroke="#6366f1" stroke-width="1.5"/>'
            '<text x="140" y="85" fill="#a5b4fc" font-size="7.5" font-weight="bold" text-anchor="middle">tests/test_wmilvus.py: 38 Tests Unitarios</text>'
            '<text x="140" y="97" fill="#e2e8f0" font-size="6.5" text-anchor="middle">1.041 / 1.526 Sentencias (68% Cobertura) · 18 Ejemplos</text>'
            '</svg>'
        ),
        "x_t1_en": (
            "🧵 1/3 Blocking FastAPI event loops on Milvus calls hurts throughput. wmilvus "
            "v0.4.8 ships AsyncWMilvus (asyncio.to_thread), ConnectionManager (port=19530) & "
            "Click CLI (`wmilvus ping`, `wmilvus inspect`)."
        ),
        "x_t1_es": (
            "🧵 1/3 Bloquear el event loop de FastAPI con Milvus degrada el rendimiento. wmilvus "
            "v0.4.8 incluye AsyncWMilvus (asyncio.to_thread), ConnectionManager (port=19530) y "
            "CLI Click (`wmilvus ping`, `wmilvus inspect`)."
        ),
        "x_t2_en": (
            "2/3 Verified by 38 pytest tests in tests/test_wmilvus.py (1,041/1,526 stmts, "
            "68% coverage) & 18 example folders. How do you inspect & test Milvus in async "
            "APIs? pip install wmilvus==0.4.8"
        ),
        "x_t2_es": (
            "2/3 Verificado con 38 tests pytest en tests/test_wmilvus.py (1.041/1.526 "
            "sentencias, 68%) y 18 ejemplos. ¿Cómo inspeccionáis y testeáis Milvus en APIs "
            "async? pip install wmilvus==0.4.8"
        ),
        "short_cmd": "pip install wmilvus==0.4.8",
        "install_cmd": "pip install wmilvus==0.4.8",
        "chart": "05_cli_async_client_38_unit_tests.png",
        "chart2": "01_pydantic_vector_orm_hnsw.png",
        "tags_en": "python, milvus, asyncio, testing",
        "tags_es": "python, milvus, asyncio, spanish",
        "hashtags_en": "#Python #Milvus #AsyncIO #Pytest #WisroviSuite",
        "hashtags_es": "#Python #Milvus #AsyncIO #Pytest #SuiteWisrovi",
        "question_en": (
            "How do you test Milvus integrations in CI and inspect live collection schemas "
            "from the terminal?"
        ),
        "question_es": (
            "¿Cómo testeáis vuestras integraciones con Milvus en CI e inspeccionáis "
            "esquemas en vivo desde la terminal?"
        ),
    },
]


def tco_weighted_len(text: str) -> int:
    """Compute X/Twitter weighted character count (every URL counts as 23 chars, non-BMP as 2)."""
    replaced = re.sub(r"https?://\S+", "X" * 23, text)
    total = 0
    for ch in replaced:
        total += 2 if ord(ch) > 0xFFFF else 1
    return total


def _fmt_inline(text: str) -> str:
    escaped = html_lib.escape(text)
    return re.sub(r"`([^`]+)`", r"<code>\1</code>", escaped)


def render_a6_pdf(topic: dict, lang: str, out_pdf: Path) -> None:
    title = _fmt_inline(topic["title_en"] if lang == "en" else topic["title_es"])
    prob = _fmt_inline(topic["dilemma_en"] if lang == "en" else topic["dilemma_es"])
    bullets = [_fmt_inline(b) for b in (topic["bullets_en"] if lang == "en" else topic["bullets_es"])]
    tradeoff = _fmt_inline(topic["tradeoff_en"] if lang == "en" else topic["tradeoff_es"])
    question = _fmt_inline(topic["question_en"] if lang == "en" else topic["question_es"])
    snippet = html_lib.escape(topic["snippet_12"] if lang == "en" else topic.get("snippet_12_es", topic["snippet_12"]))
    install_cmd = html_lib.escape(topic["install_cmd"])
    chart_uri = (MKT / "assets" / "charts" / topic["chart"]).resolve().as_uri()
    chart2_uri = (MKT / "assets" / "charts" / topic["chart2"]).resolve().as_uri()

    if lang == "en":
        sub1 = _fmt_inline(topic.get("sub1_en", "Pydantic v2 Vector ORM · Verified v0.4.8"))
        f2 = "Zero-hype vector engineering · Wisrovi Suite"
        s3_title = "03 · Verified Architecture Flow"
        s3_body = (
            topic["svg_en"]
            + f'<ul style="font-size:8pt;padding-left:14px;margin:8px 0 0;color:#cbd5e1;line-height:1.35;"><li>{bullets[0]}</li><li>{bullets[2]}</li></ul>'
        )
        f3 = "Type-safe Milvus & Wisrovi Suite · v0.4.8"
        s4_title = "04 · Try in 10 Seconds"
        f4 = "Copy, execute, and verify with Pydantic v2"
        s5_title = "05 · Verified Repo Metrics"
        s6_title = "06 · Production Contract"
        s6_body = f'<ul style="font-size:8.5pt;padding-left:14px;margin:0;color:#e2e8f0;line-height:1.4;"><li>{bullets[1]}</li><li>{bullets[3]}</li><li>Zero synthetic data (38 pytest tests, 1,041 / 1,526 stmts)</li></ul>'
        f6 = question
        s7_title = "07 · Install, Cite & Explore Wisrovi Suite"
        s7_body = (
            f'<div style="font-size:7.6pt;line-height:1.42;">'
            f'<b>Install:</b><br/><code>{install_cmd}</code><br/><br/>'
            f'<b>GitHub:</b> <a href="{REPO_URL}" style="color:#38bdf8;">{REPO_URL}</a><br/>'
            f'<b>PyPI:</b> <a href="{PYPI_URL}" style="color:#38bdf8;">{PYPI_URL}</a><br/>'
            f'<b>ORCID:</b> <a href="{ORCID_URL}" style="color:#38bdf8;">{ORCID_URL}</a><br/>'
            f'<b>Suite:</b> Wisrovi Suite (<a href="{SUITE_URL}" style="color:#38bdf8;">{SUITE_URL}</a>)'
            f'</div>'
        )
        f7 = f'Repo: <a href="{REPO_URL}" style="color:#38bdf8;">{REPO_URL}</a> · <a href="{SUITE_URL}" style="color:#38bdf8;">{SUITE_URL}</a>'
    else:
        sub1 = _fmt_inline(topic.get("sub1_es", "ORM Vectorial Pydantic v2 · Verificado v0.4.8"))
        f2 = "Ingeniería vectorial sin humo · Suite Wisrovi"
        s3_title = "03 · Flujo de Arquitectura Verificada"
        s3_body = (
            topic["svg_es"]
            + f'<ul style="font-size:8pt;padding-left:14px;margin:8px 0 0;color:#cbd5e1;line-height:1.35;"><li>{bullets[0]}</li><li>{bullets[2]}</li></ul>'
        )
        f3 = "Milvus con tipado seguro y Suite Wisrovi · v0.4.8"
        s4_title = "04 · Pruébalo en 10 Segundos"
        f4 = "Copia, ejecuta y verifica con Pydantic v2"
        s5_title = "05 · Métricas Verificadas del Repo"
        s6_title = "06 · Contrato de Producción"
        s6_body = f'<ul style="font-size:8.5pt;padding-left:14px;margin:0;color:#e2e8f0;line-height:1.4;"><li>{bullets[1]}</li><li>{bullets[3]}</li><li>Cero datos sintéticos (38 tests pytest, 1.041 / 1.526 sentencias)</li></ul>'
        f6 = question
        s7_title = "07 · Instala, Cita y Explora Suite Wisrovi"
        s7_body = (
            f'<div style="font-size:7.6pt;line-height:1.42;">'
            f'<b>Instalación:</b><br/><code>{install_cmd}</code><br/><br/>'
            f'<b>GitHub:</b> <a href="{REPO_URL}" style="color:#38bdf8;">{REPO_URL}</a><br/>'
            f'<b>PyPI:</b> <a href="{PYPI_URL}" style="color:#38bdf8;">{PYPI_URL}</a><br/>'
            f'<b>ORCID:</b> <a href="{ORCID_URL}" style="color:#38bdf8;">{ORCID_URL}</a><br/>'
            f'<b>Ecosistema:</b> Suite Wisrovi (<a href="{SUITE_URL}" style="color:#38bdf8;">{SUITE_URL}</a>)'
            f'</div>'
        )
        f7 = f'Repositorio: <a href="{REPO_URL}" style="color:#38bdf8;">{REPO_URL}</a> · <a href="{SUITE_URL}" style="color:#38bdf8;">{SUITE_URL}</a>'

    s5_charts = (
        f'<div style="display:flex;gap:4px;align-items:center;">'
        f'<img src="{chart_uri}" style="width:49%;height:34mm;object-fit:contain;border-radius:4px;border:1px solid #334155;background:#020617;"/>'
        f'<img src="{chart2_uri}" style="width:49%;height:34mm;object-fit:contain;border-radius:4px;border:1px solid #334155;background:#020617;"/>'
        f'</div><p style="font-size:7.2pt;color:#cbd5e1;margin:6px 0 0;line-height:1.3;">{tradeoff}</p>'
    )

    slides = [
        (f"wmilvus · {topic['nn']}", f"{title}<br/><span style='font-size:9pt;color:#38bdf8;font-weight:500;'>{sub1}</span>", AUTHOR_EN if lang == "en" else AUTHOR_ES),
        ("02 · The Bottleneck" if lang == "en" else "02 · El Problema", f"<span style='font-size:10pt;line-height:1.38;'>{prob}</span>", f2),
        (s3_title, s3_body, f3),
        (s4_title, f"<pre>{snippet}</pre>", f4),
        (s5_title, s5_charts, bullets[0]),
        (s6_title, s6_body, f6),
        (s7_title, s7_body, f7),
    ]
    slide_html = "\n".join(
        f'<div class="slide"><div class="tag">{h}</div><div class="mid">{body}</div><p class="foot">{ft}</p></div>'
        for h, body, ft in slides
    )
    html = f"""<!doctype html><html><head><meta charset="utf-8"><style>
    @page {{ size: 105mm 148mm; margin: 0; }}
    body {{ margin: 0; font-family: system-ui, -apple-system, sans-serif; background: #0b1120; color: #f8fafc; }}
    .slide {{ width: 105mm; height: 148mm; box-sizing: border-box; padding: 9mm 8mm; page-break-after: always; display: flex; flex-direction: column; justify-content: space-between; background: linear-gradient(155deg, #0b1120 0%, #131c33 100%); border-left: 3px solid #38bdf8; }}
    .tag {{ font-size: 8.5pt; font-weight: 700; color: #38bdf8; letter-spacing: 0.06em; text-transform: uppercase; }}
    .mid {{ font-size: 11pt; line-height: 1.35; color: #f8fafc; font-weight: 600; }}
    pre {{ font-family: monospace; font-size: 5.8pt; line-height: 1.32; background: #020617; border: 1px solid #334155; padding: 5px; border-radius: 6px; white-space: pre-wrap; word-break: break-word; color: #34d399; margin: 0; }}
    code {{ font-family: monospace; font-size: 6pt; line-height: 1.35; color: #34d399; background: #020617; padding: 2px 4px; border-radius: 4px; white-space: pre-wrap; word-break: normal; overflow-wrap: normal; display: inline-block; max-width: 100%; }}
    .foot {{ font-size: 6.8pt; color: #94a3b8; border-top: 1px solid #1e293b; padding-top: 4px; margin: 0; line-height: 1.28; }}
    </style></head><body>{slide_html}</body></html>"""

    with tempfile.TemporaryDirectory() as tmp:
        hp = Path(tmp) / "slides.html"
        hp.write_text(html, encoding="utf-8")
        subprocess.run(
            [CHROME, "--headless", "--disable-gpu", "--no-sandbox", f"--print-to-pdf={out_pdf}", str(hp)],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )


def main() -> None:
    new_rows = []
    start = date(2026, 12, 29)
    days_es = ["Lunes", "Martes", "Miércoles", "Jueves", "Viernes", "Sábado", "Domingo"]

    for i, tp in enumerate(TOPICS):
        nn = tp["nn"]
        slug = tp["slug"]
        folder = f"{nn}_{slug}"
        d = start + timedelta(days=i)
        chart_url = f"https://raw.githubusercontent.com/wisrovi/wmilvus/main/marketing/assets/charts/{tp['chart']}"
        chart2_url = f"https://raw.githubusercontent.com/wisrovi/wmilvus/main/marketing/assets/charts/{tp['chart2']}"
        c1_en, c1_es = CHART_LABELS[tp["chart"]]
        c2_en, c2_es = CHART_LABELS[tp["chart2"]]
        snip_en = tp["snippet_12"]
        snip_es = tp.get("snippet_12_es", tp["snippet_12"])

        for label, sn in [("EN", snip_en), ("ES", snip_es)]:
            n_lines = len(sn.splitlines())
            assert 10 <= n_lines <= 18, f"{folder} {label} snippet has {n_lines} lines (expected 10-18)"

        # 1. LinkedIn (Plain text, NO # headings, NO ``` fences, ZERO links in body, <=5 hashtags, companion PDF)
        li_dir = MKT / "LinkedIn" / folder
        li_dir.mkdir(parents=True, exist_ok=True)
        (li_dir / "title.txt").write_text(tp["title_en"] + "\n", encoding="utf-8")
        (li_dir / "title_es.txt").write_text(tp["title_es"] + "\n", encoding="utf-8")

        li_en = (
            f"{tp['hook_en']}\n\n"
            f"{tp['arch_en']}\n\n"
            f"{tp['tradeoff_en']}\n\n"
            + "\n".join(f"▸ {b}" for b in tp["bullets_en"][:3])
            + f"\n\nInstall: {tp['install_cmd']}\n\nTry & verify in 10 seconds:\n{snip_en}\n\n"
            + "Swipe through the attached 7-slide A6 engineering guide (companion_en.pdf) for the architecture diagram, both verified charts, and full Wisrovi Suite references.\n\n"
            + f"❓ {tp['question_en']}\n\n"
            + "Author: William Steve Rodriguez Villamizar (Wisrovi)\n"
            + "🔗 GitHub repo, PyPI package, Wisrovi Suite portal & ORCID in the first comment and Slide 7 of the attached PDF.\n\n"
            + f"{tp['hashtags_en']}\n"
        )
        li_es = (
            f"{tp['hook_es']}\n\n"
            f"{tp['arch_es']}\n\n"
            f"{tp['tradeoff_es']}\n\n"
            + "\n".join(f"▸ {b}" for b in tp["bullets_es"][:3])
            + f"\n\nInstalación: {tp['install_cmd']}\n\nPruébalo y verifícalo en 10 segundos:\n{snip_es}\n\n"
            + "Desliza la guía técnica A6 de 7 diapositivas adjunta (companion_es.pdf) para ver el diagrama de arquitectura, ambos gráficos verificados y las referencias de Suite Wisrovi.\n\n"
            + f"❓ {tp['question_es']}\n\n"
            + "Autor: William Steve Rodriguez Villamizar (Wisrovi)\n"
            + "🔗 Repositorio GitHub, paquete PyPI, portal Suite Wisrovi y ORCID en el primer comentario y en la Diapositiva 7 del PDF adjunto.\n\n"
            + f"{tp['hashtags_es']}\n"
        )
        assert "http://" not in li_en and "https://" not in li_en, f"Link found in LinkedIn EN body ({folder})"
        assert "http://" not in li_es and "https://" not in li_es, f"Link found in LinkedIn ES body ({folder})"
        (li_dir / f"{nn}_LI_wmilvus_{slug}_en.md").write_text(li_en, encoding="utf-8")
        (li_dir / f"{nn}_LI_wmilvus_{slug}_es.md").write_text(li_es, encoding="utf-8")
        render_a6_pdf(tp, "en", li_dir / "companion_en.pdf")
        render_a6_pdf(tp, "es", li_dir / "companion_es.pdf")

        # 2. Medium (3 ### sections + 3 numbered achievements + --- footer)
        med_dir = MKT / "Medium" / folder
        med_dir.mkdir(parents=True, exist_ok=True)
        med_en = (
            f"# {tp['title_en']}\n"
            f"## Architectural Deep Dive: {tp['hook_en']}\n\n"
            f"*By {AUTHOR_EN} · Wisrovi Suite*\n\n"
            f"### 1. The Technical Dilemma\n{tp['dilemma_en']}\n\n{tp['tradeoff_en']}\n\n"
            f"![{c1_en}]({chart_url})\n\n"
            f"### 2. Internal Implementation & Code Blueprint\n{tp['arch_en']}\n\n"
            f"```python\n{snip_en}\n```\n\n"
            f"![{c2_en}]({chart2_url})\n\n"
            f"### 3. Key Engineering Achievements (Verified v0.4.8)\n"
            + "\n".join(f"{k}. **{b}**" for k, b in enumerate(tp["bullets_en"][:3], 1))
            + f"\n\n> **Open Technical Question:** {tp['question_en']}\n\n"
            + f"---\n*Install: `{tp['install_cmd']}` · Explore [wisrovi/wmilvus]({REPO_URL}) · PyPI: [wmilvus]({PYPI_URL}) · Wisrovi Suite: [wisrovi.dev]({SUITE_URL})*\n"
        )
        med_es = (
            f"# {tp['title_es']}\n"
            f"## Inmersión Arquitectónica: {tp['hook_es']}\n\n"
            f"*Por {AUTHOR_ES} · Suite Wisrovi*\n\n"
            f"### 1. El Dilema Técnico\n{tp['dilemma_es']}\n\n{tp['tradeoff_es']}\n\n"
            f"![{c1_es}]({chart_url})\n\n"
            f"### 2. Implementación Interna y Código Real\n{tp['arch_es']}\n\n"
            f"```python\n{snip_es}\n```\n\n"
            f"![{c2_es}]({chart2_url})\n\n"
            f"### 3. Logros Clave de Ingeniería (Verificado v0.4.8)\n"
            + "\n".join(f"{k}. **{b}**" for k, b in enumerate(tp["bullets_es"][:3], 1))
            + f"\n\n> **Pregunta Técnica Abierta:** {tp['question_es']}\n\n"
            + f"---\n*Instalar: `{tp['install_cmd']}` · Explora [wisrovi/wmilvus]({REPO_URL}) · PyPI: [wmilvus]({PYPI_URL}) · Suite Wisrovi: [wisrovi.dev]({SUITE_URL})*\n"
        )
        (med_dir / f"{nn}_MED_wmilvus_{slug}_en.md").write_text(med_en, encoding="utf-8")
        (med_dir / f"{nn}_MED_wmilvus_{slug}_es.md").write_text(med_es, encoding="utf-8")

        # 3. Dev.to (YAML published: false, H1 title, 4 differentiators, both charts)
        dev_dir = MKT / "Dev.to" / folder
        dev_dir.mkdir(parents=True, exist_ok=True)
        dev_en = (
            f"---\ntitle: \"{tp['title_en']}\"\npublished: false\ntags: {tp['tags_en']}\n---\n\n"
            f"# {tp['title_en']}\n\n"
            f"{tp['hook_en']}\n\n*By {AUTHOR_EN} · Wisrovi Suite*\n\n"
            f"![{c1_en}]({chart_url})\n\n"
            f"## Architecture & Trade-off\n{tp['arch_en']}\n\n{tp['tradeoff_en']}\n\n"
            f"![{c2_en}]({chart2_url})\n\n"
            f"```python\n{snip_en}\n```\n\n"
            f"## Why This Architecture Matters\n"
            + "\n".join(f"- **{b}**" for b in tp["bullets_en"])
            + f"\n\n**Question for the community:** {tp['question_en']}\n\n"
            + f"- Install: `{tp['install_cmd']}`\n- GitHub: {REPO_URL}\n- PyPI: {PYPI_URL}\n- Wisrovi Suite: {SUITE_URL}\n"
        )
        dev_es = (
            f"---\ntitle: \"{tp['title_es']}\"\npublished: false\ntags: {tp['tags_es']}\n---\n\n"
            f"# {tp['title_es']}\n\n"
            f"{tp['hook_es']}\n\n*Por {AUTHOR_ES} · Suite Wisrovi*\n\n"
            f"![{c1_es}]({chart_url})\n\n"
            f"## Arquitectura y Compromiso de Diseño\n{tp['arch_es']}\n\n{tp['tradeoff_es']}\n\n"
            f"![{c2_es}]({chart2_url})\n\n"
            f"```python\n{snip_es}\n```\n\n"
            f"## Por qué esta arquitectura marca la diferencia\n"
            + "\n".join(f"- **{b}**" for b in tp["bullets_es"])
            + f"\n\n**Pregunta para la comunidad:** {tp['question_es']}\n\n"
            + f"- Instalar: `{tp['install_cmd']}`\n- GitHub: {REPO_URL}\n- PyPI: {PYPI_URL}\n- Suite Wisrovi: {SUITE_URL}\n"
        )
        (dev_dir / f"{nn}_DEV_wmilvus_{slug}_en.md").write_text(dev_en, encoding="utf-8")
        (dev_dir / f"{nn}_DEV_wmilvus_{slug}_es.md").write_text(dev_es, encoding="utf-8")

        # 4. Reddit ([Showcase], 3 numbered points, both charts)
        red_dir = MKT / "Reddit" / folder
        red_dir.mkdir(parents=True, exist_ok=True)
        red_en = (
            f"[Showcase] {tp['title_en']}\n\n"
            f"{tp['hook_en']}\n\n"
            f"**Architecture & Design Trade-off:**\n{tp['arch_en']}\n\n{tp['tradeoff_en']}\n\n"
            f"**Verified Repo Highlights:**\n"
            + "\n".join(f"{k}. {b}" for k, b in enumerate(tp["bullets_en"][:3], 1))
            + f"\n\n**Install:** `{tp['install_cmd']}`\n\n**Quick Start:**\n```python\n{snip_en}\n```\n\n"
            f"Charts: {chart_url} | {chart2_url}\n\n"
            f"Feedback and contributions welcome — {tp['question_en']}\n\n"
            f"Author: {AUTHOR_EN} | Wisrovi Suite | Repo: {REPO_URL} | PyPI: {PYPI_URL} | Suite: {SUITE_URL}\n"
        )
        red_es = (
            f"Versión en español — {tp['title_es']}\n\n"
            f"{tp['hook_es']}\n\n**Arquitectura y compromiso de diseño:**\n{tp['arch_es']}\n\n{tp['tradeoff_es']}\n\n"
            + "\n".join(f"{k}. {b}" for k, b in enumerate(tp["bullets_es"][:3], 1))
            + f"\n\n**Instalación:** `{tp['install_cmd']}`\n\n**Inicio rápido:**\n```python\n{snip_es}\n```\n\n"
            f"Gráficos: {chart_url} | {chart2_url}\n\n"
            f"Se agradecen comentarios y contribuciones — {tp['question_es']}\n\n"
            f"Autor: {AUTHOR_ES} | Suite Wisrovi | Repositorio: {REPO_URL} | PyPI: {PYPI_URL} | Suite: {SUITE_URL}\n"
        )
        (red_dir / f"{nn}_RED_wmilvus_{slug}_en.md").write_text(red_en, encoding="utf-8")
        (red_dir / f"{nn}_RED_wmilvus_{slug}_es_comment.md").write_text(red_es, encoding="utf-8")

        # 5. X (3-tweet thread, EACH tweet <= 280 weighted t.co chars, <=5 hashtags)
        x_dir = MKT / "X" / folder
        x_dir.mkdir(parents=True, exist_ok=True)
        t1_en = tp["x_t1_en"]
        t2_en = tp["x_t2_en"]
        t3_en = (
            f"3/3 MIT · wmilvus v0.4.8 · Suite Wisrovi\n"
            f"📦 {tp['short_cmd']}\n"
            f"⭐ {REPO_URL}\n"
            f"🐍 {PYPI_URL}\n"
            f"🌐 {SUITE_URL}\n"
            f"🆔 {ORCID_URL}\n"
            f"{tp['hashtags_en']}"
        )
        t1_es = tp["x_t1_es"]
        t2_es = tp["x_t2_es"]
        t3_es = (
            f"3/3 MIT · wmilvus v0.4.8 · Suite Wisrovi\n"
            f"📦 {tp['short_cmd']}\n"
            f"⭐ {REPO_URL}\n"
            f"🐍 {PYPI_URL}\n"
            f"🌐 {SUITE_URL}\n"
            f"🆔 {ORCID_URL}\n"
            f"{tp['hashtags_es']}"
        )
        for tid, tw in [
            (f"{nn}-EN-1", t1_en), (f"{nn}-EN-2", t2_en), (f"{nn}-EN-3", t3_en),
            (f"{nn}-ES-1", t1_es), (f"{nn}-ES-2", t2_es), (f"{nn}-ES-3", t3_es),
        ]:
            wlen = tco_weighted_len(tw)
            assert wlen <= 280, f"Tweet {tid} exceeds 280 weighted t.co chars: {wlen}"
            ht_count = len(re.findall(r"(?<!\w)#\w+", tw))
            assert ht_count <= 5, f"Tweet {tid} has {ht_count} hashtags (>5)"

        x_en = (
            f"{t1_en}\n\n"
            f"[Attach chart: marketing/assets/charts/{tp['chart']}]\n\n"
            f"{t2_en}\n\n"
            f"[Attach chart: marketing/assets/charts/{tp['chart2']}]\n\n"
            f"{t3_en}\n"
        )
        x_es = (
            f"{t1_es}\n\n"
            f"[Adjuntar gráfico: marketing/assets/charts/{tp['chart']}]\n\n"
            f"{t2_es}\n\n"
            f"[Adjuntar gráfico: marketing/assets/charts/{tp['chart2']}]\n\n"
            f"{t3_es}\n"
        )
        (x_dir / f"{nn}_X_wmilvus_{slug}_en.md").write_text(x_en, encoding="utf-8")
        (x_dir / f"{nn}_X_wmilvus_{slug}_es.md").write_text(x_es, encoding="utf-8")

        # 6. Indie Hackers
        ih_dir = MKT / "Indie_Hackers" / folder
        ih_dir.mkdir(parents=True, exist_ok=True)
        ih_en = (
            f"Hey builders! 👋\n\n**{tp['title_en']}**\n\n"
            f"{tp['hook_en']}\n\n{tp['arch_en']}\n\n{tp['tradeoff_en']}\n\n"
            f"![{c1_en}]({chart_url})\n![{c2_en}]({chart2_url})\n\n"
            f"```python\n{snip_en}\n```\n\n"
            + "\n".join(f"- {b}" for b in tp["bullets_en"])
            + f"\n\n{tp['question_en']}\n\n"
            + f"Install: `{tp['install_cmd']}`\n\n"
            + f"Author: {AUTHOR_EN} | Wisrovi Suite | Repo: {REPO_URL} | PyPI: {PYPI_URL} | Suite: {SUITE_URL}\n"
        )
        ih_es = (
            f"¡Hola builders! 👋\n\n**{tp['title_es']}**\n\n"
            f"{tp['hook_es']}\n\n{tp['arch_es']}\n\n{tp['tradeoff_es']}\n\n"
            f"![{c1_es}]({chart_url})\n![{c2_es}]({chart2_url})\n\n"
            f"```python\n{snip_es}\n```\n\n"
            + "\n".join(f"- {b}" for b in tp["bullets_es"])
            + f"\n\n{tp['question_es']}\n\n"
            + f"Instalación: `{tp['install_cmd']}`\n\n"
            + f"Autor: {AUTHOR_ES} | Suite Wisrovi | Repositorio: {REPO_URL} | PyPI: {PYPI_URL} | Suite: {SUITE_URL}\n"
        )
        (ih_dir / f"{nn}_IH_wmilvus_{slug}_en.md").write_text(ih_en, encoding="utf-8")
        (ih_dir / f"{nn}_IH_wmilvus_{slug}_es.md").write_text(ih_es, encoding="utf-8")

        for plat, rel_en, rel_es, pdf_en, pdf_es in [
            ("LinkedIn", f"marketing/LinkedIn/{folder}/{nn}_LI_wmilvus_{slug}_en.md", f"marketing/LinkedIn/{folder}/{nn}_LI_wmilvus_{slug}_es.md", f"marketing/LinkedIn/{folder}/companion_en.pdf", f"marketing/LinkedIn/{folder}/companion_es.pdf"),
            ("Medium", f"marketing/Medium/{folder}/{nn}_MED_wmilvus_{slug}_en.md", f"marketing/Medium/{folder}/{nn}_MED_wmilvus_{slug}_es.md", "", ""),
            ("Dev.to", f"marketing/Dev.to/{folder}/{nn}_DEV_wmilvus_{slug}_en.md", f"marketing/Dev.to/{folder}/{nn}_DEV_wmilvus_{slug}_es.md", "", ""),
            ("Reddit", f"marketing/Reddit/{folder}/{nn}_RED_wmilvus_{slug}_en.md", f"marketing/Reddit/{folder}/{nn}_RED_wmilvus_{slug}_es_comment.md", "", ""),
            ("X", f"marketing/X/{folder}/{nn}_X_wmilvus_{slug}_en.md", f"marketing/X/{folder}/{nn}_X_wmilvus_{slug}_es.md", "", ""),
            ("Indie_Hackers", f"marketing/Indie_Hackers/{folder}/{nn}_IH_wmilvus_{slug}_en.md", f"marketing/Indie_Hackers/{folder}/{nn}_IH_wmilvus_{slug}_es.md", "", ""),
        ]:
            new_rows.append([f"{plat[:3].upper()}-{nn}-EN", i + 1, days_es[d.weekday()], "wmilvus", plat, "EN", "09:30 AM CET", "PENDING", d.isoformat(), "", rel_en, pdf_en, "v0.4.8"])
            new_rows.append([f"{plat[:3].upper()}-{nn}-ES", i + 1, days_es[d.weekday()], "wmilvus", plat, "ES", "16:30 PM CET", "PENDING", d.isoformat(), "", rel_es, pdf_es, "v0.4.8"])

    track_csv = MKT / "marketing_master_tracking.csv"
    header = ["ID", "Dia_Campana", "Dia_Semana", "Repo", "Plataforma", "Idioma", "Horario_Sugerido", "Estado", "Fecha_Programada", "URL_Publicacion", "Ruta_Fuente", "PDF_Adjunto", "Notas"]
    with open(track_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(new_rows)

    print(f"Built {len(TOPICS)} wmilvus pillars across 6 platforms ({len(new_rows)} rows -> {track_csv})")


if __name__ == "__main__":
    main()
