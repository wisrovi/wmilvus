---
title: "Type-Safe Milvus in Python: Pydantic v2 Vector ORM, HNSW & Async Client (v0.4.8)"
published: false
tags: python, milvus, pydantic, vectordb
---

# Type-Safe Milvus in Python: Pydantic v2 Vector ORM, HNSW & Async Client (v0.4.8)

Raw pymilvus dictionaries leak schema bugs into production. wmilvus v0.4.8 maps Pydantic v2 models directly to Milvus collections via FieldVector (5 MetricType, 5 IndexType), WMilvus + AsyncWMilvus, and auto-migration.

*By William Steve Rodriguez Villamizar (Wisrovi) · https://orcid.org/0009-0005-0710-1861 · Wisrovi Suite*

![wmilvus v0.4.8 Pydantic Vector ORM & Index Surface](https://raw.githubusercontent.com/wisrovi/wmilvus/main/marketing/assets/charts/01_pydantic_vector_orm_hnsw.png)

## Architecture & Trade-off
FieldVector attaches vector metadata (default dim=128, MetricType: COSINE/L2/IP/HAMMING/JACCARD, IndexType: HNSW/IVF_FLAT/FLAT/IVF_SQ8/IVF_PQ, HNSW M=16, efConstruction=200) and defaults to default_factory=list. Scalar fields map to explicit VARCHAR, INT64, DOUBLE, BOOL, ARRAY, and JSON columns, with add_collection_field auto-migration and scalar-only model support.

Backed by 18 runnable example folders (examples/01_crud through 25_high_performance_writes) and 38 unit tests in tests/test_wmilvus.py covering 1,041 of 1,526 statements (68% coverage).

![WriteBuffer Coalescing & Hybrid/Range Search Defaults](https://raw.githubusercontent.com/wisrovi/wmilvus/main/marketing/assets/charts/02_hybrid_rrf_range_search_write_buffer.png)

```python
from pydantic import BaseModel
from wmilvus import FieldVector, IndexType, MetricType, WMilvus

class FaceEntity(BaseModel):
    id: str
    name: str
    embedding: list[float] = FieldVector(
        dim=128,
        metric_type=MetricType.COSINE,
        index_type=IndexType.HNSW,
    )

with WMilvus(FaceEntity) as db:
    db.insert(FaceEntity(id="u_01", name="Ada", embedding=[0.1] * 128))
    matches = db.search_similar(vector=[0.1] * 128, top_k=5)
    print(matches[0].name)
```

## Why This Architecture Matters
- **FieldVector supports 5 MetricType & 5 IndexType enums (HNSW M=16, efConstruction=200)**
- **Sync WMilvus & AsyncWMilvus clients with explicit column mapping & auto-migration**
- **18 example folders and 38 unit tests (1,041 / 1,526 statements, 68% coverage)**
- **Pure scalar models & INT64/VARCHAR primary keys supported out of the box**

**Question for the community:** How do you enforce vector dimension and scalar schema consistency across Milvus collections in Python services?

- Install: `pip install wmilvus==0.4.8`
- GitHub: https://github.com/wisrovi/wmilvus
- PyPI: https://pypi.org/project/wmilvus/
- Wisrovi Suite: https://wisrovi.dev
