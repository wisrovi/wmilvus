# Cursor Streaming, Typed filter_by & Partition Routing in wmilvus v0.4.8
## Architectural Deep Dive: Loading entire Milvus collections into RAM crashes workers, while hand-written string filters break silently. wmilvus v0.4.8 pairs iter_all() cursor streaming with filter_by(), partition routing, delete_by_expr, and add_collection_field.

*By William Steve Rodriguez Villamizar (Wisrovi) · https://orcid.org/0009-0005-0710-1861 · Wisrovi Suite*

### 1. The Technical Dilemma
High-offset pagination hits Milvus query window limits and memory spikes. Meanwhile, concatenating raw filter strings mixes quoting rules across INT64, VARCHAR, and ARRAY fields, and evolving schemas often require full re-indexing.

Verified across 18 example folders and 38 unit tests in tests/test_wmilvus.py (1,041 / 1,526 statements = 68% coverage), ensuring deterministic expression building and safe cursor teardown.

![iter_all() Cursor Streaming, build_filter_expr & Partition Routing](https://raw.githubusercontent.com/wisrovi/wmilvus/main/marketing/assets/charts/04_streaming_iter_all_filter_by_partitions.png)

### 2. Internal Implementation & Code Blueprint
iter_all(batch_size=1000, include_vector=False) wraps Milvus query_iterator with automatic cursor cleanup. build_filter_expr translates 9 operators (eq, ne, gt, gte, lt, lte, like, contains, in) for filter_by(limit=100), alongside partition_names routing, delete_by_expr (EXPR_DELETE), and add_collection_field.

```python
from pydantic import BaseModel
from wmilvus import FieldVector, WMilvus

class LogEvent(BaseModel):
    id: str
    service: str
    latency_ms: int
    embedding: list[float] = FieldVector(dim=64)

with WMilvus(LogEvent) as db:
    slow = db.filter_by(partition_names=["prod"], latency_ms__gte=250)
    for batch in db.iter_all(batch_size=1000, partition_names=["prod"]):
        print(len(batch))
    db.delete_by_expr("latency_ms < 10", partition_name="prod")
```

![WriteBuffer Coalescing & Hybrid/Range Search Defaults](https://raw.githubusercontent.com/wisrovi/wmilvus/main/marketing/assets/charts/02_hybrid_rrf_range_search_write_buffer.png)

### 3. Key Engineering Achievements (Verified v0.4.8)
1. **iter_all(batch_size=1000) streams typed Pydantic batches via query_iterator**
2. **build_filter_expr supports 9 operators (eq, ne, gt, gte, lt, lte, like, contains, in)**
3. **Partition routing (partition_names), delete_by_expr & add_collection_field**

> **Open Technical Question:** How do you paginate large Milvus collections and manage partition isolation without hitting query window limits or OOMs?

---
*Install: `pip install wmilvus==0.4.8` · Explore [wisrovi/wmilvus](https://github.com/wisrovi/wmilvus) · PyPI: [wmilvus](https://pypi.org/project/wmilvus/) · Wisrovi Suite: [wisrovi.dev](https://wisrovi.dev)*
