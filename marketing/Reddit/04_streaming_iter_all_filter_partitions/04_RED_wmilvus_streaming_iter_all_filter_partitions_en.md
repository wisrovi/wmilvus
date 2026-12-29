[Showcase] Cursor Streaming, Typed filter_by & Partition Routing in wmilvus v0.4.8

Loading entire Milvus collections into RAM crashes workers, while hand-written string filters break silently. wmilvus v0.4.8 pairs iter_all() cursor streaming with filter_by(), partition routing, delete_by_expr, and add_collection_field.

**Architecture & Design Trade-off:**
iter_all(batch_size=1000, include_vector=False) wraps Milvus query_iterator with automatic cursor cleanup. build_filter_expr translates 9 operators (eq, ne, gt, gte, lt, lte, like, contains, in) for filter_by(limit=100), alongside partition_names routing, delete_by_expr (EXPR_DELETE), and add_collection_field.

Verified across 18 example folders and 38 unit tests in tests/test_wmilvus.py (1,041 / 1,526 statements = 68% coverage), ensuring deterministic expression building and safe cursor teardown.

**Verified Repo Highlights:**
1. iter_all(batch_size=1000) streams typed Pydantic batches via query_iterator
2. build_filter_expr supports 9 operators (eq, ne, gt, gte, lt, lte, like, contains, in)
3. Partition routing (partition_names), delete_by_expr & add_collection_field

**Install:** `pip install wmilvus==0.4.8`

**Quick Start:**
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

Charts: https://raw.githubusercontent.com/wisrovi/wmilvus/main/marketing/assets/charts/04_streaming_iter_all_filter_by_partitions.png | https://raw.githubusercontent.com/wisrovi/wmilvus/main/marketing/assets/charts/02_hybrid_rrf_range_search_write_buffer.png

Feedback and contributions welcome — How do you paginate large Milvus collections and manage partition isolation without hitting query window limits or OOMs?

Author: William Steve Rodriguez Villamizar (Wisrovi) · https://orcid.org/0009-0005-0710-1861 | Wisrovi Suite | Repo: https://github.com/wisrovi/wmilvus | PyPI: https://pypi.org/project/wmilvus/ | Suite: https://wisrovi.dev
