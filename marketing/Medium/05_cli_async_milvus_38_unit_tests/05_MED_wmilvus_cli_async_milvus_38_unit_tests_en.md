# wmilvus CLI, AsyncWMilvus & 38 Unit Tests (68% Coverage) in v0.4.8
## Architectural Deep Dive: Async FastAPI services block their event loop on sync Milvus calls, and debugging cluster schemas often requires ad-hoc scripts. wmilvus v0.4.8 ships wmilvus CLI (ping/inspect), AsyncWMilvus, ConnectionManager, and 38 pytest tests.

*By William Steve Rodriguez Villamizar (Wisrovi) · https://orcid.org/0009-0005-0710-1861 · Wisrovi Suite*

### 1. The Technical Dilemma
Teams running asyncio backends either wrap every pymilvus call in boilerplate executors or stall the event loop, while operators lack a fast CLI to ping port 19530 and inspect collection schemas and stats.

Reliability is backed by 38 unit tests in tests/test_wmilvus.py achieving 68% statement coverage (1,041 of 1,526 statements) plus 18 runnable example folders (examples/01_crud through 25_high_performance_writes).

![wmilvus CLI (ping/inspect), AsyncWMilvus, ConnectionManager & 38 Tests](https://raw.githubusercontent.com/wisrovi/wmilvus/main/marketing/assets/charts/05_cli_async_client_38_unit_tests.png)

### 2. Internal Implementation & Code Blueprint
AsyncWMilvus delegates repository operations via asyncio.to_thread without blocking the event loop. ConnectionManager manages alias='default', host='localhost', port=19530, db_name='default' and auth tokens, while the Click CLI exposes `wmilvus ping` and `wmilvus inspect <collection>`.

```python
import asyncio
from pydantic import BaseModel
from wmilvus import AsyncWMilvus, FieldVector
from wmilvus.core.connection import ConnectionManager

class Item(BaseModel):
    id: str
    embedding: list[float] = FieldVector(dim=64)

conn = ConnectionManager(host="localhost", port=19530, db_name="default")
async def run():
    db = AsyncWMilvus(Item)
    await db.insert(Item(id="i1", embedding=[0.1] * 64))
    hits = await db[Item].filter_by(id="i1")
    print(hits)

asyncio.run(run())
```

![wmilvus v0.4.8 Pydantic Vector ORM & Index Surface](https://raw.githubusercontent.com/wisrovi/wmilvus/main/marketing/assets/charts/01_pydantic_vector_orm_hnsw.png)

### 3. Key Engineering Achievements (Verified v0.4.8)
1. **Click CLI: `wmilvus ping` & `wmilvus inspect <collection>` (default port 19530)**
2. **AsyncWMilvus non-blocking asyncio.to_thread ORM + ConnectionManager lifecycle**
3. **38 unit tests in tests/test_wmilvus.py covering 1,041 / 1,526 statements (68%)**

> **Open Technical Question:** How do you test Milvus integrations in CI and inspect live collection schemas from the terminal?

---
*Install: `pip install wmilvus==0.4.8` · Explore [wisrovi/wmilvus](https://github.com/wisrovi/wmilvus) · PyPI: [wmilvus](https://pypi.org/project/wmilvus/) · Wisrovi Suite: [wisrovi.dev](https://wisrovi.dev)*
