Async FastAPI services block their event loop on sync Milvus calls, and debugging cluster schemas often requires ad-hoc scripts. wmilvus v0.4.8 ships wmilvus CLI (ping/inspect), AsyncWMilvus, ConnectionManager, and 38 pytest tests.

AsyncWMilvus delegates repository operations via asyncio.to_thread without blocking the event loop. ConnectionManager manages alias='default', host='localhost', port=19530, db_name='default' and auth tokens, while the Click CLI exposes `wmilvus ping` and `wmilvus inspect <collection>`.

Reliability is backed by 38 unit tests in tests/test_wmilvus.py achieving 68% statement coverage (1,041 of 1,526 statements) plus 18 runnable example folders (examples/01_crud through 25_high_performance_writes).

▸ Click CLI: `wmilvus ping` & `wmilvus inspect <collection>` (default port 19530)
▸ AsyncWMilvus non-blocking asyncio.to_thread ORM + ConnectionManager lifecycle
▸ 38 unit tests in tests/test_wmilvus.py covering 1,041 / 1,526 statements (68%)

Install: pip install wmilvus==0.4.8

Try & verify in 10 seconds:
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

Swipe through the attached 7-slide A6 engineering guide (companion_en.pdf) for the architecture diagram, both verified charts, and full Wisrovi Suite references.

❓ How do you test Milvus integrations in CI and inspect live collection schemas from the terminal?

Author: William Steve Rodriguez Villamizar (Wisrovi)
🔗 GitHub repo, PyPI package, Wisrovi Suite portal & ORCID in the first comment and Slide 7 of the attached PDF.

#Python #Milvus #AsyncIO #Pytest #WisroviSuite
