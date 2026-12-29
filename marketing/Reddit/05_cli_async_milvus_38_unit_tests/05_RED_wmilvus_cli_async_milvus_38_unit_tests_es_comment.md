Versión en español — CLI de wmilvus, AsyncWMilvus y 38 Tests Unitarios (68% Cobertura) en v0.4.8

Los servicios FastAPI bloquean su event loop con llamadas síncronas a Milvus e inspeccionar esquemas exige scripts sueltos. wmilvus v0.4.8 incluye CLI wmilvus (ping/inspect), AsyncWMilvus, ConnectionManager y 38 tests pytest.

**Arquitectura y compromiso de diseño:**
AsyncWMilvus delega operaciones de repositorio vía asyncio.to_thread sin bloquear el event loop. ConnectionManager gestiona alias='default', host='localhost', port=19530, db_name='default' y tokens, mientras el CLI Click expone `wmilvus ping` y `wmilvus inspect <collection>`.

La fiabilidad está respaldada por 38 tests unitarios en tests/test_wmilvus.py con 68% de cobertura de sentencias (1.041 de 1.526) y 18 carpetas de ejemplos ejecutables (examples/01_crud hasta 25_high_performance_writes).

1. CLI Click: `wmilvus ping` y `wmilvus inspect <collection>` (puerto 19530)
2. AsyncWMilvus no bloqueante con asyncio.to_thread + ciclo de vida ConnectionManager
3. 38 tests unitarios en tests/test_wmilvus.py con 1.041 / 1.526 sentencias (68%)

**Instalación:** `pip install wmilvus==0.4.8`

**Inicio rápido:**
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

Gráficos: https://raw.githubusercontent.com/wisrovi/wmilvus/main/marketing/assets/charts/05_cli_async_client_38_unit_tests.png | https://raw.githubusercontent.com/wisrovi/wmilvus/main/marketing/assets/charts/01_pydantic_vector_orm_hnsw.png

Se agradecen comentarios y contribuciones — ¿Cómo testeáis vuestras integraciones con Milvus en CI e inspeccionáis esquemas en vivo desde la terminal?

Autor: William Steve Rodriguez Villamizar (Wisrovi) · https://orcid.org/0009-0005-0710-1861 | Suite Wisrovi | Repositorio: https://github.com/wisrovi/wmilvus | PyPI: https://pypi.org/project/wmilvus/ | Suite: https://wisrovi.dev
