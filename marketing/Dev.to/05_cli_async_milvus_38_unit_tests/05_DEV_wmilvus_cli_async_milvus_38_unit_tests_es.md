---
title: "CLI de wmilvus, AsyncWMilvus y 38 Tests Unitarios (68% Cobertura) en v0.4.8"
published: false
tags: python, milvus, asyncio, spanish
---

# CLI de wmilvus, AsyncWMilvus y 38 Tests Unitarios (68% Cobertura) en v0.4.8

Los servicios FastAPI bloquean su event loop con llamadas síncronas a Milvus e inspeccionar esquemas exige scripts sueltos. wmilvus v0.4.8 incluye CLI wmilvus (ping/inspect), AsyncWMilvus, ConnectionManager y 38 tests pytest.

*Por William Steve Rodriguez Villamizar (Wisrovi) · https://orcid.org/0009-0005-0710-1861 · Suite Wisrovi*

![CLI wmilvus (ping/inspect), AsyncWMilvus, ConnectionManager y 38 Tests](https://raw.githubusercontent.com/wisrovi/wmilvus/main/marketing/assets/charts/05_cli_async_client_38_unit_tests.png)

## Arquitectura y Compromiso de Diseño
AsyncWMilvus delega operaciones de repositorio vía asyncio.to_thread sin bloquear el event loop. ConnectionManager gestiona alias='default', host='localhost', port=19530, db_name='default' y tokens, mientras el CLI Click expone `wmilvus ping` y `wmilvus inspect <collection>`.

La fiabilidad está respaldada por 38 tests unitarios en tests/test_wmilvus.py con 68% de cobertura de sentencias (1.041 de 1.526) y 18 carpetas de ejemplos ejecutables (examples/01_crud hasta 25_high_performance_writes).

![ORM Vectorial Pydantic wmilvus v0.4.8 y Superficie de Índices](https://raw.githubusercontent.com/wisrovi/wmilvus/main/marketing/assets/charts/01_pydantic_vector_orm_hnsw.png)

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

## Por qué esta arquitectura marca la diferencia
- **CLI Click: `wmilvus ping` y `wmilvus inspect <collection>` (puerto 19530)**
- **AsyncWMilvus no bloqueante con asyncio.to_thread + ciclo de vida ConnectionManager**
- **38 tests unitarios en tests/test_wmilvus.py con 1.041 / 1.526 sentencias (68%)**
- **18 carpetas de ejemplos cubriendo CRUD, búsqueda híbrida, async y forense**

**Pregunta para la comunidad:** ¿Cómo testeáis vuestras integraciones con Milvus en CI e inspeccionáis esquemas en vivo desde la terminal?

- Instalar: `pip install wmilvus==0.4.8`
- GitHub: https://github.com/wisrovi/wmilvus
- PyPI: https://pypi.org/project/wmilvus/
- Suite Wisrovi: https://wisrovi.dev
