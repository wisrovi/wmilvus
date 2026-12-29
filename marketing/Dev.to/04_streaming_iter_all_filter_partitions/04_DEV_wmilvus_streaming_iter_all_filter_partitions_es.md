---
title: "Streaming por Cursor, filter_by Tipado y Particiones en wmilvus v0.4.8"
published: false
tags: python, milvus, vectordb, spanish
---

# Streaming por Cursor, filter_by Tipado y Particiones en wmilvus v0.4.8

Cargar colecciones Milvus completas en RAM tumba los workers y los filtros en texto plano fallan en silencio. wmilvus v0.4.8 combina streaming iter_all() con filter_by(), particiones, delete_by_expr y add_collection_field.

*Por William Steve Rodriguez Villamizar (Wisrovi) · https://orcid.org/0009-0005-0710-1861 · Suite Wisrovi*

![Streaming iter_all(), build_filter_expr y Enrutamiento por Particiones](https://raw.githubusercontent.com/wisrovi/wmilvus/main/marketing/assets/charts/04_streaming_iter_all_filter_by_partitions.png)

## Arquitectura y Compromiso de Diseño
iter_all(batch_size=1000, include_vector=False) envuelve query_iterator de Milvus con cierre automático del cursor. build_filter_expr traduce 9 operadores (eq, ne, gt, gte, lt, lte, like, contains, in) para filter_by(limit=100), junto a partition_names, delete_by_expr (EXPR_DELETE) y add_collection_field.

Verificado en 18 carpetas de ejemplos y 38 tests unitarios en tests/test_wmilvus.py (1.041 / 1.526 sentencias = 68% de cobertura), garantizando construcción determinista de filtros y cierre seguro del cursor.

![Coalescencia WriteBuffer y Parámetros de Búsqueda Híbrida/Rango](https://raw.githubusercontent.com/wisrovi/wmilvus/main/marketing/assets/charts/02_hybrid_rrf_range_search_write_buffer.png)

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

## Por qué esta arquitectura marca la diferencia
- **iter_all(batch_size=1000) transmite lotes Pydantic tipados vía query_iterator**
- **build_filter_expr soporta 9 operadores (eq, ne, gt, gte, lt, lte, like, contains, in)**
- **Enrutamiento por particiones (partition_names), delete_by_expr y add_collection_field**
- **38 tests unitarios pytest con 1.041 / 1.526 sentencias cubiertas (68%)**

**Pregunta para la comunidad:** ¿Cómo pagináis grandes colecciones en Milvus y gestionáis el aislamiento por particiones sin sufrir OOMs ni límites de ventana?

- Instalar: `pip install wmilvus==0.4.8`
- GitHub: https://github.com/wisrovi/wmilvus
- PyPI: https://pypi.org/project/wmilvus/
- Suite Wisrovi: https://wisrovi.dev
