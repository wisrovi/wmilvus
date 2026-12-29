Versión en español — Milvus con Tipado Seguro en Python: ORM Vectorial Pydantic v2, HNSW y Cliente Async (v0.4.8)

Los diccionarios crudos en pymilvus filtran errores de esquema a producción. wmilvus v0.4.8 mapea modelos Pydantic v2 a colecciones Milvus con FieldVector (5 MetricType, 5 IndexType), WMilvus + AsyncWMilvus y automigración.

**Arquitectura y compromiso de diseño:**
FieldVector adjunta metadatos vectoriales (dim=128 por defecto, MetricType: COSINE/L2/IP/HAMMING/JACCARD, IndexType: HNSW/IVF_FLAT/FLAT/IVF_SQ8/IVF_PQ, HNSW M=16, efConstruction=200) con default_factory=list. Los escalares mapean a columnas VARCHAR, INT64, DOUBLE, BOOL, ARRAY y JSON con automigración.

Respaldado por 18 carpetas de ejemplos ejecutables (examples/01_crud hasta 25_high_performance_writes) y 38 tests unitarios en tests/test_wmilvus.py con 1.041 de 1.526 sentencias cubiertas (68% de cobertura).

1. FieldVector soporta 5 MetricType y 5 IndexType (HNSW M=16, efConstruction=200)
2. Clientes WMilvus y AsyncWMilvus con mapeo explícito de columnas y automigración
3. 18 carpetas de ejemplos y 38 tests unitarios (1.041 / 1.526 sentencias, 68%)

**Instalación:** `pip install wmilvus==0.4.8`

**Inicio rápido:**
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

Gráficos: https://raw.githubusercontent.com/wisrovi/wmilvus/main/marketing/assets/charts/01_pydantic_vector_orm_hnsw.png | https://raw.githubusercontent.com/wisrovi/wmilvus/main/marketing/assets/charts/02_hybrid_rrf_range_search_write_buffer.png

Se agradecen comentarios y contribuciones — ¿Cómo garantizáis la consistencia de dimensiones vectoriales y esquemas escalares en vuestras colecciones Milvus en Python?

Autor: William Steve Rodriguez Villamizar (Wisrovi) · https://orcid.org/0009-0005-0710-1861 | Suite Wisrovi | Repositorio: https://github.com/wisrovi/wmilvus | PyPI: https://pypi.org/project/wmilvus/ | Suite: https://wisrovi.dev
