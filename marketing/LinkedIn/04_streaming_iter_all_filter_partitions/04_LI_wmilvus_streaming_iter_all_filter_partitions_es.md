Cargar colecciones Milvus completas en RAM tumba los workers y los filtros en texto plano fallan en silencio. wmilvus v0.4.8 combina streaming iter_all() con filter_by(), particiones, delete_by_expr y add_collection_field.

iter_all(batch_size=1000, include_vector=False) envuelve query_iterator de Milvus con cierre automático del cursor. build_filter_expr traduce 9 operadores (eq, ne, gt, gte, lt, lte, like, contains, in) para filter_by(limit=100), junto a partition_names, delete_by_expr (EXPR_DELETE) y add_collection_field.

Verificado en 18 carpetas de ejemplos y 38 tests unitarios en tests/test_wmilvus.py (1.041 / 1.526 sentencias = 68% de cobertura), garantizando construcción determinista de filtros y cierre seguro del cursor.

▸ iter_all(batch_size=1000) transmite lotes Pydantic tipados vía query_iterator
▸ build_filter_expr soporta 9 operadores (eq, ne, gt, gte, lt, lte, like, contains, in)
▸ Enrutamiento por particiones (partition_names), delete_by_expr y add_collection_field

Instalación: pip install wmilvus==0.4.8

Pruébalo y verifícalo en 10 segundos:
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

Desliza la guía técnica A6 de 7 diapositivas adjunta (companion_es.pdf) para ver el diagrama de arquitectura, ambos gráficos verificados y las referencias de Suite Wisrovi.

❓ ¿Cómo pagináis grandes colecciones en Milvus y gestionáis el aislamiento por particiones sin sufrir OOMs ni límites de ventana?

Autor: William Steve Rodriguez Villamizar (Wisrovi)
🔗 Repositorio GitHub, paquete PyPI, portal Suite Wisrovi y ORCID en el primer comentario y en la Diapositiva 7 del PDF adjunto.

#Python #Milvus #VectorDB #IngenieriaDeDatos #SuiteWisrovi
