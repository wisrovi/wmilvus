Llamar flush() tras cada insert fragmenta segmentos en Milvus y el KNN simple ignora umbrales de metadatos. wmilvus v0.4.8 combina WriteBuffer (micro-batches 25 ms / 50 ítems) con search_hybrid (RRFRanker) y search_range.

Con auto_flush=False por defecto, WriteBuffer ejecuta un hilo daemon en segundo plano (cola maxsize=50.000, window_ms=25,0, max_size=50) coalesciendo escrituras. En lectura expone search_hybrid (RRFRanker/WeightedRanker), search_range (radius=0,8, top_k=10), filter_by y streaming iter_all.

Las actualizaciones unitarias admiten inyección explícita data_before y caché LRU de entidades, mientras update_batch ejecuta lotes preservando vectores.

▸ Daemon WriteBuffer agrupa escrituras en ventanas de 25,0 ms / 50 ítems (cola 50.000)
▸ search_hybrid (RRFRanker / WeightedRanker) y search_range (radius=0,8, top_k=10)
▸ auto_flush=False por defecto + update_batch e iteradores streaming iter_all

Instalación: pip install wmilvus==0.4.8

Pruébalo y verifícalo en 10 segundos:
from wmilvus import FieldVector, MetricType, RRFRanker, WMilvus
from pydantic import BaseModel

class DocChunk(BaseModel):
    id: str
    title: str
    embedding: list[float] = FieldVector(dim=64, metric_type=MetricType.COSINE)

with WMilvus(DocChunk, write_buffer=True) as db:
    db.insert(DocChunk(id="d1", title="HNSW", embedding=[0.2] * 64))
    db.flush()
    ranged = db.search_range(vector=[0.2] * 64, radius=0.8, top_k=10)
    hybrid = db.search_hybrid(
        vector=[0.2] * 64, text_query="HNSW", text_field="title",
        ranker=RRFRanker(), top_k=5,
    )

Desliza la guía técnica A6 de 7 diapositivas adjunta (companion_es.pdf) para ver el diagrama de arquitectura, ambos gráficos verificados y las referencias de Suite Wisrovi.

❓ ¿Agrupáis las escrituras vectoriales unitarias en un buffer en segundo plano o enviáis cada petición directa a Milvus?

Autor: William Steve Rodriguez Villamizar (Wisrovi)
🔗 Repositorio GitHub, paquete PyPI, portal Suite Wisrovi y ORCID en el primer comentario y en la Diapositiva 7 del PDF adjunto.

#Python #Milvus #BusquedaHibrida #VectorDB #SuiteWisrovi
