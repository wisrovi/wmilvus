Las bases vectoriales rara vez registran quién mutó un embedding ni ofrecen backups locales sin dependencias extra. wmilvus v0.4.8 incluye ForensicModel (_forensic_audit_log), export_to_sqlite/import_from_sqlite y WMilvusIngestStep.

Los modelos que heredan de ForensicModel envían eventos vía ForensicAuditDispatcher (batch_size=50, flush_interval=0,025 s, cola 50.000) a _forensic_audit_log. export_to_sqlite (limit=10.000) e import_from_sqlite (batch_size=500) usan wsqlite>=1.5.0, y WMilvusIngestStep (batch_size=1.000) integra con WPipe.

Cada integración está verificada en tests/test_wmilvus.py (38 tests unitarios, 1.041 de 1.526 sentencias cubiertas = 68% de cobertura) junto a 18 ejemplos.

▸ ForensicAuditDispatcher (batch_size=50, flush 25 ms) escribe en _forensic_audit_log
▸ export_to_sqlite (limit=10.000) e import_from_sqlite (batch_size=500) vía wsqlite
▸ WMilvusIngestStep (batch_size=1.000) para WPipe + 38 tests pytest (68% cobertura)

Instalación: pip install wmilvus==0.4.8

Pruébalo y verifícalo en 10 segundos:
from wmilvus import (
    FieldVector, ForensicModel, WMilvus,
    WMilvusIngestStep, export_to_sqlite, import_from_sqlite,
)

class AuditedFace(ForensicModel):
    id: str
    embedding: list[float] = FieldVector(dim=128)

step = WMilvusIngestStep(AuditedFace, batch_size=1000)
step.process([AuditedFace(id="a1", embedding=[0.1] * 128)])
with WMilvus(AuditedFace) as db:
    export_to_sqlite(db, AuditedFace, "backup.db", limit=10000)
    import_from_sqlite(db, AuditedFace, "backup.db", batch_size=500)

Desliza la guía técnica A6 de 7 diapositivas adjunta (companion_es.pdf) para ver el diagrama de arquitectura, ambos gráficos verificados y las referencias de Suite Wisrovi.

❓ ¿Cómo gestionáis la auditoría de cambios y los backups portables de colecciones Milvus en entornos regulados?

Autor: William Steve Rodriguez Villamizar (Wisrovi)
🔗 Repositorio GitHub, paquete PyPI, portal Suite Wisrovi y ORCID en el primer comentario y en la Diapositiva 7 del PDF adjunto.

#Python #Milvus #WSQLite #WPipe #SuiteWisrovi
