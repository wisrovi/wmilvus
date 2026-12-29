---
title: "Forensic Ghost Audit, WSQLite Backup & WPipe Ingestion in wmilvus v0.4.8"
published: false
tags: python, milvus, sqlite, opensource
---

# Forensic Ghost Audit, WSQLite Backup & WPipe Ingestion in wmilvus v0.4.8

Vector databases rarely track who mutated an embedding or offer zero-dependency local backups. wmilvus v0.4.8 ships ForensicModel (_forensic_audit_log), export_to_sqlite/import_from_sqlite, and WMilvusIngestStep.

*By William Steve Rodriguez Villamizar (Wisrovi) · https://orcid.org/0009-0005-0710-1861 · Wisrovi Suite*

![Forensic Ghost Audit, WSQLite Backup & WPipe Ingestion](https://raw.githubusercontent.com/wisrovi/wmilvus/main/marketing/assets/charts/03_forensic_ghost_audit_sqlite_wpipe.png)

## Architecture & Trade-off
Models inheriting ForensicModel dispatch events via ForensicAuditDispatcher (batch_size=50, flush_interval=0.025s, queue=50,000) into _forensic_audit_log. export_to_sqlite (limit=10,000) and import_from_sqlite (batch_size=500) use wsqlite>=1.5.0, while WMilvusIngestStep (batch_size=1,000) plugs into WPipe.

Every integration is verified in tests/test_wmilvus.py (38 unit tests, 1,041 of 1,526 statements covered = 68% coverage) alongside 18 self-contained examples.

![wmilvus v0.4.8 Pydantic Vector ORM & Index Surface](https://raw.githubusercontent.com/wisrovi/wmilvus/main/marketing/assets/charts/01_pydantic_vector_orm_hnsw.png)

```python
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
```

## Why This Architecture Matters
- **ForensicAuditDispatcher (batch_size=50, 25ms flush) writes _forensic_audit_log**
- **export_to_sqlite (limit=10,000) & import_from_sqlite (batch_size=500) via wsqlite**
- **WMilvusIngestStep (batch_size=1,000) for WPipe + 38 pytest tests (68% coverage)**
- **Tracks INSERT, UPDATE, SOFT_DELETE & HARD_DELETE with ISO-8601 serialization**

**Question for the community:** How do you handle audit logging and portable backups for Milvus vector collections in regulated environments?

- Install: `pip install wmilvus==0.4.8`
- GitHub: https://github.com/wisrovi/wmilvus
- PyPI: https://pypi.org/project/wmilvus/
- Wisrovi Suite: https://wisrovi.dev
