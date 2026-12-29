#!/usr/bin/env python3
"""Generate 5 dark-theme matplotlib PNG charts for wmilvus v0.4.8 from verified repo facts."""

from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

CHARTS_DIR = Path(__file__).resolve().parent / "assets" / "charts"
CHARTS_DIR.mkdir(parents=True, exist_ok=True)

BG_FIG = "#0b1120"
BG_AX = "#0f172a"
BORDER = "#334155"
TEXT = "#f8fafc"
MUTED = "#94a3b8"
CYAN = "#38bdf8"
EMERALD = "#10b981"
INDIGO = "#6366f1"
AMBER = "#f59e0b"


def style_ax(ax: plt.Axes, title: str) -> None:
    ax.set_facecolor(BG_AX)
    ax.set_title(title, color=TEXT, fontsize=11, fontweight="bold", pad=10)
    for spine in ax.spines.values():
        spine.set_color(BORDER)
        spine.set_linewidth(1.0)
    ax.tick_params(colors=MUTED, labelsize=9)
    ax.grid(axis="x", color="#1e293b", linestyle="--", linewidth=0.7, alpha=0.8)
    ax.set_axisbelow(True)


def make_chart_01() -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=180)
    fig.patch.set_facecolor(BG_FIG)
    fig.suptitle(
        "wmilvus v0.4.8 · Pydantic Vector ORM & Index Surface (Verified Repo Facts)",
        color=TEXT,
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Vector & Client Surface
    labels1 = [
        "MetricType Enums\n(COSINE, L2, IP, HAMMING, JACCARD)",
        "IndexType Enums\n(HNSW, IVF_FLAT, FLAT, SQ8, PQ)",
        "Client Modes\n(WMilvus + AsyncWMilvus)",
        "HNSW Default M\n(FieldVector M=16)",
    ]
    vals1 = [5, 5, 2, 16]
    colors1 = [CYAN, INDIGO, EMERALD, AMBER]
    y1 = range(len(labels1))
    bars1 = ax1.barh(y1, vals1, color=colors1, height=0.55, edgecolor="none")
    ax1.set_yticks(list(y1))
    ax1.set_yticklabels(labels1, color=TEXT, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 20)
    ax1.set_xlabel("Verified Count / Default Parameter", color=MUTED, fontsize=8.5)
    style_ax(ax1, "FieldVector & Client Primitives")
    for bar, v in zip(bars1, vals1):
        ax1.text(
            v + 0.4,
            bar.get_y() + bar.get_height() / 2,
            str(v),
            va="center",
            ha="left",
            color=TEXT,
            fontsize=9.5,
            fontweight="bold",
        )

    # Panel 2: Repo Footprint & Test Suite
    labels2 = [
        "Example Folders\n(examples/01..25)",
        "Unit Tests\n(tests/test_wmilvus.py)",
        "Statement Coverage\n(1,041 / 1,526 stmts)",
    ]
    vals2 = [18, 38, 68]
    texts2 = ["18 folders", "38 tests", "68% (1,041/1,526)"]
    colors2 = [CYAN, EMERALD, INDIGO]
    y2 = range(len(labels2))
    bars2 = ax2.barh(y2, vals2, color=colors2, height=0.5, edgecolor="none")
    ax2.set_yticks(list(y2))
    ax2.set_yticklabels(labels2, color=TEXT, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 118)
    ax2.set_xlabel("Verified Repository Metrics", color=MUTED, fontsize=8.5)
    style_ax(ax2, "Examples & Pytest Coverage")
    for bar, txt, v in zip(bars2, texts2, vals2):
        ax2.text(
            v + 1.5,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            ha="left",
            color=TEXT,
            fontsize=9,
            fontweight="bold",
        )

    fig.text(
        0.5,
        0.015,
        "Source: wmilvus pyproject.toml (v0.4.8), src/wmilvus/types/__init__.py, tests/test_wmilvus.py · Zero synthetic data",
        ha="center",
        color=MUTED,
        fontsize=8,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    out = CHARTS_DIR / "01_pydantic_vector_orm_hnsw.png"
    fig.savefig(out, facecolor=BG_FIG, dpi=180)
    plt.close(fig)
    return out


def make_chart_02() -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=180)
    fig.patch.set_facecolor(BG_FIG)
    fig.suptitle(
        "wmilvus v0.4.8 · WriteBuffer Coalescing & Hybrid/Range Search Parameters",
        color=TEXT,
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: WriteBuffer & ForensicAuditDispatcher Micro-Batching Defaults
    labels1 = [
        "WriteBuffer Window\n(window_ms=25.0)",
        "ForensicAudit Flush\n(flush_interval=25.0 ms)",
        "WriteBuffer Max Batch\n(max_size=50 items)",
        "ForensicAudit Batch\n(batch_size=50 items)",
    ]
    vals1 = [25.0, 25.0, 50.0, 50.0]
    texts1 = ["25.0 ms", "25.0 ms", "50 items", "50 items"]
    colors1 = [CYAN, INDIGO, EMERALD, AMBER]
    y1 = range(len(labels1))
    bars1 = ax1.barh(y1, vals1, color=colors1, height=0.55, edgecolor="none")
    ax1.set_yticks(list(y1))
    ax1.set_yticklabels(labels1, color=TEXT, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xlim(0, 68)
    ax1.set_xlabel("Default Window (ms) / Batch Size (items)", color=MUTED, fontsize=8.5)
    style_ax(ax1, "Background Daemon Micro-Batching (Queue=50,000)")
    for bar, txt, v in zip(bars1, texts1, vals1):
        ax1.text(
            v + 1.2,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            ha="left",
            color=TEXT,
            fontsize=9,
            fontweight="bold",
        )

    # Panel 2: Search & Ingestion Defaults
    labels2 = [
        "search_range default radius\n(radius=0.8)",
        "search_hybrid default top_k\n(top_k=5)",
        "search_range default top_k\n(top_k=10)",
        "HNSW efConstruction\n(FieldVector default=200)",
    ]
    vals2 = [0.8, 5, 10, 200]
    texts2 = ["0.8", "5", "10", "200"]
    colors2 = [AMBER, CYAN, EMERALD, INDIGO]
    y2 = range(len(labels2))
    bars2 = ax2.barh(y2, vals2, color=colors2, height=0.55, edgecolor="none")
    ax2.set_yticks(list(y2))
    ax2.set_yticklabels(labels2, color=TEXT, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 240)
    ax2.set_xlabel("Verified Default Value", color=MUTED, fontsize=8.5)
    style_ax(ax2, "Search & HNSW Defaults (RRFRanker)")
    for bar, txt, v in zip(bars2, texts2, vals2):
        ax2.text(
            v + 4,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            ha="left",
            color=TEXT,
            fontsize=9,
            fontweight="bold",
        )

    fig.text(
        0.5,
        0.015,
        "Source: src/wmilvus/core/client.py (WriteBuffer, ForensicAuditDispatcher, search_range, search_hybrid) · auto_flush=False",
        ha="center",
        color=MUTED,
        fontsize=8,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    out = CHARTS_DIR / "02_hybrid_rrf_range_search_write_buffer.png"
    fig.savefig(out, facecolor=BG_FIG, dpi=180)
    plt.close(fig)
    return out


def make_chart_03() -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=180)
    fig.patch.set_facecolor(BG_FIG)
    fig.suptitle(
        "wmilvus v0.4.8 · Forensic Audit, WSQLite Backup, WPipe & Coverage",
        color=TEXT,
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Statement Coverage Breakdown (1,041 / 1,526 = 68%)
    covered = 1041
    missed = 1526 - 1041  # 485
    wedges, texts, autotexts = ax1.pie(
        [covered, missed],
        labels=[f"Covered\n{covered} stmts", f"Uncovered\n{missed} stmts"],
        autopct="%1.1f%%",
        startangle=140,
        colors=[EMERALD, "#334155"],
        wedgeprops={"width": 0.42, "edgecolor": BG_FIG, "linewidth": 2},
        textprops={"color": TEXT, "fontsize": 9},
    )
    for at in autotexts:
        at.set_color(TEXT)
        at.set_fontweight("bold")
    ax1.set_facecolor(BG_AX)
    ax1.set_title("Pytest Coverage (38 Tests, 1,526 Stmts)", color=TEXT, fontsize=11, fontweight="bold", pad=10)
    ax1.text(0, 0, "68%\n1,041/1,526", ha="center", va="center", color=CYAN, fontsize=11, fontweight="bold")

    # Panel 2: Integration Batch Sizes & Audit Operations
    labels2 = [
        "import_from_sqlite\n(wsqlite batch_size)",
        "WMilvusIngestStep\n(WPipe batch_size)",
        "export_to_sqlite\n(default limit)",
    ]
    vals2 = [500, 1000, 10000]
    texts2 = ["500 / batch", "1,000 / batch", "10,000 limit"]
    colors2 = [CYAN, INDIGO, EMERALD]
    y2 = range(len(labels2))
    bars2 = ax2.barh(y2, vals2, color=colors2, height=0.5, edgecolor="none")
    ax2.set_yticks(list(y2))
    ax2.set_yticklabels(labels2, color=TEXT, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xscale("log")
    ax2.set_xlim(100, 45000)
    ax2.set_xlabel("Configured Batch / Export Limit (log scale)", color=MUTED, fontsize=8.5)
    style_ax(ax2, "WSQLite & WPipe Integration Defaults")
    for bar, txt, v in zip(bars2, texts2, vals2):
        ax2.text(
            v * 1.15,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            ha="left",
            color=TEXT,
            fontsize=9,
            fontweight="bold",
        )

    # Legend note for ForensicModel operations
    patch = mpatches.Patch(
        color=AMBER,
        label="ForensicModel -> _forensic_audit_log: INSERT | UPDATE | SOFT_DELETE | HARD_DELETE",
    )
    fig.legend(
        handles=[patch],
        loc="lower center",
        bbox_to_anchor=(0.5, 0.015),
        frameon=False,
        labelcolor=MUTED,
        fontsize=8,
    )
    plt.tight_layout(rect=[0, 0.06, 1, 0.93])
    out = CHARTS_DIR / "03_forensic_ghost_audit_sqlite_wpipe.png"
    fig.savefig(out, facecolor=BG_FIG, dpi=180)
    plt.close(fig)
    return out


def make_chart_04() -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=180)
    fig.patch.set_facecolor(BG_FIG)
    fig.suptitle(
        "wmilvus v0.4.8 · iter_all() Streaming, build_filter_expr & Partition Routing",
        color=TEXT,
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: Query & Streaming Defaults
    labels1 = [
        "iter_all() batch_size\n(query_iterator cursor)",
        "filter_by() default limit\n(include_vector=True)",
        "build_filter_expr operators\n(eq,ne,gt,gte,lt,lte,like,contains,in)",
        "EXPR_DELETE audit ID cap\n(delete_by_expr[:64] chars)",
    ]
    vals1 = [1000, 100, 9, 64]
    texts1 = ["1,000 / batch", "100 rows", "9 operators", "64 chars"]
    colors1 = [CYAN, INDIGO, EMERALD, AMBER]
    y1 = range(len(labels1))
    bars1 = ax1.barh(y1, vals1, color=colors1, height=0.55, edgecolor="none")
    ax1.set_yticks(list(y1))
    ax1.set_yticklabels(labels1, color=TEXT, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xscale("log")
    ax1.set_xlim(4, 4500)
    ax1.set_xlabel("Verified Default / Limit (log scale)", color=MUTED, fontsize=8.5)
    style_ax(ax1, "Cursor Streaming & Expression Builder")
    for bar, txt, v in zip(bars1, texts1, vals1):
        ax1.text(
            v * 1.15,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            ha="left",
            color=TEXT,
            fontsize=9,
            fontweight="bold",
        )

    # Panel 2: Partition-Aware & Schema Evolution Surface
    labels2 = [
        "Partition-Aware Methods\n(filter_by, iter_all, search, delete)",
        "build_filter_expr\nComparison & Array Ops",
        "Auto-Migration Hook\n(add_collection_field)",
    ]
    vals2 = [4, 9, 1]
    texts2 = ["4 core paths", "9 ops", "add_collection_field"]
    colors2 = [EMERALD, CYAN, INDIGO]
    y2 = range(len(labels2))
    bars2 = ax2.barh(y2, vals2, color=colors2, height=0.5, edgecolor="none")
    ax2.set_yticks(list(y2))
    ax2.set_yticklabels(labels2, color=TEXT, fontsize=8.5)
    ax2.invert_yaxis()
    ax2.set_xlim(0, 14)
    ax2.set_xlabel("Verified API Surface Count", color=MUTED, fontsize=8.5)
    style_ax(ax2, "Partition Routing & Schema Evolution")
    for bar, txt, v in zip(bars2, texts2, vals2):
        ax2.text(
            v + 0.3,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            ha="left",
            color=TEXT,
            fontsize=9,
            fontweight="bold",
        )

    fig.text(
        0.5,
        0.015,
        "Source: src/wmilvus/core/client.py (build_filter_expr, filter_by, iter_all, delete_by_expr, add_collection_field)",
        ha="center",
        color=MUTED,
        fontsize=8,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    out = CHARTS_DIR / "04_streaming_iter_all_filter_by_partitions.png"
    fig.savefig(out, facecolor=BG_FIG, dpi=180)
    plt.close(fig)
    return out


def make_chart_05() -> Path:
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11, 4.4), dpi=180)
    fig.patch.set_facecolor(BG_FIG)
    fig.suptitle(
        "wmilvus v0.4.8 · CLI (ping/inspect), AsyncWMilvus, ConnectionManager & 38 Tests",
        color=TEXT,
        fontsize=12.2,
        fontweight="bold",
        y=0.98,
    )

    # Panel 1: CLI, ConnectionManager & Async Surface
    labels1 = [
        "CLI Subcommands\n(wmilvus ping & inspect)",
        "Example Folders\n(examples/01..25)",
        "Unit Tests\n(tests/test_wmilvus.py)",
        "Default Milvus Port\n(ConnectionManager port=19530)",
    ]
    vals1 = [2, 18, 38, 19530]
    texts1 = ["2 cmds", "18 folders", "38 tests", "19530"]
    colors1 = [CYAN, INDIGO, EMERALD, AMBER]
    y1 = range(len(labels1))
    bars1 = ax1.barh(y1, vals1, color=colors1, height=0.55, edgecolor="none")
    ax1.set_yticks(list(y1))
    ax1.set_yticklabels(labels1, color=TEXT, fontsize=8.5)
    ax1.invert_yaxis()
    ax1.set_xscale("log")
    ax1.set_xlim(1, 90000)
    ax1.set_xlabel("Verified Count / Port (log scale)", color=MUTED, fontsize=8.5)
    style_ax(ax1, "CLI, ConnectionManager & Test Footprint")
    for bar, txt, v in zip(bars1, texts1, vals1):
        ax1.text(
            v * 1.18,
            bar.get_y() + bar.get_height() / 2,
            txt,
            va="center",
            ha="left",
            color=TEXT,
            fontsize=9,
            fontweight="bold",
        )

    # Panel 2: Pytest Statement Coverage (1,041 / 1,526 = 68%)
    covered = 1041
    missed = 1526 - 1041
    wedges, texts, autotexts = ax2.pie(
        [covered, missed],
        labels=[f"Covered\n{covered} stmts", f"Uncovered\n{missed} stmts"],
        autopct="%1.1f%%",
        startangle=140,
        colors=[EMERALD, "#334155"],
        wedgeprops={"width": 0.42, "edgecolor": BG_FIG, "linewidth": 2},
        textprops={"color": TEXT, "fontsize": 9},
    )
    for at in autotexts:
        at.set_color(TEXT)
        at.set_fontweight("bold")
    ax2.set_facecolor(BG_AX)
    ax2.set_title("tests/test_wmilvus.py (38 Tests, 1,526 Stmts)", color=TEXT, fontsize=11, fontweight="bold", pad=10)
    ax2.text(0, 0, "68%\n1,041/1,526", ha="center", va="center", color=CYAN, fontsize=11, fontweight="bold")

    fig.text(
        0.5,
        0.015,
        "Source: src/wmilvus/cli/main.py, src/wmilvus/core/connection.py, AsyncWMilvus, tests/test_wmilvus.py",
        ha="center",
        color=MUTED,
        fontsize=8,
    )
    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    out = CHARTS_DIR / "05_cli_async_client_38_unit_tests.png"
    fig.savefig(out, facecolor=BG_FIG, dpi=180)
    plt.close(fig)
    return out


def main() -> None:
    for fn in (make_chart_01, make_chart_02, make_chart_03, make_chart_04, make_chart_05):
        p = fn()
        print(f"Generated {p}")


if __name__ == "__main__":
    main()
