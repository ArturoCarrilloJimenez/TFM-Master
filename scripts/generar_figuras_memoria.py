"""Generador reproducible de figuras editoriales para la memoria del TFM (PDF vectorial + PNG 300 DPI).

Reutiliza `shared.plot_style`, `get_compactor()` y `get_storage_repository()` para garantizar
uniformidad visual en toda la memoria y adherencia a los principios KISS y DRY.
"""

import asyncio
import math
from pathlib import Path
import sys

import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter
import numpy as np
import pandas as pd

PROJ_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJ_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from dependencies.dependencies import get_compactor, get_storage_repository  # noqa: E402
from shared.logging import Logger  # noqa: E402
from shared.plot_style import (  # noqa: E402
    COLORES_TEMA,
    FIGSIZE_DOUBLE,
    FIGSIZE_SINGLE,
    ORDEN_BANCOS,
    PALETA_BANCOS,
    aplicar_estilo_memoria,
    guardar_figura,
)

logger = Logger("GenerarFigurasMemoria")

FIGURES_DIR: Path = PROJ_ROOT / "docs" / "memoria" / "figures"
LOCAL_MULTISOURCE_BRONZE: Path = PROJ_ROOT / "src" / "data" / "multisource_bancos_2010_2023.parquet"

# Matriz anual auditada en src/notebooks/articulos/huggingface/huggingface_2010_2023_EDA.ipynb
FNSPID_V1_ANUAL: dict[int, dict[str, int]] = {
    2010: {"BAC": 0, "C": 0, "GS": 0, "JPM": 0, "MS": 602, "WFC": 0},
    2011: {"BAC": 0, "C": 0, "GS": 0, "JPM": 0, "MS": 527, "WFC": 2},
    2012: {"BAC": 0, "C": 0, "GS": 0, "JPM": 0, "MS": 365, "WFC": 309},
    2013: {"BAC": 0, "C": 0, "GS": 0, "JPM": 0, "MS": 257, "WFC": 285},
    2014: {"BAC": 88, "C": 101, "GS": 0, "JPM": 0, "MS": 375, "WFC": 222},
    2015: {"BAC": 310, "C": 767, "GS": 0, "JPM": 0, "MS": 639, "WFC": 419},
    2016: {"BAC": 323, "C": 943, "GS": 746, "JPM": 0, "MS": 619, "WFC": 2133},
    2017: {"BAC": 348, "C": 1314, "GS": 972, "JPM": 0, "MS": 759, "WFC": 1928},
    2018: {"BAC": 220, "C": 1077, "GS": 805, "JPM": 499, "MS": 713, "WFC": 1095},
    2019: {"BAC": 303, "C": 805, "GS": 563, "JPM": 1724, "MS": 551, "WFC": 833},
    2020: {"BAC": 219, "C": 761, "GS": 1028, "JPM": 660, "MS": 918, "WFC": 1182},
    2021: {"BAC": 0, "C": 0, "GS": 1436, "JPM": 0, "MS": 889, "WFC": 857},
    2022: {"BAC": 0, "C": 1125, "GS": 1429, "JPM": 0, "MS": 1018, "WFC": 850},
    2023: {"BAC": 0, "C": 357, "GS": 1751, "JPM": 0, "MS": 1226, "WFC": 1186},
}


def _fmt_miles(x: float, _pos: int) -> str:
    """Formatea valores enteros del eje Y con separador de miles en español."""
    return f"{int(round(x)):,}".replace(",", ".")


async def _cargar_parquet_df(s3_key: str, local_path: Path | None = None) -> pd.DataFrame:
    """Carga un Parquet desde disco local o Cloudflare R2 usando `ParquetCompactor`."""
    compactor = get_compactor()
    if local_path is not None and local_path.exists():
        raw_bytes = local_path.read_bytes()
    else:
        repo = get_storage_repository()
        try:
            raw_bytes = await repo.get(s3_key)
        finally:
            await repo.close()
    return pd.DataFrame(compactor.decompact(raw_bytes))


def _plot_barras_anuales_bancos(
    df_anual: pd.DataFrame,
    titulo: str,
    ylabel: str,
    destino_sin_ext: Path,
) -> None:
    """Dibuja un gráfico de barras apiladas anual con paleta fija por banco y estilo editorial."""
    cols = [b for b in ORDEN_BANCOS if b in df_anual.columns]
    datos = df_anual[cols]
    colores = [PALETA_BANCOS[b] for b in cols]

    fig, ax = plt.subplots(figsize=FIGSIZE_SINGLE)
    datos.plot(
        kind="bar",
        stacked=True,
        color=colores,
        edgecolor="white",
        linewidth=0.5,
        width=0.72,
        ax=ax,
    )
    ax.set_title(titulo)
    ax.set_xlabel("Año")
    ax.set_ylabel(ylabel)
    ax.yaxis.set_major_formatter(FuncFormatter(_fmt_miles))
    ax.tick_params(axis="x", rotation=0)
    ax.legend(
        title="Entidad (Ticker)",
        loc="upper left",
        bbox_to_anchor=(1.01, 1.0),
        ncol=1,
    )
    fig.tight_layout()
    pdf_p, png_p = guardar_figura(fig, destino_sin_ext)
    logger.info(f"Generada figura: {pdf_p.name} + {png_p.name}")


def _familia_anexo(ex_type: str) -> str:
    """Agrupa códigos `EX-*` de la SEC en familias editoriales legibles."""
    t = str(ex_type).upper()
    if t.startswith("EX-99"):
        return "EX-99* (Comunicados / Resultados)"
    if t.startswith(("EX-5", "EX-8")):
        return "EX-5* / EX-8* (Legal / Fiscal)"
    if t.startswith(("EX-4", "EX-1.")):
        return "EX-4* / EX-1* (Instrumentos / Emisión)"
    return "Otros anexos EX-*"


def generar_figuras_bronze_noticias(df_multi: pd.DataFrame) -> None:
    """Regenera las figuras comparativas de cobertura anual de noticias (FNSPID v1 vs Multisource)."""
    df_fnspid = pd.DataFrame.from_dict(FNSPID_V1_ANUAL, orient="index")
    df_fnspid.index.name = "year"
    _plot_barras_anuales_bancos(
        df_anual=df_fnspid,
        titulo="Cobertura histórica anual por entidad — FNSPID v1 (2010–2023)",
        ylabel="Número de noticias",
        destino_sin_ext=FIGURES_DIR / "bronze_fnspid_v1_cobertura_anual",
    )

    dt = pd.to_datetime(df_multi["datetime"], utc=True, errors="coerce")
    df_tmp = df_multi.assign(year=dt.dt.year)
    matriz_multi = df_tmp.groupby(["year", "ticker"]).size().unstack(fill_value=0)
    _plot_barras_anuales_bancos(
        df_anual=matriz_multi,
        titulo="Cobertura histórica anual por entidad — Multisource consolidado (2010–2023)",
        ylabel="Número de noticias",
        destino_sin_ext=FIGURES_DIR / "bronze_multisource_cobertura_anual",
    )


def generar_figura_sec_exhibits(df_8k: pd.DataFrame, df_exhibits: pd.DataFrame) -> None:
    """Regenera la figura dual de contraste textual Item 2.02 vs EX-99* y evolución anual de anexos."""
    df_8k = df_8k.copy()
    df_exhibits = df_exhibits.copy()

    df_8k["word_count"] = df_8k["content"].fillna("").astype(str).str.split().str.len().clip(lower=1)
    df_exhibits["word_count"] = df_exhibits["content"].fillna("").astype(str).str.split().str.len().clip(lower=1)
    df_exhibits["has_error"] = df_exhibits["error"].fillna("").astype(str).str.strip().ne("")
    df_exhibits["year"] = pd.to_datetime(df_exhibits["filing_date"], errors="coerce").dt.year

    item_202_words = df_8k.loc[df_8k["item"] == "Item 2.02", "word_count"].to_numpy()
    ex99_mask = df_exhibits["exhibit_type"].fillna("").str.startswith("EX-99") & (~df_exhibits["has_error"])
    ex99_words = df_exhibits.loc[ex99_mask, "word_count"].to_numpy()

    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_DOUBLE)

    # Panel izquierdo: Boxplot en escala logarítmica
    bp = axes[0].boxplot(
        [item_202_words, ex99_words],
        tick_labels=["Carátula Item 2.02\n(8-K base)", "Anexo EX-99*\n(Comunicado real)"],
        patch_artist=True,
        widths=0.48,
        medianprops={"color": "white", "linewidth": 1.8},
        whiskerprops={"color": COLORES_TEMA["muted"], "linewidth": 1.0},
        capprops={"color": COLORES_TEMA["muted"], "linewidth": 1.0},
        flierprops={
            "marker": "o",
            "markersize": 3.0,
            "markerfacecolor": COLORES_TEMA["muted"],
            "markeredgecolor": "none",
            "alpha": 0.35,
        },
    )
    for patch, color in zip(bp["boxes"], [COLORES_TEMA["coral"], COLORES_TEMA["cyan"]]):
        patch.set_facecolor(color)
        patch.set_edgecolor(COLORES_TEMA["navy"])
        patch.set_linewidth(0.9)

    axes[0].set_yscale("log")
    axes[0].set_title("Longitud textual: Carátula Item 2.02 vs. EX-99*")
    axes[0].set_ylabel("Número de palabras (escala log10)")

    # Panel derecho: Evolución anual de anexos por familia
    df_exhibits["familia"] = df_exhibits["exhibit_type"].apply(_familia_anexo)
    orden_familias = [
        "EX-99* (Comunicados / Resultados)",
        "EX-5* / EX-8* (Legal / Fiscal)",
        "EX-4* / EX-1* (Instrumentos / Emisión)",
        "Otros anexos EX-*",
    ]
    colores_fam = [
        COLORES_TEMA["navy"],
        COLORES_TEMA["cyan"],
        COLORES_TEMA["teal"],
        COLORES_TEMA["muted"],
    ]
    matriz_exh = pd.crosstab(df_exhibits["year"].dropna().astype(int), df_exhibits["familia"])
    cols_fam = [f for f in orden_familias if f in matriz_exh.columns]
    matriz_exh[cols_fam].plot(
        kind="bar",
        stacked=True,
        color=colores_fam[: len(cols_fam)],
        edgecolor="white",
        linewidth=0.5,
        width=0.72,
        ax=axes[1],
    )
    axes[1].set_title("Evolución anual de anexos 8-K por familia (2010–2023)")
    axes[1].set_xlabel("Año")
    axes[1].set_ylabel("Número de anexos")
    axes[1].yaxis.set_major_formatter(FuncFormatter(_fmt_miles))
    axes[1].tick_params(axis="x", rotation=45)
    axes[1].legend(title="Familia de anexo", loc="upper right", fontsize=7.8)

    fig.tight_layout(w_pad=2.2)
    pdf_p, png_p = guardar_figura(fig, FIGURES_DIR / "bronze_sec_8k_vs_exhibits")
    logger.info(f"Generada figura: {pdf_p.name} + {png_p.name}")


def generar_figura_gatekeeper_silver(df_silver: pd.DataFrame) -> None:
    """Genera la figura dual del Gatekeeper Semántico: auditoría v1 vs. v2 y distribución temática Silver."""
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_DOUBLE)

    # Panel izquierdo: Auditoría iterativa v1 vs. v2 (métricas en %)
    metricas = [
        "Precisión\n(PPV, N=60)",
        "Pureza descarte\n(NPV, N=60)",
        "Exactitud global\n(N=60)",
        "Anclaje explícito\ndel banco",
    ]
    v1_vals = [60.0, 83.3, 71.7, 80.05]
    v2_vals = [83.3, 93.3, 88.3, 97.98]

    x = list(range(len(metricas)))
    width = 0.35
    bars_v1 = axes[0].bar(
        [i - width / 2 for i in x],
        v1_vals,
        width=width,
        label="Gatekeeper v1 (inicial)",
        color=COLORES_TEMA["muted"],
        edgecolor="white",
        linewidth=0.6,
    )
    bars_v2 = axes[0].bar(
        [i + width / 2 for i in x],
        v2_vals,
        width=width,
        label="Gatekeeper v2 (anclaje + reglas)",
        color=COLORES_TEMA["cyan"],
        edgecolor="white",
        linewidth=0.6,
    )
    for bars in (bars_v1, bars_v2):
        for b in bars:
            h = b.get_height()
            axes[0].text(
                b.get_x() + b.get_width() / 2,
                h + 1.4,
                f"{h:.1f}%".replace(".", ","),
                ha="center",
                va="bottom",
                fontsize=7.3,
                color=COLORES_TEMA["navy"],
                fontweight="semibold",
            )

    axes[0].set_title("Auditoría iterativa del Gatekeeper (v1 vs. v2)")
    axes[0].set_ylabel("Porcentaje (%)")
    axes[0].set_ylim(0, 122)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(metricas, fontsize=8.0)
    axes[0].legend(loc="upper left", ncol=1, fontsize=7.4, frameon=True, framealpha=0.92)

    # Panel derecho: Distribución temática final en Capa Silver (27.350 noticias útiles)
    etiquetas_cat = {
        "m&a": "M&A y Reestructuración",
        "earnings": "Resultados (Earnings)",
        "legal": "Regulación y Litigios",
        "macro": "Macroeconomía y Fed",
        "governance": "Gobierno Corporativo",
        "credit": "Riesgo Crediticio",
    }
    conteos = df_silver["category"].value_counts()
    cats_ord = list(conteos.index)
    vals_ord = [int(conteos[c]) for c in cats_ord]
    labels_ord = [etiquetas_cat.get(c, str(c)) for c in cats_ord]
    total_silver = max(len(df_silver), 1)

    colores_cat = [
        COLORES_TEMA["navy"],
        COLORES_TEMA["cyan"],
        COLORES_TEMA["teal"],
        COLORES_TEMA["amber"],
        COLORES_TEMA["coral"],
        COLORES_TEMA["muted"],
    ]
    y_pos = list(range(len(cats_ord)))
    bars_cat = axes[1].barh(
        y_pos,
        vals_ord,
        color=colores_cat[: len(cats_ord)],
        edgecolor="white",
        linewidth=0.6,
        height=0.62,
    )
    axes[1].invert_yaxis()
    max_val = max(vals_ord) if vals_ord else 1
    for b, v in zip(bars_cat, vals_ord):
        pct = v / total_silver * 100.0
        txt_num = f"{v:,}".replace(",", ".")
        txt_pct = f"{pct:.1f}%".replace(".", ",")
        axes[1].text(
            v + max_val * 0.02,
            b.get_y() + b.get_height() / 2,
            f"{txt_num} ({txt_pct})",
            va="center",
            ha="left",
            fontsize=7.6,
            color=COLORES_TEMA["navy"],
            fontweight="semibold",
        )

    axes[1].set_title(f"Distribución temática en Capa Silver (N = {_fmt_miles(total_silver, 0)})")
    axes[1].set_xlabel("Número de noticias útiles")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(labels_ord, fontsize=8.2)
    axes[1].set_xlim(0, max_val * 1.38)
    axes[1].xaxis.set_major_formatter(FuncFormatter(_fmt_miles))
    axes[1].grid(axis="x", linestyle="--", alpha=0.45)
    axes[1].grid(axis="y", visible=False)

    fig.tight_layout(w_pad=2.4)
    pdf_p, png_p = guardar_figura(fig, FIGURES_DIR / "silver_gatekeeper_auditoria")
    logger.info(f"Generada figura: {pdf_p.name} + {png_p.name}")


def generar_figura_silver_mercado(df_stocks: pd.DataFrame, df_macro: pd.DataFrame) -> None:
    """Genera la figura dual de Capa Silver Mercado: colas pesadas vs. Normal y túnel 80% por decil VIX."""
    stocks = df_stocks.copy()
    macro = df_macro.copy()
    stocks["session_date"] = pd.to_datetime(stocks["session_date"])
    macro["session_date"] = pd.to_datetime(macro["session_date"])

    # Calcular retorno t+1 por banco antes de filtrar 2010-2023 para alinear VIX_t -> |r_{t+1}|
    stocks = stocks.sort_values(["ticker", "session_date"])
    stocks["next_log_ret"] = stocks.groupby("ticker")["log_ret_1d"].shift(-1)

    panel = stocks.merge(macro[["session_date", "vix_close"]], on="session_date", how="inner")
    panel = panel[(panel["session_date"] >= "2010-01-01") & (panel["session_date"] <= "2023-12-31")].copy()

    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_DOUBLE)

    # Panel izquierdo: Distribución empírica de log_ret_1d (%) frente a Normal teórica
    ret_pct = panel["log_ret_1d"].dropna().to_numpy(dtype=float) * 100.0
    mu = float(np.mean(ret_pct))
    sigma = float(np.std(ret_pct, ddof=1))
    kurt = float(pd.Series(ret_pct).kurt())  # exceso de curtosis (Fisher)

    bins = np.linspace(-8.0, 8.0, 85)
    axes[0].hist(
        np.clip(ret_pct, -8.0, 8.0),
        bins=bins,
        density=True,
        color=COLORES_TEMA["cyan"],
        alpha=0.55,
        edgecolor="white",
        linewidth=0.3,
        label=f"Empírica US Big 6 (exceso curtosis = {kurt:.1f})".replace(".", ","),
    )
    xs = np.linspace(-8.0, 8.0, 400)
    normal_pdf = (1.0 / (sigma * math.sqrt(2.0 * math.pi))) * np.exp(-0.5 * ((xs - mu) / sigma) ** 2)
    axes[0].plot(
        xs,
        normal_pdf,
        color=COLORES_TEMA["coral"],
        linestyle="--",
        linewidth=1.8,
        label=f"Normal teórica ($\\sigma = {sigma:.2f}\\%$)".replace(".", ","),
    )
    q10, q90 = float(np.percentile(ret_pct, 10)), float(np.percentile(ret_pct, 90))
    axes[0].axvline(q10, color=COLORES_TEMA["navy"], linestyle=":", linewidth=1.2)
    axes[0].axvline(q90, color=COLORES_TEMA["navy"], linestyle=":", linewidth=1.2, label="Cuantiles empíricos [10%, 90%]")
    axes[0].set_title("Retornos diarios US Big 6 vs. Normal (2010–2023)")
    axes[0].set_xlabel("Retorno logarítmico diario (%)")
    axes[0].set_ylabel("Densidad")
    axes[0].set_xlim(-8.0, 8.0)
    axes[0].legend(loc="upper right", fontsize=7.4, frameon=True, framealpha=0.92)

    # Panel derecho: Ancho empírico del túnel 80% (q90 - q10 en t+1) por decil de VIX_t
    panel_vix = panel.dropna(subset=["vix_close", "next_log_ret"]).copy()
    panel_vix["vix_decil"] = pd.qcut(panel_vix["vix_close"], q=10, labels=[f"D{i}" for i in range(1, 11)])
    resumen_vix = (
        panel_vix.groupby("vix_decil", observed=True)["next_log_ret"]
        .agg(
            q10=lambda s: float(np.percentile(s, 10)) * 100.0,
            q90=lambda s: float(np.percentile(s, 90)) * 100.0,
        )
        .reset_index()
    )
    resumen_vix["ancho_tunel"] = resumen_vix["q90"] - resumen_vix["q10"]

    x_dec = list(range(len(resumen_vix)))
    colores_dec = [
        COLORES_TEMA["teal"] if i < 3 else (COLORES_TEMA["cyan"] if i < 7 else COLORES_TEMA["coral"])
        for i in x_dec
    ]
    bars = axes[1].bar(
        x_dec,
        resumen_vix["ancho_tunel"],
        color=colores_dec,
        edgecolor="white",
        linewidth=0.6,
        width=0.68,
    )
    for idx_b, b in enumerate(bars):
        h = b.get_height()
        if idx_b in (0, 4, 9):
            axes[1].text(
                b.get_x() + b.get_width() / 2,
                h + 0.22,
                f"{h:.2f}%".replace(".", ","),
                ha="center",
                va="bottom",
                fontsize=7.6,
                color=COLORES_TEMA["navy"],
                fontweight="semibold",
            )
    axes[1].set_title("Ancho del túnel 80% ($q_{0,90} - q_{0,10}$) según decil de VIX")
    axes[1].set_xlabel("Decil de volatilidad implícita ($\\mathrm{VIX}_t$, de calma D1 a estrés D10)")
    axes[1].set_ylabel("Amplitud empírica en $t+1$ (%)")
    axes[1].set_xticks(x_dec)
    axes[1].set_xticklabels(resumen_vix["vix_decil"].tolist(), fontsize=8.2)
    axes[1].set_ylim(0, float(resumen_vix["ancho_tunel"].max()) * 1.18)

    fig.tight_layout(w_pad=2.4)
    pdf_p, png_p = guardar_figura(fig, FIGURES_DIR / "silver_mercado_eda")
    logger.info(
        f"Generada figura: {pdf_p.name} + {png_p.name} "
        f"(curtosis={kurt:.2f}, VIX D1={resumen_vix['ancho_tunel'].iloc[0]:.2f}%, "
        f"D10={resumen_vix['ancho_tunel'].iloc[-1]:.2f}%)"
    )


def generar_figura_silver_sentimiento(df_silver: pd.DataFrame, df_stocks: pd.DataFrame) -> None:
    """Genera la figura dual de validación de sentimiento: Ground Truth (N=143) y spread diario vs. yfinance."""
    fig, axes = plt.subplots(1, 2, figsize=FIGSIZE_DOUBLE)

    # Panel izquierdo: Comparativa sobre Ground Truth manual (N=143)
    modelos = ["ProsusAI/\nFinBERT", "DeBERTa-v3\nABSA", "Claude Haiku 5.5\n(dirigido al ticker)"]
    accuracies = [60.1, 64.3, 88.8]
    inversiones = [13, 4, 1]
    colores_mod = [COLORES_TEMA["muted"], COLORES_TEMA["cyan"], COLORES_TEMA["navy"]]

    x_m = list(range(len(modelos)))
    bars_m = axes[0].bar(x_m, accuracies, color=colores_mod, edgecolor="white", linewidth=0.7, width=0.52)
    for b, acc, inv in zip(bars_m, accuracies, inversiones):
        h = b.get_height()
        lbl_inv = "1 inv. grave" if inv == 1 else f"{inv} inv. graves"
        acc_txt = f"{acc:.1f}%".replace(".", ",")
        axes[0].text(
            b.get_x() + b.get_width() / 2,
            h + 2.0,
            f"{acc_txt}\n({lbl_inv})",
            ha="center",
            va="bottom",
            fontsize=7.6,
            color=COLORES_TEMA["navy"],
            fontweight="semibold",
        )
    axes[0].set_title("Validación Ground Truth manual (N = 143)")
    axes[0].set_ylabel("Exactitud (%)")
    axes[0].set_xticks(x_m)
    axes[0].set_xticklabels(modelos, fontsize=8.2)
    axes[0].set_ylim(0, 112)

    # Panel derecho: Validación económica externa frente a yfinance (retorno medio diario en bps)
    art = df_silver[["ticker", "date", "sentiment_label"]].copy()
    art["session_date"] = pd.to_datetime(art["date"].astype(str).str.slice(0, 10), errors="coerce")
    mkt = df_stocks[["ticker", "session_date", "log_ret_1d"]].copy()
    mkt["session_date"] = pd.to_datetime(mkt["session_date"])

    cruce = art.merge(mkt, on=["ticker", "session_date"], how="inner").dropna(subset=["log_ret_1d", "sentiment_label"])
    resumen_sent = (
        cruce.groupby("sentiment_label")["log_ret_1d"]
        .agg(media_bps=lambda s: float(s.mean()) * 10000.0, n="count")
        .reindex([-1, 0, 1])
    )
    vals_bps = resumen_sent["media_bps"].tolist()
    counts_sent = resumen_sent["n"].tolist()
    etiquetas_s = [
        f"Negativo (-1)\n(n={_fmt_miles(counts_sent[0], 0)})",
        f"Neutro (0)\n(n={_fmt_miles(counts_sent[1], 0)})",
        f"Positivo (+1)\n(n={_fmt_miles(counts_sent[2], 0)})",
    ]
    colores_s = [COLORES_TEMA["coral"], COLORES_TEMA["muted"], COLORES_TEMA["teal"]]

    x_s = list(range(3))
    bars_s = axes[1].bar(x_s, vals_bps, color=colores_s, edgecolor="white", linewidth=0.7, width=0.52)
    axes[1].axhline(0.0, color=COLORES_TEMA["slate"], linewidth=0.9)
    for b, v in zip(bars_s, vals_bps):
        offset = 6.0 if v >= 0 else -11.0
        va = "bottom" if v >= 0 else "top"
        signo = "+" if v > 0 else ""
        axes[1].text(
            b.get_x() + b.get_width() / 2,
            v + offset,
            f"{signo}{v:.1f} bps".replace(".", ","),
            ha="center",
            va=va,
            fontsize=8.0,
            color=COLORES_TEMA["navy"],
            fontweight="semibold",
        )
    spread_bps = vals_bps[2] - vals_bps[0]
    spread_txt = f"+{spread_bps:.1f}".replace(".", ",")
    axes[1].set_title(f"Retorno diario medio vs. sentimiento (spread {spread_txt} bps)")
    axes[1].set_ylabel("Retorno logarítmico medio (puntos básicos)")
    axes[1].set_xticks(x_s)
    axes[1].set_xticklabels(etiquetas_s, fontsize=8.0)
    ymin = min(vals_bps) * 1.45 if min(vals_bps) < 0 else -20.0
    ymax = max(vals_bps) * 1.38 if max(vals_bps) > 0 else 20.0
    axes[1].set_ylim(ymin, ymax)

    fig.tight_layout(w_pad=2.4)
    pdf_p, png_p = guardar_figura(fig, FIGURES_DIR / "silver_sentimiento_validacion")
    logger.info(f"Generada figura: {pdf_p.name} + {png_p.name} (spread={spread_bps:+.1f} bps, n={len(cruce):,})")


async def main() -> None:
    """Orquesta la regeneración uniforme de todas las figuras de la memoria."""
    aplicar_estilo_memoria()
    df_multi = await _cargar_parquet_df(
        "raw/huggingface/multisource_bancos_2010_2023.parquet",
        local_path=LOCAL_MULTISOURCE_BRONZE,
    )
    generar_figuras_bronze_noticias(df_multi)

    df_8k = await _cargar_parquet_df("raw/sec/8k-2010-2023.parquet")
    df_exhibits = await _cargar_parquet_df("raw/sec/8k-exhibits-2010-2023.parquet")
    generar_figura_sec_exhibits(df_8k, df_exhibits)

    df_silver = await _cargar_parquet_df("processed/huggingface/multisource_bancos_2010_2023.parquet")
    generar_figura_gatekeeper_silver(df_silver)

    df_stocks_silver = await _cargar_parquet_df("processed/yfinance/stocks_2009_2023.parquet")
    df_macro_silver = await _cargar_parquet_df("processed/yfinance/macro_2009_2023.parquet")
    generar_figura_silver_mercado(df_stocks_silver, df_macro_silver)
    generar_figura_silver_sentimiento(df_silver, df_stocks_silver)
    logger.info("Todas las figuras editoriales de la memoria han sido regeneradas.")


if __name__ == "__main__":
    asyncio.run(main())
