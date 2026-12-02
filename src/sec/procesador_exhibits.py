"""Preprocesamiento relacional, embudo determinista $0 y compresión de anexos SEC Form 8-K."""

import re
from typing import Any

from articulos.models.base_nlp import SENTENCE_SPLIT_REGEX
from articulos.models.sentiment.base_sentiment import EntradaSentimiento
from config.settings import settings
from sec.clasificador_estructural import SAFE_HARBOR_PATTERN, SUBSTANTIVE_METRICS_PATTERN
from shared.ids import generar_input_hash

# Prioridad de ítems sustantivos del Form 8-K cuando un reporte declara múltiples secciones
PRIORIDAD_ITEMS_8K: tuple[str, ...] = (
    "Item 2.02",  # Results of Operations and Financial Condition (Earnings)
    "Item 1.01",  # Entry into a Material Definitive Agreement (M&A / Contracts)
    "Item 1.02",  # Termination of a Material Definitive Agreement
    "Item 2.01",  # Completion of Acquisition or Disposition of Assets
    "Item 2.05",  # Costs Associated with Exit or Disposal Activities
    "Item 2.06",  # Material Impairments
    "Item 4.02",  # Non-Reliance on Previously Issued Financial Statements
    "Item 8.01",  # Other Events (Buybacks, Dividends, Fines, Litigation, Redemptions)
    "Item 5.02",  # Departure/Election of Directors or Principal Officers; Comp Plans
    "Item 7.01",  # Regulation FD Disclosure (Investor / Earnings Slides)
)

_ITEM_RANK_MAP: dict[str, int] = {item: idx for idx, item in enumerate(PRIORIDAD_ITEMS_8K)}

# Regex estricta con frontera para no colisionar EX-1 con EX-10.* ni EX-2 con EX-23/24/25
REGEX_ANEXOS_DEUDA_LEGAL: re.Pattern[str] = re.compile(
    r"^EX-(?:1|3|4|5|8|12|15|16|23|24|25|31|32|95)(?:\.\d+|[A-Z]|\b|$)",
    re.IGNORECASE,
)

PRIMARIOS_99: frozenset[str] = frozenset({"EX-99", "EX-99.1", "EX-99.01"})

PR_BOILERPLATE_PATTERN: re.Pattern[str] = re.compile(
    r"(?:\bAbout\s+(?:JPMorgan|Bank of America|Wells Fargo|Citi|Citigroup|Goldman Sachs|Morgan Stanley)\b|"
    r"\b(?:Investor|Media)\s+(?:Relations|Contact|Contacts)\s*:|"
    r"\b(?:Reporters|Investors)\s+May\s+Contact\s*:|"
    r"\bconference\s+call\s+and\s+live\s+audio\s+webcast\b|"
    r"\bPursuant\s+to\s+the\s+requirements\s+of\s+the\s+Securities\s+Exchange\s+Act\b)",
    re.IGNORECASE,
)

TOC_LINE_PATTERN: re.Pattern[str] = re.compile(
    r"(?:TABLE\s+OF\s+CONTENTS|(?:Section|ARTICLE)\s+\d+(?:\.\d+)?[^.]{3,80}\s+\d{1,3}\s+(?:Section|ARTICLE)\s+\d+)",
    re.IGNORECASE,
)


def vincular_items_8k(
    rows_ex: list[dict[str, Any]],
    rows_8k: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Vincula cada anexo 8-K con su banco emisor y su ítem sustantivo padre vía `accession_number`.

    Args:
        rows_ex: Registros de `raw/sec/8k-exhibits-2010-2023.parquet`.
        rows_8k: Registros de `raw/sec/8k-2010-2023.parquet`.

    Returns:
        Copia de `rows_ex` enriquecida con `linked_item`, `linked_item_desc`,
        `resolved_8k_items`, `exhibit_family` y `filing_date` normalizado (YYYY-MM-DD).
    """
    items_por_acc: dict[str, list[str]] = {}
    desc_por_acc_item: dict[tuple[str, str], str] = {}

    for row in rows_8k:
        acc = str(row.get("accession_number") or "")
        it = str(row.get("item") or "").strip()
        if acc and it:
            items_por_acc.setdefault(acc, []).append(it)
            desc_por_acc_item.setdefault((acc, it), str(row.get("item_description") or "")[:100])

    enriquecidos: list[dict[str, Any]] = []
    for row in rows_ex:
        rec = dict(row)
        acc = str(rec.get("accession_number") or "")
        candidatos = sorted(set(items_por_acc.get(acc, [])))
        if not candidatos and rec.get("filing_items"):
            candidatos = [x.strip() for x in str(rec["filing_items"]).split(",") if x.strip()]

        sustantivos = [it for it in candidatos if it != "Item 9.01"]
        if sustantivos:
            elegido = min(sustantivos, key=lambda x: _ITEM_RANK_MAP.get(x, 999))
        elif candidatos:
            elegido = candidatos[0]
        else:
            elegido = "Item 8.01"

        ext_raw = str(rec.get("exhibit_type") or "").strip().upper()
        m_fam = re.match(r"^(EX-\d+)", ext_raw)

        rec["filing_date"] = str(rec.get("filing_date") or "")[:10]
        rec["linked_item"] = elegido
        rec["linked_item_desc"] = desc_por_acc_item.get((acc, elegido), "")
        rec["resolved_8k_items"] = ", ".join(candidatos) if candidatos else elegido
        rec["exhibit_family"] = m_fam.group(1) if m_fam else "OTHER"
        enriquecidos.append(rec)

    return enriquecidos


def aplicar_embudo_estructural_sec(rows_rel: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Clasifica anexos en reglas deterministas de coste $0 frente a candidatos reales para LLM.

    Args:
        rows_rel: Anexos ya vinculados con su ítem 8-K padre.

    Returns:
        Lista de registros con el campo `funnel_stage` asignado.
    """
    acc_con_primario_99 = {
        str(r.get("accession_number") or "")
        for r in rows_rel
        if str(r.get("exhibit_type") or "").strip().upper() in PRIMARIOS_99
    }

    salida: list[dict[str, Any]] = []
    for row in rows_rel:
        rec = dict(row)
        acc = str(rec.get("accession_number") or "")
        ext = str(rec.get("exhibit_type") or "").strip().upper()
        desc = str(rec.get("exhibit_description") or "").strip().upper()
        txt = str(rec.get("content") or "")

        if rec.get("error") or len(txt.strip()) < 80:
            stage = "discard_empty_or_error"
        elif REGEX_ANEXOS_DEUDA_LEGAL.match(ext):
            stage = "deterministic_neutral_legal_debt"
        elif ext.startswith("EX-99") and ext not in PRIMARIOS_99 and acc in acc_con_primario_99:
            stage = "dedup_secondary_ex99"
        elif ext in {"EX-99.2", "EX-99.3"} and (
            "SUPPLEMENT" in desc or " FINANCIAL SUPPLEMENT" in txt[:400].upper()
        ):
            stage = "deterministic_neutral_supplement"
        else:
            stage = "llm_target"

        rec["funnel_stage"] = stage
        salida.append(rec)

    return salida


def comprimir_anexo_sec(
    content: str,
    exhibit_type: str = "EX-99.1",
    max_chars: int = 1200,
    scan_window: int = 5000,
) -> str:
    """Comprime un anexo SEC 8-K extrayendo el núcleo ejecutivo sin tablas ni avisos legales.

    Args:
        content: Texto limpio completo del anexo en `8k-exhibits-2010-2023.parquet`.
        exhibit_type: Código del anexo (ej. `EX-99.1`, `EX-10.1`, `EX-2.1`).
        max_chars: Presupuesto máximo de caracteres enviado al LLM (~280 tokens para 1200 chars).
        scan_window: Ventana inicial máxima en caracteres escaneada en RAM.

    Returns:
        Extracto limpio y cronológico acotado a `max_chars`.
    """
    if not content:
        return ""

    ext_upper = str(exhibit_type or "").upper()
    if ext_upper.startswith(("EX-2", "EX-10")):
        pos_whereas = content[:10_000].upper().find("WHEREAS")
        if pos_whereas > 450:
            cabecera = re.split(r"TABLE\s+OF\s+CONTENTS", content[:500], maxsplit=1, flags=re.IGNORECASE)[0].strip()
            ventana = (cabecera[:350] + ". " if cabecera else "") + content[pos_whereas : pos_whereas + scan_window]
        else:
            ventana = content[:scan_window]
    else:
        ventana = content[:scan_window]

    m_sh = SAFE_HARBOR_PATTERN.search(ventana)
    if m_sh and m_sh.start() > 250:
        ventana = ventana[: m_sh.start()]

    frases_brutas = SENTENCE_SPLIT_REGEX.split(ventana)
    frases_limpias: list[str] = []

    for f in frases_brutas:
        s = re.sub(r"\s+", " ", f).strip()
        if len(s) < 25:
            continue
        if SAFE_HARBOR_PATTERN.search(s) or PR_BOILERPLATE_PATTERN.search(s) or TOC_LINE_PATTERN.search(s):
            continue

        letras = sum(c.isalpha() for c in s)
        digitos = sum(c.isdigit() for c in s)
        if (letras + digitos) > 0 and (digitos / (letras + digitos)) > 0.40:
            continue

        if len(s) > 550:
            s = s[:550].rsplit(" ", 1)[0] + "..."
        frases_limpias.append(s)

    if not frases_limpias:
        return re.sub(r"\s+", " ", content[:max_chars]).strip()

    seleccion_idx: set[int] = set()
    presupuesto = 0

    for idx in range(min(2, len(frases_limpias))):
        largo = len(frases_limpias[idx]) + 1
        if presupuesto + largo <= max_chars or idx == 0:
            seleccion_idx.add(idx)
            presupuesto += largo

    for idx in range(2, len(frases_limpias)):
        if idx in seleccion_idx:
            continue
        frase = frases_limpias[idx]
        if SUBSTANTIVE_METRICS_PATTERN.search(frase) and presupuesto + len(frase) + 1 <= max_chars:
            seleccion_idx.add(idx)
            presupuesto += len(frase) + 1

    for idx in range(2, len(frases_limpias)):
        if idx in seleccion_idx:
            continue
        frase = frases_limpias[idx]
        if presupuesto + len(frase) + 1 <= max_chars:
            seleccion_idx.add(idx)
            presupuesto += len(frase) + 1
        elif presupuesto >= int(max_chars * 0.85):
            break

    resultado = " ".join(frases_limpias[i] for i in sorted(seleccion_idx))
    return resultado[:max_chars].strip()


def preparar_entradas_sec(
    rows_llm: list[dict[str, Any]],
    model: str | None = None,
    prompt_version: str = "sec_v2_rules",
    max_chars_ctx: int = 1200,
) -> tuple[list[str], dict[str, EntradaSentimiento]]:
    """Comprime anexos sustantivos `llm_target` y genera hashes inmutables para el motor común.

    Args:
        rows_llm: Anexos filtrados con `funnel_stage == 'llm_target'`.
        model: Identificador del modelo LLM.
        prompt_version: Clave de prompt SEC (`sec_v2_rules`).
        max_chars_ctx: Límite máximo de caracteres por anexo comprimido.

    Returns:
        Tupla (lista de `input_hash` alineada 1:1 con `rows_llm`, diccionario deduplicado).
    """
    resolved_model = model or settings.claude_model_default or "claude-haiku-5-5"
    row_hashes: list[str] = []
    unicas: dict[str, EntradaSentimiento] = {}

    for row in rows_llm:
        ticker = str(row.get("ticker") or "")
        acc = str(row.get("accession_number") or "")
        ext = str(row.get("exhibit_type") or "")
        item = str(row.get("linked_item") or "")
        fdate = str(row.get("filing_date") or "")[:10]
        desc = str(row.get("exhibit_description") or "")[:70]

        ctx_trim = comprimir_anexo_sec(
            content=str(row.get("content") or ""),
            exhibit_type=ext,
            max_chars=max_chars_ctx,
        )
        meta_header = f"8-K ITEM: {item} | EXHIBIT: {ext} | DATE: {fdate} | DESC: {desc}"
        h = generar_input_hash(
            ticker=ticker,
            model=resolved_model,
            prompt_version=prompt_version,
            contexto=f"{acc}:{ext}|{ctx_trim}",
        )
        row_hashes.append(h)

        if h not in unicas:
            unicas[h] = EntradaSentimiento(
                input_hash=h,
                ticker=ticker,
                title=meta_header,
                contexto=ctx_trim,
            )

    return row_hashes, unicas
