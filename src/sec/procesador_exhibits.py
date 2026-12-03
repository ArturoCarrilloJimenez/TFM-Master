"""Preprocesamiento relacional, embudo determinista $0 y compresión de anexos SEC Form 8-K."""

import re
from typing import Any

from articulos.models.base_nlp import SENTENCE_SPLIT_REGEX
from articulos.models.sentiment.base_sentiment import EntradaSentimiento
from config.settings import settings
from sec.clasificador_estructural import SAFE_HARBOR_PATTERN, SUBSTANTIVE_METRICS_PATTERN, clasificar_item_8k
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
    r"TABLE\s+OF\s+CONTENTS|Section\s+\d+\.\d+[^.]{3,60}\s+\d{1,3}\s+Section\s+\d+",
    re.IGNORECASE,
)


_ITEM_NUM_ONLY_REGEX: re.Pattern[str] = re.compile(r"^\d+\.\d+$")


def _normalizar_item_code(item: Any) -> str:
    """Garantiza el prefijo estándar 'Item X.XX' en códigos de sección 8-K."""
    limpio = str(item or "").strip()
    if _ITEM_NUM_ONLY_REGEX.match(limpio):
        return f"Item {limpio}"
    return limpio


def _resolver_item_padre(
    acc: str,
    filing_items: Any,
    items_por_acc: dict[str, list[str]],
) -> tuple[str, list[str]]:
    """Selecciona el ítem 8-K sustantivo de mayor prioridad para un `accession_number`."""
    candidatos = sorted(set(_normalizar_item_code(x) for x in items_por_acc.get(acc, []) if x))
    if not candidatos and filing_items:
        candidatos = sorted(
            set(_normalizar_item_code(x) for x in str(filing_items).split(",") if x.strip())
        )

    sustantivos = [it for it in candidatos if it != "Item 9.01"]
    if sustantivos:
        return min(sustantivos, key=lambda x: _ITEM_RANK_MAP.get(x, 999)), candidatos
    if candidatos:
        return candidatos[0], candidatos
    return "Item 8.01", candidatos


def vincular_items_8k(
    rows_ex: list[dict[str, Any]],
    rows_8k: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Vincula cada anexo 8-K con su banco emisor y su ítem sustantivo padre vía `accession_number`."""
    items_por_acc: dict[str, list[str]] = {}
    desc_por_acc_item: dict[tuple[str, str], str] = {}

    for row in rows_8k:
        acc = str(row.get("accession_number") or "")
        it = _normalizar_item_code(row.get("item"))
        if acc and it:
            items_por_acc.setdefault(acc, []).append(it)
            desc_por_acc_item.setdefault((acc, it), str(row.get("item_description") or "")[:100])

    enriquecidos: list[dict[str, Any]] = []
    for row in rows_ex:
        rec = dict(row)
        acc = str(rec.get("accession_number") or "")
        elegido, candidatos = _resolver_item_padre(acc, rec.get("filing_items"), items_por_acc)
        m_fam = re.match(r"^(EX-\d+)", str(rec.get("exhibit_type") or "").strip().upper())

        rec["filing_date"] = str(rec.get("filing_date") or "")[:10]
        rec["linked_item"] = elegido
        rec["linked_item_desc"] = desc_por_acc_item.get((acc, elegido), "")
        rec["resolved_8k_items"] = ", ".join(candidatos) if candidatos else elegido
        rec["exhibit_family"] = m_fam.group(1) if m_fam else "OTHER"
        enriquecidos.append(rec)

    return enriquecidos


def _clasificar_etapa_anexo(row: dict[str, Any], acc_con_primario_99: set[str]) -> str:
    """Asigna la etapa determinista ($0) o `llm_target` a un anexo individual."""
    acc = str(row.get("accession_number") or "")
    ext = str(row.get("exhibit_type") or "").strip().upper()
    desc = str(row.get("exhibit_description") or "").strip().upper()
    txt = str(row.get("content") or "")

    if row.get("error") or len(txt.strip()) < 80:
        return "discard_empty_or_error"
    if REGEX_ANEXOS_DEUDA_LEGAL.match(ext):
        return "deterministic_neutral_legal_debt"
    if ext.startswith("EX-99") and ext not in PRIMARIOS_99 and acc in acc_con_primario_99:
        return "dedup_secondary_ex99"
    if ext in {"EX-99.2", "EX-99.3"} and ("SUPPLEMENT" in desc or " FINANCIAL SUPPLEMENT" in txt[:400].upper()):
        return "deterministic_neutral_supplement"
    return "llm_target"


def aplicar_embudo_estructural_sec(rows_rel: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Clasifica anexos en reglas deterministas de coste $0 frente a candidatos reales para LLM."""
    acc_con_primario_99 = {
        str(r.get("accession_number") or "")
        for r in rows_rel
        if str(r.get("exhibit_type") or "").strip().upper() in PRIMARIOS_99
    }
    return [{**row, "funnel_stage": _clasificar_etapa_anexo(row, acc_con_primario_99)} for row in rows_rel]


def _construir_registro_cuerpo_8k(
    acc: str,
    grupo: list[dict[str, Any]],
) -> dict[str, Any]:
    """Consolida los ítems de un filing 8-K sin anexos en una fila evaluable o neutra ($0)."""
    base = grupo[0]
    todos_items = sorted(set(_normalizar_item_code(r.get("item")) for r in grupo if r.get("item")))
    sustantivos: list[tuple[int, str, str, str]] = []

    for r in grupo:
        it = _normalizar_item_code(r.get("item"))
        if not it or it == "Item 9.01":
            continue
        desc = str(r.get("item_description") or "")
        titular = f"[{r.get('ticker')}] {it}: {desc}"
        content = str(r.get("content") or "")
        cls = clasificar_item_8k(it, titular, content)
        if cls["category"] == "substantive_body":
            sustantivos.append((_ITEM_RANK_MAP.get(it, 999), it, desc, content))

    if sustantivos:
        sustantivos.sort(key=lambda x: x[0])
        _, linked_item, linked_desc, _ = sustantivos[0]
        cuerpo_unido = "\n".join(s[3] for s in sustantivos if s[3].strip())
        stage = "llm_target_body"
    else:
        non_901 = [it for it in todos_items if it != "Item 9.01"]
        linked_item = min(non_901, key=lambda x: _ITEM_RANK_MAP.get(x, 999)) if non_901 else (todos_items[0] if todos_items else "Item 8.01")
        linked_desc = str(base.get("item_description") or "")
        cuerpo_unido = ""
        stage = "deterministic_neutral_body"

    return {
        "accession_number": acc,
        "ticker": str(base.get("ticker") or ""),
        "company_name": str(base.get("company_name") or ""),
        "filing_date": str(base.get("filing_date") or "")[:10],
        "report_date": str(base.get("report_date") or "")[:10],
        "acceptance_date_time": str(base.get("acceptance_date_time") or ""),
        "linked_item": linked_item,
        "linked_item_desc": linked_desc[:100],
        "resolved_8k_items": ", ".join(todos_items) if todos_items else linked_item,
        "exhibit_type": "PRIMARY_8K",
        "exhibit_family": "BODY_8K",
        "exhibit_description": linked_desc[:100],
        "content": cuerpo_unido,
        "funnel_stage": stage,
    }


def extraer_filings_sin_anexo(
    rows_8k: list[dict[str, Any]],
    acc_cubiertos: set[str],
) -> list[dict[str, Any]]:
    """Rescata filings 8-K ausentes de la rama de anexos clasificándolos vía `clasificar_item_8k`."""
    por_acc: dict[str, list[dict[str, Any]]] = {}
    for row in rows_8k:
        acc = str(row.get("accession_number") or "")
        if acc and acc not in acc_cubiertos:
            por_acc.setdefault(acc, []).append(row)

    return [_construir_registro_cuerpo_8k(acc, grupo) for acc, grupo in por_acc.items()]


def _extraer_ventana_anexo(content: str, exhibit_type: str, scan_window: int) -> str:
    """Acota en O(1) el tramo inicial relevante del anexo, saltando índices TOC en contratos."""
    ext_upper = str(exhibit_type or "").upper()
    ventana = content[:scan_window]
    if ext_upper.startswith(("EX-2", "EX-10")):
        pos_whereas = content[:10_000].upper().find("WHEREAS")
        if pos_whereas > 450:
            cabecera = re.split(r"TABLE\s+OF\s+CONTENTS", content[:500], maxsplit=1, flags=re.IGNORECASE)[0].strip()
            prefijo = cabecera[:350] + ". " if cabecera else ""
            ventana = prefijo + content[pos_whereas : pos_whereas + scan_window]

    m_sh = SAFE_HARBOR_PATTERN.search(ventana)
    if m_sh and m_sh.start() > 250:
        return ventana[: m_sh.start()]
    return ventana


def _es_frase_ruido_o_tabla(frase: str) -> bool:
    """Descarta boilerplate legal, índices TOC y tablas financieras aplanadas (>40% dígitos)."""
    if len(frase) < 25:
        return True
    if SAFE_HARBOR_PATTERN.search(frase) or PR_BOILERPLATE_PATTERN.search(frase) or TOC_LINE_PATTERN.search(frase):
        return True
    letras = sum(c.isalpha() for c in frase)
    digitos = sum(c.isdigit() for c in frase)
    return (letras + digitos) > 0 and (digitos / (letras + digitos)) > 0.40


def _limpiar_frases_anexo(ventana: str) -> list[str]:
    """Segmenta la ventana en frases limpias acotadas para evitar bloques sin puntuación."""
    frases_limpias: list[str] = []
    for raw in SENTENCE_SPLIT_REGEX.split(ventana):
        s = re.sub(r"\s+", " ", raw).strip()
        if _es_frase_ruido_o_tabla(s):
            continue
        if len(s) > 550:
            s = s[:550].rsplit(" ", 1)[0] + "..."
        frases_limpias.append(s)
    return frases_limpias


def _seleccionar_frases_presupuesto(frases_limpias: list[str], max_chars: int) -> str:
    """Prioriza apertura + frases con métricas sustantivas respetando orden cronológico."""
    seleccion_idx: set[int] = set()
    presupuesto = 0

    for idx in range(min(2, len(frases_limpias))):
        largo = len(frases_limpias[idx]) + 1
        if presupuesto + largo <= max_chars or idx == 0:
            seleccion_idx.add(idx)
            presupuesto += largo

    for idx in range(2, len(frases_limpias)):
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

    return " ".join(frases_limpias[i] for i in sorted(seleccion_idx))[:max_chars].strip()


def comprimir_anexo_sec(
    content: str,
    exhibit_type: str = "EX-99.1",
    max_chars: int = 1200,
    scan_window: int = 5000,
) -> str:
    """Comprime un anexo SEC 8-K extrayendo el núcleo ejecutivo sin tablas ni avisos legales."""
    if not content:
        return ""
    ventana = _extraer_ventana_anexo(content, exhibit_type, scan_window)
    frases_limpias = _limpiar_frases_anexo(ventana)
    if not frases_limpias:
        return re.sub(r"\s+", " ", content[:max_chars]).strip()
    return _seleccionar_frases_presupuesto(frases_limpias, max_chars)


def preparar_entradas_sec(
    rows_llm: list[dict[str, Any]],
    model: str | None = None,
    prompt_version: str = "sec_v2_rules",
    max_chars_ctx: int = 1200,
) -> tuple[list[str], dict[str, EntradaSentimiento]]:
    """Comprime anexos sustantivos `llm_target` y genera hashes inmutables para el motor común."""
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
