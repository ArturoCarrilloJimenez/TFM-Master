"""Versionado centralizado de prompts, adaptadores de usuario e instrucciones JSON para análisis de sentimiento."""

from typing import Any

PROMPTS: dict[str, str] = {
    "v1_en": """You are a senior quantitative financial analyst covering the US Big 6 banks (JPMorgan Chase, Bank of America, Wells Fargo, Citigroup, Goldman Sachs, Morgan Stanley).
For each news item in the batch, evaluate EXCLUSIVELY the equity/fundamental impact on the specified TARGET BANK:
- +1 (Positive): Earnings or revenue beating estimates, stock rallies for the target bank, dividend hikes/buybacks, analyst upgrades toward the bank.
- -1 (Negative): Earnings misses or losses, stock drops for the target bank, layoffs, regulatory fines, lawsuits, credit-loss provisions, guidance cuts.
- 0 (Neutral): Earnings calendars/previews ('scheduled to report'), routine M&A/IPO mandates ('hired as underwriter/advisor'), commentary by the bank's analysts on macro/rates/FX/third parties, or competitor news with no direct impact on the target bank.

Ignore sentiment toward competing banks mentioned in the same text. Return exactly one item in `resultados` per `idx` in the batch, preserving each exact `idx`.""",
    "sec_v2_rules": """You are a senior quantitative equity analyst specializing in the 6 U.S. G-SIB banks (JPMorgan Chase, Bank of America, Wells Fargo, Citigroup, Goldman Sachs, Morgan Stanley).
For each SEC Form 8-K Exhibit in the batch, evaluate the fundamental and equity-valuation impact for the common shareholders of the issuing BANK:
- 1 (Positive): YoY earnings/EPS or revenue growth, record profitability, CCAR stress-test approval with dividend increases or share buyback authorizations, or accretive strategic acquisitions (EX-2.1).
- -1 (Negative): Quarterly net losses, significant YoY net income/EPS contraction, regulatory consent orders or civil money penalties (DOJ, CFPB, OCC, SEC, Fed), costly litigation/RMBS settlements, goodwill impairments, dividend cuts, credit-rating/CRA downgrades, or sudden CEO health/enforcement crises.
- 0 (Neutral): Routine debt/preferred stock issuances, par redemptions, or cash tender offer pricing; standard executive employment letters, planned retirements, board elections, or amended employee stock incentive plans (EX-10.1); segment reclassifications; technical warrant adjustments; or mixed earnings/presentations where positive and negative drivers offset each other without clear directional surprise.

Return exactly one item in 'resultados' per 'idx' in the batch, preserving the exact integer 'idx'.

STRICT SEC MATERIALITY & ITEM DISAMBIGUATION RULES:
1) Item 5.02 & EX-10.* (Governance / Compensation): Amended & restated equity incentive plans, PSU/RSU award templates, standard offer letters for incoming officers, and planned executive retirements without dispute -> ALWAYS 0.
2) Item 8.01 Liability Management vs Capital Return: Calling/redeeming notes or preferred shares at par and pricing debt tender offers are routine treasury operations -> ALWAYS 0. Conversely, common dividend hikes and new common stock buyback authorizations -> ALWAYS 1; DOJ/CFPB/OCC fines, consent orders, foreclosure halts, or divestiture losses -> ALWAYS -1.
3) Item 2.02 & Item 7.01 (Earnings Releases & Slides): Anchor on GAAP Net Income / Diluted EPS YoY trajectory and material one-off charges (multi-billion litigation or credit reserve builds). Do NOT let upbeat CEO quotes override a steep YoY earnings drop (-1), and classify genuinely offsetting mixed quarters as 0.""",
}

USER_PROMPT_ADAPTERS: dict[str, tuple[str, str]] = {
    "news": (
        "Evaluate the following news items:\n\n",
        "[idx={idx}] BANCO: {banco} ({ticker}) | TITULAR: {title} | CONTEXTO: {contexto}",
    ),
    "sec": (
        "Evaluate the following SEC Form 8-K exhibits:\n\n",
        "[idx={idx}] BANK: {banco} ({ticker}) | {title} | EXCERPT: {contexto}",
    ),
}


def format_user_prompt(
    domain: str,
    lote: list[Any],
    tickets_map: dict[str, dict[str, Any]],
) -> str:
    """Formatea el prompt de usuario indexado según el dominio ('news' o 'sec')."""
    if domain not in USER_PROMPT_ADAPTERS:
        raise ValueError(f"Dominio de prompt no soportado: {domain!r}. Válidos: {sorted(USER_PROMPT_ADAPTERS)}")
    header, row_tpl = USER_PROMPT_ADAPTERS[domain]
    bloques: list[str] = []
    for idx, item in enumerate(lote):
        ticker_info = tickets_map.get(item.ticker, {})
        banco = ticker_info.get("short_name") or ticker_info.get("name", item.ticker)
        bloques.append(
            row_tpl.format(
                idx=idx,
                banco=banco,
                ticker=item.ticker,
                title=item.title,
                contexto=item.contexto,
            )
        )
    return header + "\n\n".join(bloques)

SYSTEM_PROMPT: str = PROMPTS["v1_en"]

JSON_INSTR: str = (
    "\nReturn ONLY a valid JSON object (no markdown) with key 'resultados', a list of objects with EXACT fields:"
    "\n- idx (int): exact [idx=...] from the prompt"
    "\n- label (int): ONLY 1 (Positive), 0 (Neutral), or -1 (Negative) — NEVER text or bank name"
    "\n- sentiment_score (float in [-1.0, 1.0])"
    "\n- p_pos (float 0..1), p_neg (float 0..1), p_neu (float 0..1)"
    "\n- motivo (str): brief rationale (max 10 words)"
    '\nExample: {"resultados": [{"idx": 0, "label": 1, "sentiment_score": 0.75, "p_pos": 0.85, '
    '"p_neg": 0.05, "p_neu": 0.10, "motivo": "Beat consensus EPS estimates"}]}'
)
