"""Utilidades compartidas de caché y rollback en Parquet ZSTD (disco local + Cloudflare R2)."""

import hashlib
from pathlib import Path
from typing import Any

from dependencies.dependencies import get_compactor, get_storage_repository
from shared.logging import Logger

logger = Logger("ParquetCache")

# Huellas SHA-256 canónicas vigentes tras consolidación Point-in-Time (ADR-NEWS-06, 2026-12-26)
CANONICAL_SILVER_ARTICULOS_SHA256: str = "015dcb6688a3e64663983c90924e115050c25cd3603427a3a97ebfadadfc4067"
CANONICAL_GOLD_SHA256: str = "4bbdd7f8c53a3f258c25226d3314c5c27e88d646f3fbd7dfb09445878e2fb3ba"


def calcular_sha256_bytes(payload: bytes) -> str:
    """Calcula el digest SHA-256 hexadecimal en minúsculas de un buffer binario."""
    return hashlib.sha256(payload).hexdigest().lower()


def _normalizar_sha256_esperado(expected_sha256: str | None) -> str | None:
    """Valida y normaliza un hash SHA-256 opcional de 64 caracteres hexadecimales."""
    if expected_sha256 is None:
        return None
    norm = expected_sha256.strip().lower()
    if len(norm) != 64 or any(ch not in "0123456789abcdef" for ch in norm):
        raise ValueError(f"`expected_sha256` inválido (se requieren 64 hex): {expected_sha256!r}")
    return norm


async def cargar_parquet_local_o_r2(
    local_path: Path,
    s3_key: str,
    nombre: str = "dataset",
    expected_sha256: str | None = None,
) -> list[dict[str, Any]] | None:
    """Carga un Parquet ZSTD desde disco local o hace fallback a Cloudflare R2.

    Si el archivo existe en disco local se lee directamente sin realizar consultas remotas.
    Cuando se proporciona `expected_sha256`, verifica la integridad de la versión cargada y
    falla explícitamente (`ValueError`) ante cualquier discrepancia sin sobrescribir archivos locales.
    """
    expected = _normalizar_sha256_esperado(expected_sha256)
    compact = get_compactor()
    if local_path.exists():
        raw_bytes = local_path.read_bytes()
        if expected is not None:
            actual_sha = calcular_sha256_bytes(raw_bytes)
            if actual_sha != expected:
                msg = (
                    f"Caché local obsoleta o discrepante para {nombre} en [{local_path}]: "
                    f"SHA-256 local={actual_sha}, esperado={expected}. "
                    f"Elimina o respalda el archivo local antes de descargar la versión vigente desde R2 [{s3_key}]."
                )
                logger.error(msg)
                raise ValueError(msg)
        logger.info(f"Reutilizando {nombre} local: [{local_path}]")
        return compact.decompact(raw_bytes)

    repo = get_storage_repository()
    try:
        raw_bytes = await repo.get(s3_key)
        if expected is not None:
            actual_sha = calcular_sha256_bytes(raw_bytes)
            if actual_sha != expected:
                msg = (
                    f"Objeto remoto discrepante en R2 [{s3_key}] para {nombre}: "
                    f"SHA-256 remoto={actual_sha}, esperado={expected}. "
                    f"No se escribió copia local en [{local_path}]."
                )
                logger.error(msg)
                raise ValueError(msg)
        rows = compact.decompact(raw_bytes)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(raw_bytes)
        logger.info(f"{nombre.capitalize()} recuperado de R2 [{s3_key}] y guardado localmente en [{local_path}].")
        return rows
    except ValueError:
        raise
    except Exception:
        return None
    finally:
        await repo.close()


async def guardar_parquet_local_y_r2(
    rows: list[dict[str, Any]],
    local_path: Path,
    s3_key: str,
    nombre: str = "dataset",
) -> bytes:
    """Compacta registros en Parquet ZSTD, guarda copia local y sincroniza con Cloudflare R2."""
    compact = get_compactor()
    parquet_bytes = compact.compact(rows)

    local_path.parent.mkdir(parents=True, exist_ok=True)
    local_path.write_bytes(parquet_bytes)
    logger.info(f"{nombre.capitalize()} guardado en disco: [{local_path}] ({len(parquet_bytes):,} bytes).")

    repo = get_storage_repository()
    try:
        await repo.save(s3_key, parquet_bytes)
        logger.info(f"{nombre.capitalize()} sincronizado en R2 [{s3_key}] ({len(rows):,} filas).")
    finally:
        await repo.close()

    return parquet_bytes


async def cargar_parquet_cache(
    key_col: str,
    local_path: Path,
    s3_key: str,
) -> dict[str, dict[str, Any]]:
    """Carga una tabla de caché indexada por `key_col` desde disco local o R2."""
    rows = await cargar_parquet_local_o_r2(local_path, s3_key, nombre=f"caché {key_col}")
    if not rows:
        return {}
    return {str(r[key_col]): r for r in rows if r.get(key_col)}


async def guardar_parquet_cache(
    cache_map: dict[str, dict[str, Any]],
    local_path: Path,
    s3_key: str,
    nombre: str = "caché",
) -> None:
    """Persiste un diccionario de caché en Parquet ZSTD local y en Cloudflare R2."""
    if not cache_map:
        return
    await guardar_parquet_local_y_r2(list(cache_map.values()), local_path, s3_key, nombre=f"caché {nombre}")
