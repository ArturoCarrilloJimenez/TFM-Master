"""Contratos y modelos base para la integración con sistemas de scraping."""

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any


@dataclass
class ScraperTask:
    """Modelo de dominio que representa una tarea individual de extracción web.

    Attributes:
        url: Dirección URL válida a raspar.
        parser_type: Motor de scraping destino ("static_css" o "dynamic_playwright").
        selectors: Diccionario de selectores CSS o FieldSpecs a extraer.
        priority: Nivel de prioridad de 1 a 10 (por defecto 1).
        max_retries: Intentos máximos de reintento ante fallos temporales (por defecto 3).
        context: Metadatos adicionales de negocio (ticker, filing_date, accession_number, etc.).
        headers: Cabeceras HTTP personalizadas opcionales para la petición de scraping.
        exclude_selectors: Selectores CSS o etiquetas a excluir del DOM antes de extraer.
        follow_links: Reglas declarativas opcionales para descubrir y extraer sub-enlaces.
    """

    url: str
    parser_type: str = "static_css"
    selectors: dict[str, Any] = field(default_factory=lambda: {"body_text": "body"})
    priority: int = 1
    max_retries: int = 3
    context: dict[str, Any] = field(default_factory=dict)
    headers: dict[str, str] = field(default_factory=dict)
    exclude_selectors: list[str] | None = None
    follow_links: list[dict[str, Any]] | None = None
    wait_until: str | None = None
    wait_for_selector: str | None = None
    fixed_sleep_s: float | None = None
    timeout_ms: int | None = None
    scroll_to_bottom: bool | None = None
    click_selectors: list[str] | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serializa la tarea al formato esperado por la API Producer."""
        parser_config: dict[str, Any] = {
            "selectors": self.selectors,
        }
        optional_config = {
            "exclude_selectors": self.exclude_selectors,
            "follow_links": self.follow_links,
            "wait_until": self.wait_until,
            "wait_for_selector": self.wait_for_selector,
            "fixed_sleep_s": self.fixed_sleep_s,
            "timeout_ms": self.timeout_ms,
            "scroll_to_bottom": self.scroll_to_bottom,
            "click_selectors": self.click_selectors,
        }
        for key, value in optional_config.items():
            if value is not None:
                parser_config[key] = value

        return {
            "url": self.url,
            "parser_type": self.parser_type,
            "parser_config": parser_config,
            "priority": self.priority,
            "max_retries": self.max_retries,
            "context": self.context,
            "headers": self.headers,
        }


class BaseScraperClient(ABC):
    """Interfaz abstracta que define las operaciones del cliente de scraping."""

    @abstractmethod
    async def dispatch_tasks(
        self,
        job_id: str,
        tasks: list[ScraperTask],
        batch_size: int = 100,
        global_context: dict[str, Any] | None = None,
        run_id: str | None = None,
        execution_mode: str = "batch",
        deadline_seconds: int | None = None,
    ) -> dict[str, Any]:
        """Despacha un conjunto de tareas hacia el sistema de scraping distribuyendo en lotes."""
        pass

    @abstractmethod
    async def get_run_status(self, run_id: str) -> dict[str, Any]:
        """Consulta el estado actual de una ejecución concreta (`GET /v1/scraping/runs/{run_id}`)."""
        pass

    @abstractmethod
    async def list_job_runs(self, job_id: str, limit: int = 20) -> dict[str, Any]:
        """Lista las ejecuciones recientes asociadas a un `job_id` (`GET /v1/scraping/jobs/{job_id}/runs`)."""
        pass

    @abstractmethod
    async def wait_for_run(
        self,
        run_id: str,
        poll_interval_s: float = 5.0,
        max_wait_s: float = 300.0,
    ) -> dict[str, Any]:
        """Espera reactivamente hasta que el `run_id` alcance estado terminal o expire `max_wait_s`."""
        pass
