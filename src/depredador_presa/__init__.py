"""Depredador-presa (Lotka-Volterra): modelo, integrador y verificacion."""

from depredador_presa.core import (
    CONDICION_INICIAL,
    ESCENARIOS,
    PARAMETROS_BASE,
    PASO_DT,
    TIEMPO_FINAL,
    Parametros,
    cantidad_conservada,
    derivadas,
    equilibrio,
    integrar,
    integrar_nb,
    medir_periodo,
    periodo_lineal,
    rk4_paso,
    rk4_paso_nb,
)

__all__ = [
    "CONDICION_INICIAL",
    "ESCENARIOS",
    "PARAMETROS_BASE",
    "PASO_DT",
    "TIEMPO_FINAL",
    "Parametros",
    "cantidad_conservada",
    "derivadas",
    "equilibrio",
    "integrar",
    "integrar_nb",
    "medir_periodo",
    "periodo_lineal",
    "rk4_paso",
    "rk4_paso_nb",
]
