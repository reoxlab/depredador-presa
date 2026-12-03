"""Tests del render v0.2.0: el primer paso RK4 que muestra el video."""

import sys
from pathlib import Path

import pytest

# La escena vive en render/ (sin paquete): se anade su carpeta al path
# para importarla como modulo. El nucleo llega por PYTHONPATH=src.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "render"))

from escena_v020 import primer_paso_rk4  # noqa: E402
from depredador_presa.core import PARAMETROS_BASE  # noqa: E402


def test_primer_paso_rk4_valores_en_vivo():
    """El primer paso RK4 desde (10, 5) es el que muestra el video.

    k1 = (-9.00, +3.00), k2 = k3 = (-9.02, +2.99), k4 = (-9.04, +2.97)
    y el estado tras el paso es (9.91, 5.03). Si estos numeros
    cambiaran, el bloque RK4 del video mentiria: las pendientes se
    muestran a 2 decimales, asi que se exige medio centesimo.
    """
    paso = primer_paso_rk4(PARAMETROS_BASE, 0.01)
    assert paso["k1"] == pytest.approx((-9.00, 3.00), abs=0.005)
    assert paso["k2"] == pytest.approx((-9.02, 2.99), abs=0.005)
    assert paso["k3"] == pytest.approx((-9.02, 2.99), abs=0.005)
    assert paso["k4"] == pytest.approx((-9.04, 2.97), abs=0.005)
    assert paso["estado"] == pytest.approx((9.91, 5.03), abs=0.005)
