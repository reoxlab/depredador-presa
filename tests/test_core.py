"""Tests del nucleo de Lotka-Volterra: equilibrio, periodo, V, convergencia y paridad Numba."""

import numpy as np
import pytest

from depredador_presa.core import (
    CONDICION_INICIAL,
    PARAMETROS_BASE,
    Parametros,
    cantidad_conservada,
    derivadas,
    equilibrio,
    integrar,
    integrar_nb,
    medir_periodo,
    periodo_lineal,
    rk4_paso,
)


def test_equilibrio_anula_derivadas():
    """En el equilibrio no trivial (x*, y*) ambas derivadas son ~0.

    Se comprueba para los parametros canonicos y para otros dos juegos
    de parametros, para que el test no dependa de un solo caso.
    """
    casos = [
        PARAMETROS_BASE,
        Parametros(alfa=1.0, beta=0.2, delta=0.1, gamma=0.5),
        Parametros(alfa=0.8, beta=0.3, delta=0.05, gamma=0.9),
    ]
    for params in casos:
        x_est, y_est = equilibrio(params)
        assert x_est == pytest.approx(params.gamma / params.delta)
        assert y_est == pytest.approx(params.alfa / params.beta)
        dx, dy = derivadas(x_est, y_est, params)
        assert dx == pytest.approx(0.0, abs=1e-12)
        assert dy == pytest.approx(0.0, abs=1e-12)


def test_equilibrio_es_punto_fijo_de_la_integracion():
    """Integrar desde el equilibrio deja el sistema quieto.

    Con dt = 0.001 y T = 10, la trayectoria no debe moverse mas de
    1e-9 del equilibrio: si las derivadas son cero, RK4 no se mueve.
    """
    x_est, y_est = equilibrio(PARAMETROS_BASE)
    _, xs, ys = integrar(x_est, y_est, 10.0, 0.001, PARAMETROS_BASE)
    assert np.max(np.abs(xs - x_est)) < 1e-9
    assert np.max(np.abs(ys - y_est)) < 1e-9


def test_periodo_medido_cercano_al_lineal():
    """El periodo medido supera al lineal en menos del 20%.

    La orbita canonica es de amplitud grande, asi que su periodo (10.79)
    es mayor que el lineal (9.47); la diferencia es del 14% y debe
    mantenerse acotada: si el periodo medido se alejara mucho, algo
    estaria mal en la dinamica o en la deteccion de maximos.
    """
    x0, y0 = CONDICION_INICIAL
    t, xs, _ = integrar(x0, y0, 60.0, 0.001, PARAMETROS_BASE)
    periodos = medir_periodo(t, xs)
    assert len(periodos) >= 4
    assert np.all(periodos == pytest.approx(periodos[0], abs=0.01))
    t_lin = periodo_lineal(PARAMETROS_BASE)
    assert 1.0 < periodos[0] / t_lin < 1.20


def test_conservacion_v_deriva_pequena():
    """La cantidad conservada V apenas deriva en 60 unidades de tiempo.

    Con dt = 0.001 la deriva |V(T) - V(0)| es del orden de 1e-13, es
    decir, ruido de redondeo: RK4 conserva V casi exactamente porque
    el error por paso es de orden dt^5 y V es suave en la orbita.
    """
    x0, y0 = CONDICION_INICIAL
    _, xs, ys = integrar(x0, y0, 60.0, 0.001, PARAMETROS_BASE)
    v = cantidad_conservada(xs, ys, PARAMETROS_BASE)
    assert abs(v[-1] - v[0]) < 1e-9
    assert np.max(np.abs(v - v[0])) < 1e-9


def test_conservacion_v_mejora_al_refinar_dt():
    """La deriva de V disminuye al refinar dt (convergencia del metodo).

    La deriva maxima de V con dt = 0.01 debe ser al menos 100 veces
    mayor que con dt = 0.001 (el error global de RK4 es de orden dt^4,
    asi que al dividir dt entre 10 el error cae ~10000 veces; se pide
    solo 100 para dejar margen al redondeo).
    """
    x0, y0 = CONDICION_INICIAL
    derivas = []
    for dt in (0.01, 0.001):
        _, xs, ys = integrar(x0, y0, 20.0, dt, PARAMETROS_BASE)
        v = cantidad_conservada(xs, ys, PARAMETROS_BASE)
        derivas.append(np.max(np.abs(v - v[0])))
    assert derivas[0] > 100.0 * derivas[1]


def test_convergencia_rk4_orden_cuatro():
    """El error de RK4 cae como dt^4 al refinar el paso.

    Se toma como referencia la integracion con dt = 0.00025 y se mide
    el error del estado final con dt = 0.01, 0.005 y 0.0025. El cociente
    de errores sucesivos debe acercarse a 16 (= 2^4); se exige que este
    entre 8 y 32 para dejar margen al redondeo y a la referencia.
    """
    x0, y0 = CONDICION_INICIAL
    _, xs_ref, ys_ref = integrar(x0, y0, 10.0, 0.00025, PARAMETROS_BASE)
    errores = []
    for dt in (0.01, 0.005, 0.0025):
        _, xs, ys = integrar(x0, y0, 10.0, dt, PARAMETROS_BASE)
        errores.append(max(abs(xs[-1] - xs_ref[-1]), abs(ys[-1] - ys_ref[-1])))
    assert errores[0] > errores[1] > errores[2]
    cociente1 = errores[0] / errores[1]
    cociente2 = errores[1] / errores[2]
    assert 8.0 < cociente1 < 32.0
    assert 8.0 < cociente2 < 32.0


def test_paridad_numba_bit_a_bit():
    """Numba reproduce bit a bit la integracion de referencia.

    Se comparan los arrays completos (tiempos, presas, depredadores)
    con igualdad exacta: mismas operaciones en el mismo orden y sin
    fastmath, asi que el redondeo IEEE es identico en ambas versiones.
    """
    x0, y0 = CONDICION_INICIAL
    p = PARAMETROS_BASE
    t, xs, ys = integrar(x0, y0, 10.0, 0.001, p)
    t_nb, xs_nb, ys_nb = integrar_nb(x0, y0, 10.0, 0.001, p.alfa, p.beta, p.delta, p.gamma)
    assert np.array_equal(t, t_nb)
    assert np.array_equal(xs, xs_nb)
    assert np.array_equal(ys, ys_nb)


def test_orbitas_cerradas_retrato_fase():
    """La orbita vuelve casi al punto inicial tras un periodo.

    Tras un periodo medido, el estado debe estar a menos de 1e-6 del
    estado inicial: las orbitas son cerradas (V constante implica que
    la trayectoria no se abre ni se cierra).
    """
    x0, y0 = CONDICION_INICIAL
    t, xs, _ = integrar(x0, y0, 60.0, 0.001, PARAMETROS_BASE)
    periodo = medir_periodo(t, xs)[0]
    # Se integra exactamente un periodo (el paso divide al periodo) para
    # no contaminar la comparacion con el error de cuantizacion temporal.
    n_pasos = 10000
    _, xs1, ys1 = integrar(x0, y0, periodo, periodo / n_pasos, PARAMETROS_BASE)
    assert abs(xs1[-1] - x0) < 1e-6
    assert abs(ys1[-1] - y0) < 1e-6
