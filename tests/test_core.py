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
    integrar_euler,
    integrar_nb,
    medir_periodo,
    periodo_lineal,
    picos_desfase,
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


def test_euler_deriva_mucho_mas_que_rk4():
    """Euler (1 pendiente) deriva V ~0.13 en 60 u.t.; RK4, ~5e-10.

    Con dt = 0.01, la deriva maxima de V con Euler es del orden de
    0.13, mientras que con RK4 es menor que 1e-9: es el contraste que
    justifica usar 4 pendientes en el video v0.2.0.
    """
    x0, y0 = CONDICION_INICIAL
    _, xs_e, ys_e = integrar_euler(x0, y0, 60.0, 0.01, PARAMETROS_BASE)
    v_euler = cantidad_conservada(xs_e, ys_e, PARAMETROS_BASE)
    deriva_euler = float(np.max(np.abs(v_euler - v_euler[0])))
    assert deriva_euler == pytest.approx(0.13, abs=0.01)
    _, xs_r, ys_r = integrar(x0, y0, 60.0, 0.01, PARAMETROS_BASE)
    v_rk4 = cantidad_conservada(xs_r, ys_r, PARAMETROS_BASE)
    deriva_rk4 = float(np.max(np.abs(v_rk4 - v_rk4[0])))
    assert deriva_rk4 < 1e-9
    assert deriva_euler > 1e5 * deriva_rk4


def test_euler_paso_unico_coincide_con_formula():
    """Un paso de Euler es x + dt*dx/dt, sin promediar pendientes.

    Con dt = 0.01 desde (10, 5), las derivadas son (-9, 3), asi que
    el estado tras un paso es (9.91, 5.03): coincide con RK4 a 2
    decimales en el primer paso, pero el error se acumula despues.
    """
    _, xs, ys = integrar_euler(10.0, 5.0, 0.01, 0.01, PARAMETROS_BASE)
    assert xs[1] == pytest.approx(9.91)
    assert ys[1] == pytest.approx(5.03)


def test_picos_desfase_escenario_base():
    """El pico de zorros llega 1.47 u.t. tras el pico de conejos.

    En el escenario base (dt = 0.01, T = 60): primer maximo de x en
    t = 10.08 con 13.68 conejos; siguiente maximo de y en t = 11.55
    con 6.16 zorros; desfase 1.47 u.t. Son los marcadores del video
    v0.2.0.
    """
    x0, y0 = CONDICION_INICIAL
    t, xs, ys = integrar(x0, y0, 60.0, 0.01, PARAMETROS_BASE)
    t_mx, x_max, t_my, y_max, desfase = picos_desfase(t, xs, ys)
    assert t_mx == pytest.approx(10.08, abs=0.01)
    assert x_max == pytest.approx(13.68, abs=0.01)
    assert t_my == pytest.approx(11.55, abs=0.01)
    assert y_max == pytest.approx(6.16, abs=0.01)
    assert desfase == pytest.approx(1.47, abs=0.02)


def test_picos_desfase_gamma_alta():
    """El desfase tambien es positivo con mortalidad alta.

    Con gamma = 1.0 el primer maximo de x esta en t = 5.09 (18.66
    conejos) y el siguiente maximo de y en t = 6.22 (5.00 zorros):
    el desfase (~1.13 u.t.) sigue siendo positivo, como exige el
    mecanismo (primero hay comida, luego hay zorros).
    """
    from depredador_presa.core import ESCENARIOS

    params, _ = ESCENARIOS["gamma_alta"]
    x0, y0 = CONDICION_INICIAL
    t, xs, ys = integrar(x0, y0, 60.0, 0.01, params)
    t_mx, x_max, t_my, y_max, desfase = picos_desfase(t, xs, ys)
    assert t_mx == pytest.approx(5.09, abs=0.01)
    assert x_max == pytest.approx(18.66, abs=0.01)
    assert t_my == pytest.approx(6.22, abs=0.01)
    assert y_max == pytest.approx(5.00, abs=0.01)
    assert desfase > 0.0


def test_picos_desfase_sin_maximos_lanza_error():
    """Sin maximos locales, picos_desfase avisa con ValueError.

    Con series constantes no hay ningun maximo local: la funcion debe
    fallar de forma explicita en vez de devolver numeros sin sentido.
    """
    t = np.linspace(0.0, 10.0, 101)
    xs = np.full(101, 5.0)
    ys = np.full(101, 5.0)
    with pytest.raises(ValueError):
        picos_desfase(t, xs, ys)
