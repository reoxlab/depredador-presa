"""Nucleo separable del modelo depredador-presa de Lotka-Volterra.

Python + Numba. No importa nada de visualizacion: este modulo es solo el
modelo (ecuaciones + integrador RK4 + cantidad conservada) y puede usarse
solo para comparar integradores o alimentar cualquier render.

Modelo clasico (Alfred J. Lotka, 1925; Vito Volterra, 1926):

    dx/dt = alfa*x - beta*x*y
    dy/dt = delta*x*y - gamma*y

con x = presas (conejos) e y = depredadores (zorros), ambas poblaciones
positivas. Los parametros tienen el significado siguiente:

    alfa:  tasa de nacimiento de las presas (sin depredadores crecen
           exponencialmente, dx/dt = alfa*x).
    beta:  tasa de depredacion (cada encuentro presa-depredador quita
           presas a ritmo beta*x*y).
    delta: eficiencia de conversion (cada presa comida produce nuevos
           depredadores a ritmo delta*x*y).
    gamma: tasa de mortalidad de los depredadores (sin presas decaen
           exponencialmente, dy/dt = -gamma*y).

Equilibrios: el trivial (0, 0) y el no trivial

    x* = gamma / delta,   y* = alfa / beta,

en el que ambas derivadas se anulan. Cerca del equilibrio no trivial el
sistema se comporta como un oscilador de frecuencia angular
sqrt(alfa*gamma), de donde el periodo lineal aproximado es
T_lin = 2*pi / sqrt(alfa*gamma); las orbitas reales (de amplitud finita)
tienen periodo mayor que T_lin.

Cantidad conservada (primera integral): a lo largo de cualquier orbita

    V(x, y) = delta*x - gamma*ln(x) + beta*y - alfa*ln(y)

es constante; dV/dt = 0 exactamente. Por eso las orbitas del retrato de
fase (x, y) son curvas cerradas: el sistema no tiene atractores ni
amortiguamiento, cada condicion inicial define su propio ciclo.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numba import njit

#: Tiempo final por defecto de las simulaciones canonicas, en unidades de tiempo.
TIEMPO_FINAL = 60.0
#: Paso de integracion por defecto, en unidades de tiempo.
PASO_DT = 0.001


@dataclass(frozen=True)
class Parametros:
    """Parametros del modelo de Lotka-Volterra.

    Valores canonicos (elegidos por el autor, ver README): alfa = 1.1,
    beta = 0.4, delta = 0.1, gamma = 0.4. Con ellos el equilibrio no
    trivial es (x*, y*) = (4.0, 2.75) y el periodo lineal aproximado es
    2*pi/sqrt(alfa*gamma) = 9.47. La orbita canonica (x0 = 10, y0 = 5)
    recorre x entre 0.51 y 13.68 e y entre 0.92 y 6.16, con periodo
    medido 10.79: unas 5 vueltas y media en 60 unidades de tiempo, lo
    bastante amplia para verse bien y sin acercarse tanto a cero como
    para que la dinamica se vuelva numericamente delicada.

    Atributos:
        alfa: tasa de nacimiento de las presas, en 1/tiempo.
        beta: tasa de depredacion, en 1/(tiempo * poblacion).
        delta: eficiencia de conversion presa -> depredador, en
            1/(tiempo * poblacion).
        gamma: tasa de mortalidad de los depredadores, en 1/tiempo.
    """

    alfa: float = 1.1
    beta: float = 0.4
    delta: float = 0.1
    gamma: float = 0.4


#: Parametros canonicos del proyecto (escenario base del video).
PARAMETROS_BASE = Parametros()
#: Condicion inicial canonica: 10 conejos, 5 zorros.
CONDICION_INICIAL = (10.0, 5.0)


#: Escenarios del video: nombre -> (parametros, etiqueta para el titulo).
ESCENARIOS = {
    "base": (
        Parametros(alfa=1.1, beta=0.4, delta=0.1, gamma=0.4),
        "Base: beta = 0.4, gamma = 0.4",
    ),
    "beta_alta": (
        Parametros(alfa=1.1, beta=0.8, delta=0.1, gamma=0.4),
        "Depredacion doble: beta = 0.8",
    ),
    "gamma_alta": (
        Parametros(alfa=1.1, beta=0.4, delta=0.1, gamma=1.0),
        "Mortalidad alta: gamma = 1.0",
    ),
}


def derivadas(x, y, params):
    """Devuelve las derivadas (dx/dt, dy/dt) del modelo en el punto (x, y).

    Parametros:
        x: poblacion de presas (conejos), debe ser positiva.
        y: poblacion de depredadores (zorros), debe ser positiva.
        params: parametros del modelo (Parametros).

    Devuelve:
        Una tupla (dx_dt, dy_dt) con las derivadas en ese punto, en
        poblacion por unidad de tiempo.
    """
    dx_dt = params.alfa * x - params.beta * x * y
    dy_dt = params.delta * x * y - params.gamma * y
    return dx_dt, dy_dt


def equilibrio(params):
    """Devuelve el equilibrio no trivial (x*, y*) del modelo.

    En ese punto ambas derivadas se anulan: x* = gamma/delta,
    y* = alfa/beta. Es el centro alrededor del cual giran las orbitas.

    Parametros:
        params: parametros del modelo (Parametros).

    Devuelve:
        Una tupla (x_estrella, y_estrella) con las poblaciones de
        equilibrio.
    """
    return params.gamma / params.delta, params.alfa / params.beta


def periodo_lineal(params):
    """Devuelve el periodo aproximado de las oscilaciones pequenas.

    Linealizando alrededor del equilibrio no trivial, el sistema es un
    oscilador de frecuencia angular sqrt(alfa*gamma), de donde
    T_lin = 2*pi / sqrt(alfa*gamma). Es solo una aproximacion: las
    orbitas de amplitud finita tienen periodo mayor.

    Parametros:
        params: parametros del modelo (Parametros).

    Devuelve:
        El periodo lineal aproximado, en unidades de tiempo.
    """
    return 2.0 * np.pi / np.sqrt(params.alfa * params.gamma)


def cantidad_conservada(x, y, params):
    """Devuelve la cantidad conservada V(x, y) del modelo.

    V(x, y) = delta*x - gamma*ln(x) + beta*y - alfa*ln(y).
    A lo largo de cualquier orbita exacta V es constante (dV/dt = 0),
    asi que su deriva numerica mide el error del integrador. Se usa la
    forma con el logaritmo natural; x e y deben ser positivos.

    Parametros:
        x: poblacion de presas, positiva (escalar o array de NumPy).
        y: poblacion de depredadores, positiva (escalar o array).
        params: parametros del modelo (Parametros).

    Devuelve:
        El valor de V en (x, y), con la misma forma que las entradas.
    """
    return (
        params.delta * x
        - params.gamma * np.log(x)
        + params.beta * y
        - params.alfa * np.log(y)
    )


def rk4_paso(x, y, dt, params):
    """Avanza un paso de Runge-Kutta clasico de orden 4 (RK4).

    El paso es de tamano fijo dt. Las cuatro etapas se evaluan con las
    mismas operaciones y en el mismo orden que ``rk4_paso_nb`` para que
    ambas versiones coincidan bit a bit.

    Parametros:
        x: poblacion de presas al inicio del paso.
        y: poblacion de depredadores al inicio del paso.
        dt: tamano del paso, en unidades de tiempo.
        params: parametros del modelo (Parametros).

    Devuelve:
        Una tupla (x_nuevo, y_nuevo) con las poblaciones al final del
        paso.
    """
    k1x, k1y = derivadas(x, y, params)
    k2x, k2y = derivadas(x + 0.5 * dt * k1x, y + 0.5 * dt * k1y, params)
    k3x, k3y = derivadas(x + 0.5 * dt * k2x, y + 0.5 * dt * k2y, params)
    k4x, k4y = derivadas(x + dt * k3x, y + dt * k3y, params)
    x_nuevo = x + (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
    y_nuevo = y + (dt / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
    return x_nuevo, y_nuevo


def integrar(x0, y0, tiempo_final, dt, params):
    """Integra el modelo con RK4 de paso fijo y devuelve la trayectoria.

    Version de referencia en Python + NumPy (escalares). Determinista:
    mismas entradas, misma salida bit a bit.

    Parametros:
        x0: poblacion inicial de presas.
        y0: poblacion inicial de depredadores.
        tiempo_final: tiempo final de la simulacion, en unidades de tiempo.
        dt: paso de integracion, en unidades de tiempo.
        params: parametros del modelo (Parametros).

    Devuelve:
        Una tupla (t, xs, ys) con tres arrays de NumPy de longitud
        n_pasos + 1: los tiempos, las presas y los depredadores.
    """
    n_pasos = int(round(tiempo_final / dt))
    t = np.linspace(0.0, n_pasos * dt, n_pasos + 1)
    xs = np.empty(n_pasos + 1, dtype=np.float64)
    ys = np.empty(n_pasos + 1, dtype=np.float64)
    xs[0] = x0
    ys[0] = y0
    x, y = float(x0), float(y0)
    for i in range(n_pasos):
        x, y = rk4_paso(x, y, dt, params)
        xs[i + 1] = x
        ys[i + 1] = y
    return t, xs, ys


@njit(cache=True)
def rk4_paso_nb(x, y, dt, alfa, beta, delta, gamma):
    """Avanza un paso RK4 (version Numba).

    Identica a ``rk4_paso`` operacion por operacion, compilada con Numba
    (sin fastmath) para que el resultado coincida bit a bit con la
    version de referencia. Los parametros se pasan sueltos porque Numba
    no acepta el dataclass.

    Parametros:
        x: poblacion de presas al inicio del paso.
        y: poblacion de depredadores al inicio del paso.
        dt: tamano del paso, en unidades de tiempo.
        alfa: tasa de nacimiento de las presas.
        beta: tasa de depredacion.
        delta: eficiencia de conversion.
        gamma: tasa de mortalidad de los depredadores.

    Devuelve:
        Una tupla (x_nuevo, y_nuevo) con las poblaciones al final del
        paso.
    """
    k1x = alfa * x - beta * x * y
    k1y = delta * x * y - gamma * y
    x2 = x + 0.5 * dt * k1x
    y2 = y + 0.5 * dt * k1y
    k2x = alfa * x2 - beta * x2 * y2
    k2y = delta * x2 * y2 - gamma * y2
    x3 = x + 0.5 * dt * k2x
    y3 = y + 0.5 * dt * k2y
    k3x = alfa * x3 - beta * x3 * y3
    k3y = delta * x3 * y3 - gamma * y3
    x4 = x + dt * k3x
    y4 = y + dt * k3y
    k4x = alfa * x4 - beta * x4 * y4
    k4y = delta * x4 * y4 - gamma * y4
    x_nuevo = x + (dt / 6.0) * (k1x + 2.0 * k2x + 2.0 * k3x + k4x)
    y_nuevo = y + (dt / 6.0) * (k1y + 2.0 * k2y + 2.0 * k3y + k4y)
    return x_nuevo, y_nuevo


@njit(cache=True)
def integrar_nb(x0, y0, tiempo_final, dt, alfa, beta, delta, gamma):
    """Integra el modelo con RK4 de paso fijo (version Numba).

    Misma trayectoria que ``integrar``, compilada con Numba. Devuelve
    los arrays de tiempos, presas y depredadores; el numero de pasos es
    round(tiempo_final / dt), igual que en la version de referencia.

    Parametros:
        x0: poblacion inicial de presas.
        y0: poblacion inicial de depredadores.
        tiempo_final: tiempo final de la simulacion.
        dt: paso de integracion.
        alfa: tasa de nacimiento de las presas.
        beta: tasa de depredacion.
        delta: eficiencia de conversion.
        gamma: tasa de mortalidad de los depredadores.

    Devuelve:
        Una tupla (t, xs, ys) con los tiempos y las dos poblaciones.
    """
    n_pasos = int(round(tiempo_final / dt))
    t = np.empty(n_pasos + 1, dtype=np.float64)
    xs = np.empty(n_pasos + 1, dtype=np.float64)
    ys = np.empty(n_pasos + 1, dtype=np.float64)
    t[0] = 0.0
    xs[0] = x0
    ys[0] = y0
    x = x0
    y = y0
    for i in range(n_pasos):
        x, y = rk4_paso_nb(x, y, dt, alfa, beta, delta, gamma)
        t[i + 1] = (i + 1) * dt
        xs[i + 1] = x
        ys[i + 1] = y
    return t, xs, ys


def medir_periodo(t, xs):
    """Mide el periodo de las oscilaciones a partir de los maximos de x.

    Detecta los maximos locales de la serie de presas (muestras
    estrictamente mayores que sus dos vecinas) y devuelve los tiempos
    entre maximos consecutivos. Cada instante de maximo se refina con
    interpolacion parabolica sobre las tres muestras vecinas, asi que
    el periodo no queda cuantizado a la rejilla de muestreo. Con
    orbitas periodicas, todos los intervalos coinciden salvo el
    redondeo del muestreo.

    Parametros:
        t: array de tiempos de la simulacion.
        xs: array de la poblacion de presas en esos tiempos.

    Devuelve:
        Un array con los periodos medidos (uno menos que el numero de
        maximos detectados). Vacio si se detectan menos de dos maximos.
    """
    if len(t) < 3 or len(xs) < 3:
        return np.array([], dtype=np.float64)
    dt = t[1] - t[0]
    tiempos_max = []
    for i in range(1, len(xs) - 1):
        if xs[i] > xs[i - 1] and xs[i] > xs[i + 1]:
            # Vertice de la parabola por (i-1, i, i+1): desplazamiento
            # en muestras desde i, entre -0.5 y 0.5.
            denominador = xs[i - 1] - 2.0 * xs[i] + xs[i + 1]
            if denominador == 0.0:
                desplazamiento = 0.0
            else:
                desplazamiento = 0.5 * (xs[i - 1] - xs[i + 1]) / denominador
            tiempos_max.append(t[i] + desplazamiento * dt)
    return np.diff(np.array(tiempos_max))
