# Depredador-presa (Lotka-Volterra)

Conejos y zorros: el modelo clásico de Lotka-Volterra (1925–1926), con las
poblaciones x(t) e y(t) animadas en el tiempo y la órbita del retrato de
fase dibujándose a la vez. Vídeo vertical 9:16 hecho con Manim.

La v0.2.0 explica el algoritmo: un bloque dedicado muestra el primer paso
RK4 en vivo desde (10, 5) y el contraste Euler vs RK4, y cada escenario
termina con sus datos medidos (en el base, los marcadores de desfase
entre los picos de conejos y zorros).

## El modelo

$$\frac{dx}{dt} = \alpha x - \beta x y, \qquad \frac{dy}{dt} = \delta x y - \gamma y$$

- **x** = presas (conejos), **y** = depredadores (zorros).
- **α** = tasa de nacimiento de las presas; **β** = tasa de depredación;
  **δ** = eficiencia de conversión presa → depredador;
  **γ** = tasa de mortalidad de los depredadores.
- Equilibrio no trivial: **x\* = γ/δ, y\* = α/β**.
- Cantidad conservada (primera integral):
  **V(x, y) = δx − γ·ln(x) + βy − α·ln(y)**, constante en cada órbita;
  por eso las órbitas del retrato de fase son curvas cerradas.
- Periodo lineal aproximado (oscilaciones pequeñas alrededor del
  equilibrio): **T_lin = 2π/√(αγ)**.

## Parámetros canónicos

| Parámetro | Valor | Por qué |
|---|---|---|
| α | 1.1 | Natalidad alta: los conejos se recuperan rápido tras cada mínimo |
| β | 0.4 | Depredación fuerte: cada zorro come mucho; el ciclo es amplio |
| δ | 0.1 | Conversión 1:4 (hacen falta 4 conejos por cada zorro nuevo) |
| γ | 0.4 | Mortalidad moderada: los zorros sobreviven sin presas un tiempo |
| x0, y0 | 10, 5 | Lejos del equilibrio (4.0, 2.75): órbita amplia y visible |

Con estos valores el equilibrio es **(x\*, y\*) = (4.00, 2.75)** y
**T_lin = 9.47**. La órbita canónica recorre x entre 0.51 y 13.68 e y
entre 0.92 y 6.16, con periodo medido **10.79** (un 13.9 % más que el
lineal, lo esperado en una órbita de amplitud grande): unas 5 vueltas y
media en 60 unidades de tiempo, sin acercarse tanto a cero como para que
la dinámica se vuelva numéricamente delicada.

## Verificado (v0.1.0, Magi)

- **Equilibrio:** en (4.00, 2.75) ambas derivadas son exactamente 0.0;
  integrando desde el equilibrio el sistema no se mueve (< 1e-9 en 10
  unidades de tiempo).
- **Periodo:** medido por máximos de x (con refinado parabólico):
  10.7889, cuatro periodos idénticos; T_lin = 9.4723; cociente 1.139.
- **Órbitas cerradas:** tras exactamente un periodo medido el estado
  vuelve al inicial a menos de 1e-6.
- **Conservación de V** (T = 60, deriva máxima de V respecto a V0):
  dt = 0.01 → 4.9e-10; dt = 0.005 → 3.1e-11; dt = 0.001 → 4.4e-14;
  dt = 0.0005 → 1.5e-14. La deriva cae ~10000 veces al dividir dt
  entre 10, como corresponde a RK4.
- **Convergencia de RK4** (error del estado final en T = 10 contra
  dt = 0.00025): 3.0e-10 (dt = 0.01), 1.9e-11 (0.005), 1.3e-12
  (0.0025); cocientes 16.2 y 14.3, cerca del 16 = 2⁴ esperado
  (el tercer cociente baja a 5.5 porque el error toca el piso de
  redondeo).
- **Paridad Numba:** la versión `@njit` reproduce **bit a bit** los
  arrays completos (t, x, y) de la versión de referencia.
- **Tests:** 14 passed (`pytest tests/`): los 8 de v0.1.0 más 6 nuevos
  (Euler deriva mucho más que RK4, paso único de Euler, desfase base y
  gamma_alta, error sin máximos locales, y primer paso RK4 en vivo).

Detalle y tablas en `docs/verificacion.md`.

## Verificado (v0.2.0, Magi)

- **Primer paso RK4** desde (10, 5), dt = 0.01: k1 = (−9.00, +3.00),
  k2 = (−9.02, +2.99), k3 = (−9.02, +2.99), k4 = (−9.04, +2.97);
  promedio (−9.02, +2.99); (x1, y1) = (9.91, 5.03). Todo calculado en
  vivo por el núcleo, no fijado en el texto.
- **Euler vs RK4** (T = 60, dt = 0.01, deriva máxima de V): Euler 0.13,
  RK4 4.9e-10. Con una sola pendiente la órbita se abre; con cuatro se
  cierra.
- **Desfase base:** primer máximo de conejos en t = 10.08 (13.68);
  siguiente máximo de zorros en t = 11.55 (6.16); desfase 1.47 u.t.
- **Vídeo:** 1080×1920, 30 fps, 64.8 s; frames verificados (portada,
  bloque RK4, marcadores de desfase, pies de escenario, cierre;
  contadores sincronizados con los puntos).

## Escenarios del vídeo

| Escenario | Parámetros | Periodo | Qué se ve |
|---|---|---|---|
| Base | β = 0.4, γ = 0.4 | 10.79 | Ciclo amplio: x 0.51–13.68, y 0.92–6.16 |
| Depredación doble | β = 0.8 | 14.34 | Ciclos más largos y violentos: x llega a 29.07 y cae a 0.02, y\* baja a 1.38 |
| Mortalidad alta | γ = 1.0 | 6.22 | Ciclos más rápidos: x\* sube a 10.0, los zorros nunca pasan de 5.0 |

## Reproducir

```bash
# Núcleo y tests (venv autodromo: numpy, numba, matplotlib)
PYTHONPATH=src /home/rixuko/venvs/autodromo/bin/python -m pytest tests/ -q

# Vídeo 9:16 v0.1.0 (1080x1920, Manim 0.22.1, ~57 s)
PYTHONPATH=src /home/rixuko/venvs/autodromo/bin/python -m manim render -qh --format=mp4 render/escena.py DepredadorPresa
cp media/videos/escena/1920p30/DepredadorPresa.mp4 depredador-presa-9x16.mp4

# Vídeo 9:16 v0.2.0 (1080x1920, Manim 0.22.1, 64.8 s)
PYTHONPATH=src /home/rixuko/venvs/autodromo/bin/python -m manim render -qh --format=mp4 render/escena_v020.py DepredadorPresaV020
cp media/videos/escena_v020/1920p30/DepredadorPresaV020.mp4 depredador-presa-v020.mp4
```

Vídeo final v0.1.0: `depredador-presa-9x16.mp4` (en la raíz del repo).
Vídeo final v0.2.0: `depredador-presa-v020.mp4` (copia en
`~/workspace/reoxlab/`; el render queda en
`media/videos/escena_v020/1920p30/DepredadorPresaV020.mp4`).

## Estructura

- `src/depredador_presa/core.py` — solo el modelo: parámetros,
  derivadas, equilibrio, cantidad conservada, RK4 (NumPy + Numba) y
  medida del periodo. Sin nada de visualización. En v0.2.0, además:
  `integrar_euler` (comparación de integradores) y `picos_desfase`
  (primer máximo de presas y siguiente de depredadores).
- `render/escena.py` — escena Manim vertical 9:16 (v0.1.0, intacta).
- `render/escena_v020.py` — escena Manim vertical 9:16 (v0.2.0):
  portada con apuesta, bloque RK4 en vivo, los tres escenarios con la
  misma geometría de ejes de la v0.1.0 y cierre con los tres periodos.
- `tests/test_core.py` — equilibrio, periodo, conservación de V,
  convergencia de RK4, paridad Numba, órbitas cerradas; en v0.2.0,
  además: Euler vs RK4 y desfase de picos.
- `docs/verificacion.md` — métricas medidas.

Toda función está comentada en español (docstring: qué hace,
parámetros, qué devuelve, lo no obvio).
