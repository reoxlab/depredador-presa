# Depredador-presa (Lotka-Volterra)

Conejos y zorros: el modelo clásico de Lotka-Volterra (1925–1926), con las
poblaciones x(t) e y(t) animadas en el tiempo y la órbita del retrato de
fase dibujándose a la vez. Vídeo vertical 9:16 hecho con Manim.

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
- **Tests:** 8 passed (`pytest tests/`).

Detalle y tablas en `docs/verificacion.md`.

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

# Vídeo 9:16 (1080x1920, Manim 0.22.1, ~55 s)
PYTHONPATH=src /home/rixuko/venvs/autodromo/bin/python -m manim render -qh --format=mp4 render/escena.py DepredadorPresa
cp media/videos/escena/1920p30/DepredadorPresa.mp4 depredador-presa-9x16.mp4
```

Vídeo final: `depredador-presa-9x16.mp4` (en la raíz del repo).

## Estructura

- `src/depredador_presa/core.py` — solo el modelo: parámetros,
  derivadas, equilibrio, cantidad conservada, RK4 (NumPy + Numba) y
  medida del periodo. Sin nada de visualización.
- `render/escena.py` — escena Manim vertical 9:16.
- `tests/test_core.py` — equilibrio, periodo, conservación de V,
  convergencia de RK4, paridad Numba, órbitas cerradas.
- `docs/verificacion.md` — métricas medidas.

Toda función está comentada en español (docstring: qué hace,
parámetros, qué devuelve, lo no obvio).
