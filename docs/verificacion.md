# Verificación del modelo (v0.1.0, Magi)

Todas las mediciones se hicieron con el núcleo
`src/depredador_presa/core.py` (RK4 de paso fijo, Python + NumPy, con
paridad Numba bit a bit). Condición inicial canónica: x0 = 10, y0 = 5.
La cantidad conservada es V(x, y) = δx − γ·ln(x) + βy − α·ln(y).

## Parámetros canónicos

α = 1.1, β = 0.4, δ = 0.1, γ = 0.4. Equilibrio no trivial
(x\*, y\*) = (γ/δ, α/β) = (4.00, 2.75). Periodo lineal
T_lin = 2π/√(αγ) = 9.4723.

## Equilibrio

| Comprobación | Resultado |
|---|---|
| x\*, y\* calculados | 4.000000, 2.750000 |
| dx/dt en el equilibrio | 0.0 (exacto) |
| dy/dt en el equilibrio | 0.0 (exacto) |
| Deriva integrando desde el equilibrio (T = 10, dt = 0.001) | < 1e-9 en x e y |

Verificado además para otros dos juegos de parámetros
(α, β, δ, γ) = (1.0, 0.2, 0.1, 0.5) y (0.8, 0.3, 0.05, 0.9):
en ambos las derivadas en el equilibrio son < 1e-12.

## Periodo (escenario base, T = 60, dt = 0.001)

Periodos medidos por máximos de x con refinado parabólico:
10.7889, 10.7889, 10.7889, 10.7889 (cuatro periodos idénticos a
4 decimales).

| Magnitud | Valor |
|---|---|
| Periodo medio medido | 10.7889 |
| Periodo lineal 2π/√(αγ) | 9.4723 |
| Cociente medido / lineal | 1.1390 |
| Rango de x | [0.51, 13.68] |
| Rango de y | [0.92, 6.16] |
| V0 | 0.308584 |

El periodo medido supera al lineal en un 13.9 %: la órbita canónica
es de amplitud grande y el periodo crece con la amplitud (la
aproximación lineal solo vale cerca del equilibrio).

## Órbitas cerradas

Integrando exactamente un periodo medido (paso = periodo/10000), el
estado final difiere del inicial en menos de 1e-6 en x y en y.

## Conservación de V (T = 60)

| dt | \|V(T) − V(0)\| | máx \|V − V0\| |
|---|---|---|
| 0.01 | 4.820e-10 | 4.935e-10 |
| 0.005 | 2.993e-11 | 3.065e-11 |
| 0.001 | 4.130e-14 | 4.352e-14 |
| 0.0005 | 8.438e-15 | 1.471e-14 |

La deriva cae ~10000 veces al dividir dt entre 10 (de 4.9e-10 a
4.4e-14): error global de orden dt⁴, como corresponde a RK4. Con
dt = 0.001 la deriva es puro ruido de redondeo.

## Convergencia de RK4 (T = 10, referencia dt = 0.00025)

Error del estado final:

| dt | Error |
|---|---|
| 0.01 | 3.011e-10 |
| 0.005 | 1.855e-11 |
| 0.0025 | 1.293e-12 |
| 0.00125 | 2.345e-13 |

Cocientes sucesivos: 16.23, 14.34, 5.52 (esperado ~16 = 2⁴; el
tercer cociente baja porque el error alcanza el piso de redondeo
de doble precisión).

## Paridad Numba

`integrar_nb` (Numba `@njit`, sin fastmath) reproduce **bit a bit**
(`np.array_equal`) los arrays completos de tiempos, presas y
depredadores de `integrar` (T = 10, dt = 0.001).

## Escenarios del vídeo

| Escenario | x\* | y\* | T_lin | T medido | Rango x | Rango y |
|---|---|---|---|---|---|---|
| Base (β = 0.4, γ = 0.4) | 4.00 | 2.75 | 9.47 | 10.79 (4 ciclos) | [0.51, 13.68] | [0.92, 6.16] |
| Depredación doble (β = 0.8) | 4.00 | 1.38 | 9.47 | 14.34 (3 ciclos) | [0.02, 29.07] | [0.12, 5.40] |
| Mortalidad alta (γ = 1.0) | 10.00 | 2.75 | 5.99 | 6.22 (8 ciclos) | [4.55, 18.66] | [1.30, 5.00] |

Con β doble el equilibrio de zorros cae a 1.38 y la órbita se
vuelve extrema: los conejos llegan a 29.07 y se desploman hasta
0.02 (casi extinción) y el periodo se alarga a 14.34. Con γ = 1.0
el equilibrio de conejos sube a 10.0 (igual que x0), los zorros
nunca superan su valor inicial de 5.0 y el ciclo se acelera a 6.22.

## v0.2.0: Euler vs RK4 y desfase de picos (Magi)

Primer paso RK4 desde (10, 5), dt = 0.01 (calculado con `derivadas`):

| Etapa | kx | ky |
|---|---|---|
| k1 | −9.000 | +3.000 |
| k2 | −9.019 | +2.986 |
| k3 | −9.019 | +2.986 |
| k4 | −9.037 | +2.973 |
| Promedio (1-2-2-1) | −9.019 | +2.986 |
| (x1, y1) | 9.910 | 5.030 |

Mecanismo: δxy = 5.0 (nacen 5 zorros) frente a γy = 2.0 (mueren 2).

Deriva máxima de V en 60 u.t. con dt = 0.01: Euler 0.1316, RK4
4.935e-10 (cociente > 1e5). Euler usa una sola pendiente por paso y
la órbita se abre; RK4 promedia cuatro y la órbita se cierra.

Desfase (primer máximo de x y siguiente máximo de y, dt = 0.01):

| Escenario | t máx x | x máx | t máx y | y máx | Desfase |
|---|---|---|---|---|---|
| Base | 10.08 | 13.68 | 11.55 | 6.16 | 1.47 |
| Mortalidad alta (γ = 1.0) | 5.09 | 18.66 | 6.22 | 5.00 | 1.13 |

El desfase es positivo en ambos casos: primero hay comida (pico de
conejos) y luego hay zorros.

Vídeo v0.2.0: 1080×1920, 30 fps, 64.8 s, md5
a890219a9db156856e51da0885d1ce3a. Frames verificados visualmente:
portada, bloque RK4 completo, marcadores de desfase del escenario
base, pies de los tres escenarios, cierre con los tres periodos
(10.79 / 14.34 / 6.22); contadores sincronizados con los puntos en
los tres escenarios.
