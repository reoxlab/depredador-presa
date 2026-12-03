# Guion del reel — Depredador-presa v0.2.0: el algoritmo

Vídeo vertical 9:16, Manim, 64.8 s. Formato inspirado en el reel de Rafael
Espigares (@hieratico.ia) «1 halcón contra 99 palomas» (reglas claras,
apuesta al espectador, simulación real, dato contundente al final), mejorado
para nuestro caso: aquí se EXPLICA EL ALGORITMO y se ve cómo crece la
población de depredadores.

**Regla de oro: las gráficas mandan.** Las curvas x(t)/y(t) y el retrato de
fase siguen centrales, grandes y legibles durante todo el vídeo. La
explicación del algoritmo las acompaña en momentos dedicados, sin
reemplazarlas ni achicarlas.

Todos los números salen del núcleo (`src/depredador_presa/core.py`, RK4,
dt = 0.01 para el vídeo): nada inventado. Parámetros base α = 1.1, β = 0.4,
δ = 0.1, γ = 0.4; condición inicial x0 = 10 conejos, y0 = 5 zorros;
equilibrio (4.00, 2.75); periodo medido base 10.79.

## Bloque 0 — Portada y apuesta (0:00–0:05)

- Título: «Conejos y zorros».
- Pregunta en pantalla: «¿Los zorros se comen a TODOS los conejos… o el
  ciclo no se apaga nunca?»
- «Apuesta antes de verlo: ¿extinción o ciclo sin fin?»
- Las dos ecuaciones (dx/dt = αx − βxy; dy/dt = δxy − γy) y la leyenda
  (x = conejos, y = zorros).

## Bloque 1 — El algoritmo: un paso RK4 en vivo (0:05–0:17)

Momento dedicado (sin gráficas: ecuaciones grandes y legibles).

- «El ordenador no resuelve las ecuaciones: da pasitos de dt = 0.01.»
- RK4: en cada paso calcula 4 pendientes y las promedia con pesos 1-2-2-1:
  x ← x + dt/6 · (k1 + 2k2 + 2k3 + k4), igual para y.
- Primer paso desde (10, 5), con los valores calculados por el núcleo:
  k1 = (−9.00, +3.00), k2 = (−9.02, +2.99), k3 = (−9.02, +2.99),
  k4 = (−9.04, +2.97). Promedio (−9.02, +2.99).
  Nuevo estado: (x1, y1) = (9.91, 5.03).
- El mecanismo, en una línea: «con 10 conejos y 5 zorros, los conejos
  caen (dx/dt = −9) y los zorros crecen (dy/dt = +3): nacen más zorros
  (δxy = 5) de los que mueren (γy = 2)».
- «¿Por qué 4 pendientes y no 1? Con Euler (1 pendiente) la órbita se
  abre: V se va 0.13 en 60 u.t. Con RK4, V se conserva hasta 4.9×10⁻¹⁰:
  la órbita se cierra.»

## Bloque 2 — Escenario base: las gráficas protagonistas (0:17–0:32)

Mismo diseño que la v0.1.0 (ejes grandes, contadores en vivo, retrato de
fase): trazado de 60 u.t. en 11 s.

- Al terminar el trazado, marcadores de desfase sobre la gráfica temporal:
  línea vertical en t = 10.08 con la etiqueta «13.68 (t = 10.08)»
  y en t = 11.55 con la etiqueta «6.16»; el pie recoge ambos
  instantes: «Zorros tras conejos: 1.47 u.t. (10.08 → 11.55)».
- Texto: «Primero hay comida, luego hay zorros: el pico de zorros llega
  1.47 u.t. después del pico de conejos.»
- Periodo base: 10.79.

## Bloque 3 — Depredación doble, β = 0.8 (0:32–0:45)

Mismo diseño, trazado en 10 s.

- «β = 0.8: cada zorro come el doble.»
- «Los conejos llegan a 29 y se desploman a 0.02: casi extinción.»
- Periodo: 14.34 (ciclos más largos).

## Bloque 4 — Mortalidad alta, γ = 1.0 (0:46–0:59)

Mismo diseño, trazado en 10 s.

- «γ = 1.0: los zorros mueren rápido.»
- «Los conejos suben a 18.66 y el ciclo se acelera.»
- Periodo: 6.22 (ciclos más rápidos).

## Bloque 5 — Cierre: la apuesta resuelta (0:59–1:05)

- «Tres ciclos, tres periodos: 10.79 / 14.34 / 6.22.»
- «Más depredación: ciclos más largos. Más mortalidad: ciclos más
  rápidos.»
- Dato contundente: «RK4 conserva V hasta 4.9×10⁻¹⁰ en 60 u.t.: la órbita
  se cierra y el ciclo no se apaga.»
- «Apuesta resuelta: nadie se extingue.»

## Números canónicos (no cambian en v0.2.0)

| Escenario | Equilibrio | Periodo medido | Rango x | Rango y |
|---|---|---|---|---|
| Base (β = 0.4, γ = 0.4) | (4.00, 2.75) | 10.79 | [0.51, 13.68] | [0.92, 6.16] |
| Depredación doble (β = 0.8) | (4.00, 1.38) | 14.34 | [0.02, 29.07] | [0.12, 5.40] |
| Mortalidad alta (γ = 1.0) | (10.00, 2.75) | 6.22 | [4.55, 18.66] | [1.30, 5.00] |

Primer paso RK4 desde (10, 5), dt = 0.01: k1 = (−9.000, 3.000),
k2 = (−9.019, 2.986), k3 = (−9.019, 2.986), k4 = (−9.037, 2.973);
(x1, y1) = (9.910, 5.030). Desfase base: máx conejos t = 10.08,
máx zorros siguiente t = 11.55, desfase ≈1.47 u.t. en cada ciclo.
