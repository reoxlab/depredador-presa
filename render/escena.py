"""Escena Manim vertical 9:16 del modelo depredador-presa (Lotka-Volterra).

Tres escenarios (base, depredacion doble, mortalidad alta): en cada uno se
dibujan a la vez las curvas de poblacion x(t), y(t) y la orbita del retrato
de fase, con un punto que recorre las tres curvas y contadores en vivo.
Las trayectorias se precalculan con el nucleo (RK4, dt = 0.01) y se
muestrean cada 4 puntos para dibujar.

Render: manim render -qh --format=mp4 render/escena.py DepredadorPresa
(las dimensiones 1080x1920 y 30 fps se fijan en config aqui abajo).
"""

from __future__ import annotations

import numpy as np
from manim import *

from depredador_presa.core import (
    CONDICION_INICIAL,
    ESCENARIOS,
    TIEMPO_FINAL,
    equilibrio,
    integrar,
    medir_periodo,
)

config.pixel_width = 1080
config.pixel_height = 1920
config.frame_rate = 30
# El marco de coordenadas debe ser vertical 9:16: los pixeles solos no lo
# cambian (por defecto el marco es 14.22 x 8 apaisado y el contenido sale
# centrado en una banda). Con 8 de alto, el ancho es 8 * 9/16 = 4.5.
config.frame_height = 8
config.frame_width = 4.5

#: Duracion de la animacion de trazado de cada escenario, en segundos.
DURACION_ESCENARIO = 13.0
#: Paso de integracion para el video (mas grueso que el canonico).
#: TIEMPO_FINAL se importa de depredador_presa.core (60.0).
DT_VIDEO = 0.01
#: Cada cuantos puntos de la trayectoria se dibuja un vertice.
DIEZMADO = 4

#: Color de las presas (conejos) y de los depredadores (zorros).
COLOR_PRESA = "#2ca02c"
COLOR_DEPREDADOR = "#d62728"


def curva_desde_puntos(ejes, xs, ys):
    """Construye una curva (VMobject) a partir de puntos en coords de datos.

    Parametros:
        ejes: ejes de Manim sobre los que se proyectan los puntos.
        xs: array con la coordenada x de cada punto (datos).
        ys: array con la coordenada y de cada punto (datos).

    Devuelve:
        Un VMobject con la polilinea que une los puntos dados.
    """
    puntos = np.array([ejes.c2p(x, y) for x, y in zip(xs, ys)])
    return VMobject().set_points_as_corners(puntos)


def etiqueta_escenario(nombre):
    """Construye el titulo de un escenario con sus parametros.

    Parametros:
        nombre: clave del escenario en ESCENARIOS.

    Devuelve:
        Un VGroup con el nombre del escenario y sus parametros en MathTex.
    """
    params, etiqueta = ESCENARIOS[nombre]
    titulo = Text(etiqueta, font_size=20, weight=BOLD)
    valores = MathTex(
        rf"\alpha={params.alfa},\ \beta={params.beta},\ "
        rf"\delta={params.delta},\ \gamma={params.gamma}",
        font_size=20,
    )
    valores.next_to(titulo, DOWN, buff=0.15)
    return VGroup(titulo, valores)


class DepredadorPresa(Scene):
    """Escena principal: ecuaciones, tres escenarios y cierre."""

    def construct(self):
        """Construye la escena completa: portada, tres escenarios y cierre.

        Devuelve:
            None (anima la escena).
        """
        # ---- Portada: titulo y ecuaciones.
        titulo = Text("Conejos y zorros", font_size=24, weight=BOLD)
        subtitulo = Text(
            "El modelo depredador-presa\nde Lotka-Volterra",
            font_size=18,
        )
        ec1 = MathTex(r"\frac{dx}{dt} = \alpha x - \beta x y", font_size=26)
        ec2 = MathTex(r"\frac{dy}{dt} = \delta x y - \gamma y", font_size=26)
        # En una sola linea se salia del marco 9:16 (x en [-2.56, 2.56]);
        # en dos lineas entra con margen dentro de [-2.1, 2.1].
        leyenda = VGroup(
            Text("x = conejos (presas)", font_size=16),
            Text("y = zorros (depredadores)", font_size=16),
        )
        leyenda.arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        titulo.to_edge(UP, buff=0.6)
        subtitulo.next_to(titulo, DOWN, buff=0.35)
        ec1.next_to(subtitulo, DOWN, buff=0.8)
        ec2.next_to(ec1, DOWN, buff=0.35)
        leyenda.next_to(ec2, DOWN, buff=0.8)
        self.play(Write(titulo), run_time=1.0)
        self.play(Write(subtitulo), run_time=1.0)
        self.play(Write(ec1), Write(ec2), run_time=1.5)
        self.play(FadeIn(leyenda), run_time=0.8)
        self.wait(0.7)
        portada = VGroup(titulo, subtitulo, ec1, ec2, leyenda)
        self.play(FadeOut(portada), run_time=0.6)

        # ---- Titulo fijo y ecuaciones pequenas durante los escenarios.
        titulo_fijo = Text("Conejos y zorros", font_size=24, weight=BOLD)
        titulo_fijo.to_edge(UP, buff=0.35)
        ecs = MathTex(
            r"\dot{x}=\alpha x-\beta xy,\quad \dot{y}=\delta xy-\gamma y",
            font_size=20,
        )
        ecs.next_to(titulo_fijo, DOWN, buff=0.15)
        self.play(FadeIn(titulo_fijo), FadeIn(ecs), run_time=0.7)

        resultados = {}
        for nombre, (params, etiqueta) in ESCENARIOS.items():
            resultados[nombre] = self._escenario(nombre, params, etiqueta, titulo_fijo, ecs)

        # ---- Cierre: periodos y equilibrios medidos (no fijos en texto).
        self.play(FadeOut(titulo_fijo), FadeOut(ecs), run_time=0.6)
        cierre_titulo = Text("Tres ciclos, tres periodos", font_size=24, weight=BOLD)
        cierre_titulo.to_edge(UP, buff=0.6)
        t_base, x_base, y_base = resultados["base"]
        t_beta, _, y_beta = resultados["beta_alta"]
        t_gamma, x_gamma, _ = resultados["gamma_alta"]
        lineas = VGroup(
            Text(f"Base: T = {t_base:.2f} (x* = {x_base:.1f}, y* = {y_base:.2f})", font_size=15),
            Text(f"Beta x2: T = {t_beta:.2f} (y* = {y_beta:.2f})", font_size=15),
            Text(f"Gamma alta: T = {t_gamma:.2f} (x* = {x_gamma:.1f})", font_size=15),
            Text("Mas depredacion: ciclos mas largos.", font_size=15),
            Text("Mas mortalidad: ciclos mas rapidos.", font_size=15),
        )
        lineas.arrange(DOWN, buff=0.45, aligned_edge=LEFT)
        lineas.next_to(cierre_titulo, DOWN, buff=0.8)
        self.play(FadeIn(cierre_titulo), run_time=0.7)
        self.play(LaggedStart(*[FadeIn(l) for l in lineas], lag_ratio=0.4), run_time=2.0)
        self.wait(1.5)

    def _escenario(self, nombre, params, etiqueta, titulo_fijo, ecs):
        """Anima un escenario completo: series temporales + retrato de fase.

        Parametros:
            nombre: clave del escenario en ESCENARIOS.
            params: parametros del modelo (Parametros).
            etiqueta: texto descriptivo del escenario.
            titulo_fijo: titulo que permanece visible arriba.
            ecs: ecuaciones pequenas que permanecen visibles arriba.

        Devuelve:
            Una tupla (periodo, x*, y*) con el periodo medido de la
            orbita y el equilibrio del escenario.
        """
        x0, y0 = CONDICION_INICIAL
        t, xs, ys = integrar(x0, y0, TIEMPO_FINAL, DT_VIDEO, params)
        xs_d = xs[::DIEZMADO]
        ys_d = ys[::DIEZMADO]
        t_d = t[::DIEZMADO]

        # Rangos de los ejes, redondeados hacia arriba desde los maximos.
        y_max_ts = float(np.ceil(max(xs.max(), ys.max()) / 5.0) * 5.0)
        x_max_fase = float(np.ceil(xs.max() / 5.0) * 5.0)
        y_max_fase = float(np.ceil(ys.max() / 2.0) * 2.0)
        x_est, y_est = equilibrio(params)

        cabecera = etiqueta_escenario(nombre)
        cabecera.next_to(ecs, DOWN, buff=0.25)

        ejes_ts = Axes(
            x_range=[0, TIEMPO_FINAL, 10],
            y_range=[0, y_max_ts, 5.0],
            x_length=3.5,
            y_length=1.8,
            axis_config={"font_size": 12},
            x_axis_config={"include_numbers": True},
            y_axis_config={"include_numbers": True},
            tips=False,
        )
        ejes_ts.move_to([0.15, 0.95, 0])
        leyenda_ts = VGroup(
            Text("conejos x(t)", font_size=14, color=COLOR_PRESA),
            Text("zorros y(t)", font_size=14, color=COLOR_DEPREDADOR),
        )
        leyenda_ts.arrange(RIGHT, buff=0.4)
        leyenda_ts.next_to(ejes_ts, DOWN, buff=0.12)

        ejes_fase = Axes(
            x_range=[0, x_max_fase, 5.0],
            y_range=[0, y_max_fase, 2.0],
            x_length=3.5,
            y_length=2.0,
            axis_config={"font_size": 12},
            x_axis_config={"include_numbers": True},
            y_axis_config={"include_numbers": True},
            tips=False,
        )
        # 0.2 mas abajo que antes: la etiqueta de fase ya no invade
        # el borde superior de estos ejes.
        ejes_fase.move_to([0.15, -2.2, 0])
        etiqueta_fase = Text("Retrato de fase: la orbita es cerrada", font_size=14)
        etiqueta_fase.next_to(leyenda_ts, DOWN, buff=0.3)
        etiqueta_fase.shift(RIGHT * 0.35)
        etiqueta_x = Text("conejos x", font_size=14)
        etiqueta_x.next_to(ejes_fase, DOWN, buff=0.12)
        punto_eq = Dot(ejes_fase.c2p(x_est, y_est), color=YELLOW, radius=0.07)
        texto_eq = Text(f"equilibrio ({x_est:.2f}, {y_est:.2f})", font_size=13)
        # A la derecha del punto, salvo que el equilibrio caiga en la
        # mitad derecha del retrato (gamma_alta): ahi va a la izquierda
        # para no salirse del marco 9:16.
        lado_eq = LEFT if x_est >= x_max_fase / 2.0 else RIGHT
        texto_eq.next_to(punto_eq, lado_eq, buff=0.15)

        curva_x = curva_desde_puntos(ejes_ts, t_d, xs_d)
        curva_x.set_color(COLOR_PRESA)
        curva_y = curva_desde_puntos(ejes_ts, t_d, ys_d)
        curva_y.set_color(COLOR_DEPREDADOR)
        orbita = curva_desde_puntos(ejes_fase, xs_d, ys_d)
        orbita.set_color(BLUE)

        # Contador en vivo: tiempo y poblaciones segun el avance 0..1.
        seguimiento = ValueTracker(0.0)

        def indice_actual():
            """Devuelve el indice de la trayectoria segun el avance.

            Devuelve:
                El indice entero en t_d/xs_d/ys_d que corresponde al
                valor actual de seguimiento (0..1).
            """
            return min(
                int(seguimiento.get_value() * (len(t_d) - 1)),
                len(t_d) - 1,
            )

        def contador():
            """Construye el texto del contador con los valores actuales.

            Devuelve:
                Un Text con t, conejos y zorros del indice actual,
                anclado abajo del marco.
            """
            i = indice_actual()
            return Text(
                f"t = {t_d[i]:.1f}    conejos = {xs_d[i]:.1f}    "
                f"zorros = {ys_d[i]:.1f}",
                font_size=14,
            ).to_edge(DOWN, buff=0.15)

        texto_contador = always_redraw(contador)
        # Los puntos se colocan por indice temporal (indice_actual),
        # no por longitud de arco: asi coinciden con el contador y
        # con la punta de Create en todo instante.
        punto_x = always_redraw(
            lambda: Dot(
                ejes_ts.c2p(t_d[indice_actual()], xs_d[indice_actual()]),
                color=COLOR_PRESA,
                radius=0.08,
            )
        )
        punto_y = always_redraw(
            lambda: Dot(
                ejes_ts.c2p(t_d[indice_actual()], ys_d[indice_actual()]),
                color=COLOR_DEPREDADOR,
                radius=0.08,
            )
        )
        punto_fase = always_redraw(
            lambda: Dot(
                ejes_fase.c2p(xs_d[indice_actual()], ys_d[indice_actual()]),
                color=BLUE,
                radius=0.08,
            )
        )

        self.play(
            FadeIn(cabecera),
            Create(ejes_ts),
            FadeIn(leyenda_ts),
            Create(ejes_fase),
            FadeIn(etiqueta_fase),
            FadeIn(etiqueta_x),
            FadeIn(punto_eq),
            FadeIn(texto_eq),
            run_time=1.0,
        )
        self.add(texto_contador, punto_x, punto_y, punto_fase)
        self.play(
            AnimationGroup(
                # rate_func lineal tambien en las hijas: el linear del
                # grupo exterior no las sobreescribe (quedaban en smooth
                # y el seguimiento iba por detras del avance real).
                Create(curva_x, rate_func=linear),
                Create(curva_y, rate_func=linear),
                Create(orbita, rate_func=linear),
                seguimiento.animate(rate_func=linear).set_value(1.0),
                lag_ratio=0,
            ),
            run_time=DURACION_ESCENARIO,
            rate_func=linear,
        )
        self.wait(0.7)
        self.play(
            FadeOut(cabecera),
            FadeOut(ejes_ts),
            FadeOut(leyenda_ts),
            FadeOut(ejes_fase),
            FadeOut(etiqueta_fase),
            FadeOut(etiqueta_x),
            FadeOut(punto_eq),
            FadeOut(texto_eq),
            FadeOut(curva_x),
            FadeOut(curva_y),
            FadeOut(orbita),
            FadeOut(texto_contador),
            FadeOut(punto_x),
            FadeOut(punto_y),
            FadeOut(punto_fase),
            run_time=0.6,
        )
        # Periodo medido de la orbita y equilibrio, para el cierre.
        periodos = medir_periodo(t, xs)
        periodo = float(periodos[0]) if len(periodos) else float("nan")
        return periodo, x_est, y_est
