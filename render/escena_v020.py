"""Escena Manim vertical 9:16 del modelo depredador-presa, v0.2.0: el algoritmo.

Portada con apuesta, un bloque dedicado que explica el algoritmo RK4 con
el primer paso calculado en vivo desde (10, 5), los tres escenarios con
la misma geometria de ejes de la v0.1.0 (las graficas mandan: ejes
temporales en [0.15, 0.95] de 3.5x1.8 y retrato de fase en [0.15, -2.2]
de 3.5x2.0, titulo y ecuaciones fijas arriba, contadores abajo) y cierre
con los tres periodos medidos. Todos los numeros salen del nucleo
(RK4, dt = 0.01): nada fijado a mano en el texto.

Render: PYTHONPATH=src manim render -qh --format=mp4 render/escena_v020.py DepredadorPresaV020
(las dimensiones 1080x1920 y 30 fps se fijan en config aqui abajo).
"""

from __future__ import annotations

import numpy as np
from manim import *

from depredador_presa.core import (
    CONDICION_INICIAL,
    ESCENARIOS,
    TIEMPO_FINAL,
    cantidad_conservada,
    derivadas,
    equilibrio,
    integrar,
    integrar_euler,
    medir_periodo,
    picos_desfase,
    rk4_paso,
)

config.pixel_width = 1080
config.pixel_height = 1920
config.frame_rate = 30
# El marco de coordenadas debe ser vertical 9:16: los pixeles solos no lo
# cambian (por defecto el marco es 14.22 x 8 apaisado y el contenido sale
# centrado en una banda). Con 8 de alto, el ancho es 8 * 9/16 = 4.5.
config.frame_height = 8
config.frame_width = 4.5

#: Paso de integracion para el video (igual que en la v0.1.0).
DT_VIDEO = 0.01
#: Cada cuantos puntos de la trayectoria se dibuja un vertice.
DIEZMADO = 4
#: Duracion del trazado de cada escenario, en segundos.
DURACION_BASE = 11.0
DURACION_BETA = 10.0
DURACION_GAMMA = 10.0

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


def primer_paso_rk4(params, dt):
    """Calcula el primer paso RK4 desde la condicion inicial, en vivo.

    Evalua las cuatro pendientes k1..k4 con ``derivadas`` en los puntos
    que pide el metodo, las promedia con pesos 1-2-2-1 y avanza un paso
    con ``rk4_paso``. Es el paso que el video muestra numero a numero.

    Parametros:
        params: parametros del modelo (Parametros).
        dt: tamano del paso, en unidades de tiempo.

    Devuelve:
        Un diccionario con las claves "k1", "k2", "k3", "k4" (tuplas
        (kx, ky)), "promedio" (tupla (kx, ky) del promedio ponderado)
        y "estado" (tupla (x1, y1) tras el paso).
    """
    x0, y0 = CONDICION_INICIAL
    k1 = derivadas(x0, y0, params)
    k2 = derivadas(x0 + 0.5 * dt * k1[0], y0 + 0.5 * dt * k1[1], params)
    k3 = derivadas(x0 + 0.5 * dt * k2[0], y0 + 0.5 * dt * k2[1], params)
    k4 = derivadas(x0 + dt * k3[0], y0 + dt * k3[1], params)
    promedio = (
        (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0]) / 6.0,
        (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1]) / 6.0,
    )
    estado = rk4_paso(x0, y0, dt, params)
    return {
        "k1": k1,
        "k2": k2,
        "k3": k3,
        "k4": k4,
        "promedio": promedio,
        "estado": estado,
    }


def deriva_v_euler_vs_rk4(params, dt, tiempo_final):
    """Mide la deriva maxima de V con Euler y con RK4, en vivo.

    Integra con ambos metodos (mismo dt, mismo tiempo) y calcula la
    maxima desviacion de la cantidad conservada V respecto a su valor
    inicial en cada trayectoria. Es el contraste del video: Euler se
    va ~0.13 y RK4 se queda en ~5e-10.

    Parametros:
        params: parametros del modelo (Parametros).
        dt: paso de integracion, en unidades de tiempo.
        tiempo_final: tiempo final de ambas integraciones.

    Devuelve:
        Una tupla (deriva_euler, deriva_rk4) con las derivas maximas
        de V de cada metodo.
    """
    x0, y0 = CONDICION_INICIAL
    _, xs_e, ys_e = integrar_euler(x0, y0, tiempo_final, dt, params)
    v_euler = cantidad_conservada(xs_e, ys_e, params)
    deriva_euler = float(np.max(np.abs(v_euler - v_euler[0])))
    _, xs_r, ys_r = integrar(x0, y0, tiempo_final, dt, params)
    v_rk4 = cantidad_conservada(xs_r, ys_r, params)
    deriva_rk4 = float(np.max(np.abs(v_rk4 - v_rk4[0])))
    return deriva_euler, deriva_rk4


def partes_cientificas(valor):
    """Descompone un numero pequeno en mantisa y exponente para MathTex.

    Parametros:
        valor: numero positivo en notacion cientifica (p. ej. 4.9e-10).

    Devuelve:
        Una tupla (mantisa, exponente) de cadenas: la mantisa con un
        decimal ("4.9") y el exponente con signo ("-10").
    """
    texto = f"{valor:.1e}"
    mantisa, exponente = texto.split("e")
    return mantisa, exponente


class DepredadorPresaV020(Scene):
    """Escena v0.2.0: portada con apuesta, RK4 en vivo, 3 escenarios y cierre."""

    def construct(self):
        """Construye la escena completa con todos los numeros en vivo.

        Calcula primero el primer paso RK4, las derivas de V y los
        periodos de los tres escenarios, y despues anima portada,
        bloque RK4, escenarios y cierre.

        Devuelve:
            None (anima la escena).
        """
        from depredador_presa.core import PARAMETROS_BASE

        # ---- Numeros en vivo (nada fijado a mano en el texto).
        paso = primer_paso_rk4(PARAMETROS_BASE, DT_VIDEO)
        deriva_euler, deriva_rk4 = deriva_v_euler_vs_rk4(
            PARAMETROS_BASE, DT_VIDEO, TIEMPO_FINAL
        )
        mantisa_rk4, exponente_rk4 = partes_cientificas(deriva_rk4)
        periodos = {}
        for nombre, (params, _) in ESCENARIOS.items():
            x0, y0 = CONDICION_INICIAL
            t, xs, _ = integrar(x0, y0, TIEMPO_FINAL, DT_VIDEO, params)
            medidos = medir_periodo(t, xs)
            periodos[nombre] = float(medidos[0]) if len(medidos) else float("nan")

        self._portada()
        self._bloque_rk4(paso, deriva_euler, mantisa_rk4, exponente_rk4)

        # ---- Titulo fijo y ecuaciones pequenas durante los escenarios.
        titulo_fijo = Text("Conejos y zorros", font_size=24, weight=BOLD)
        titulo_fijo.to_edge(UP, buff=0.35)
        ecs = MathTex(
            r"\dot{x}=\alpha x-\beta xy,\quad \dot{y}=\delta xy-\gamma y",
            font_size=20,
        )
        ecs.next_to(titulo_fijo, DOWN, buff=0.15)
        self.play(FadeIn(titulo_fijo), FadeIn(ecs), run_time=0.7)

        for nombre, (params, etiqueta) in ESCENARIOS.items():
            duracion = {
                "base": DURACION_BASE,
                "beta_alta": DURACION_BETA,
                "gamma_alta": DURACION_GAMMA,
            }[nombre]
            self._escenario(
                nombre, params, etiqueta, titulo_fijo, ecs, duracion, periodos[nombre]
            )

        # ---- Cierre: los tres periodos y la apuesta resuelta.
        self.play(FadeOut(titulo_fijo), FadeOut(ecs), run_time=0.6)
        cierre_titulo = Text("Tres ciclos, tres periodos", font_size=24, weight=BOLD)
        cierre_titulo.to_edge(UP, buff=0.6)
        lineas = VGroup(
            Text(f"Base: T = {periodos['base']:.2f}", font_size=15),
            Text(
                f"Depredación doble (β = 0.8): T = {periodos['beta_alta']:.2f}",
                font_size=15,
            ),
            Text(
                f"Mortalidad alta (γ = 1.0): T = {periodos['gamma_alta']:.2f}",
                font_size=15,
            ),
            Text("Más depredación: ciclos más largos.", font_size=15),
            Text("Más mortalidad: ciclos más rápidos.", font_size=15),
            MathTex(
                rf"\text{{RK4 conserva }} V \text{{ hasta }} "
                rf"{mantisa_rk4}\times 10^{{{exponente_rk4}}}",
                font_size=18,
            ),
            Text("en 60 u.t.: la órbita se cierra", font_size=15),
            Text("y el ciclo no se apaga.", font_size=15),
            Text("Apuesta resuelta: nadie se extingue.", font_size=16, weight=BOLD),
        )
        lineas.arrange(DOWN, buff=0.3, aligned_edge=LEFT)
        lineas.next_to(cierre_titulo, DOWN, buff=0.8)
        self.play(FadeIn(cierre_titulo), run_time=0.7)
        self.play(LaggedStart(*[FadeIn(l) for l in lineas], lag_ratio=0.35), run_time=2.2)
        self.wait(1.5)

    def _portada(self):
        """Anima la portada: titulo, pregunta, apuesta y ecuaciones.

        Devuelve:
            None (anima la escena).
        """
        titulo = Text("Conejos y zorros", font_size=24, weight=BOLD)
        titulo.to_edge(UP, buff=0.6)
        pregunta = VGroup(
            Text("¿Los zorros se comen", font_size=17),
            Text("a TODOS los conejos", font_size=17),
            Text("o el ciclo no se apaga nunca?", font_size=17),
        )
        pregunta.arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        pregunta.next_to(titulo, DOWN, buff=0.35)
        apuesta = VGroup(
            Text("Apuesta antes de verlo:", font_size=17),
            Text("¿extinción o ciclo sin fin?", font_size=17),
        )
        apuesta.arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        apuesta.next_to(pregunta, DOWN, buff=0.5)
        ec1 = MathTex(r"\frac{dx}{dt} = \alpha x - \beta x y", font_size=26)
        ec2 = MathTex(r"\frac{dy}{dt} = \delta x y - \gamma y", font_size=26)
        # En una sola linea se salia del marco 9:16 (x en [-2.56, 2.56]);
        # en dos lineas entra con margen dentro de [-2.1, 2.1].
        ec1.next_to(apuesta, DOWN, buff=0.7)
        ec2.next_to(ec1, DOWN, buff=0.35)
        leyenda = VGroup(
            Text("x = conejos (presas)", font_size=16),
            Text("y = zorros (depredadores)", font_size=16),
        )
        leyenda.arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        leyenda.next_to(ec2, DOWN, buff=0.7)
        self.play(Write(titulo), run_time=0.8)
        self.play(FadeIn(pregunta), run_time=0.8)
        self.play(FadeIn(apuesta), run_time=0.8)
        self.play(Write(ec1), Write(ec2), run_time=1.2)
        self.play(FadeIn(leyenda), run_time=0.6)
        self.wait(0.6)
        portada = VGroup(titulo, pregunta, apuesta, ec1, ec2, leyenda)
        self.play(FadeOut(portada), run_time=0.5)

    def _bloque_rk4(self, paso, deriva_euler, mantisa_rk4, exponente_rk4):
        """Anima el bloque dedicado al algoritmo RK4 (sin graficas).

        Muestra la formula con pesos 1-2-2-1, el primer paso desde
        (10, 5) con sus cuatro pendientes, el mecanismo (nacen mas
        zorros de los que mueren) y el contraste Euler vs RK4 en la
        conservacion de V. Todos los numeros llegan calculados.

        Parametros:
            paso: diccionario de ``primer_paso_rk4`` con k1..k4, el
                promedio y el estado tras el primer paso.
            deriva_euler: deriva maxima de V con Euler (dt = 0.01,
                60 u.t.), numero.
            mantisa_rk4: mantisa de la deriva maxima de V con RK4,
                cadena con un decimal (p. ej. "4.9").
            exponente_rk4: exponente de esa deriva, cadena con signo
                (p. ej. "-10").

        Devuelve:
            None (anima la escena).
        """
        x0, y0 = CONDICION_INICIAL
        titulo = Text("El algoritmo: un paso RK4", font_size=23, weight=BOLD)
        titulo.to_edge(UP, buff=0.45)
        subtitulo = VGroup(
            Text("El ordenador no resuelve las ecuaciones:", font_size=15),
            Text("da pasitos de dt = 0.01", font_size=15),
        )
        subtitulo.arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        subtitulo.next_to(titulo, DOWN, buff=0.25)
        formula = VGroup(
            MathTex(
                r"x \leftarrow x + \frac{dt}{6}\,(k_1 + 2k_2 + 2k_3 + k_4)",
                font_size=20,
            ),
            MathTex(
                r"y \leftarrow y + \frac{dt}{6}\,(k_1 + 2k_2 + 2k_3 + k_4)",
                font_size=20,
            ),
        )
        formula.arrange(DOWN, buff=0.15, aligned_edge=LEFT)
        formula.next_to(subtitulo, DOWN, buff=0.3)

        def linea_k(nombre_k, valores):
            """Construye una linea MathTex "k = (kx, ky)" del paso.

            Parametros:
                nombre_k: subindice de la pendiente ("1", "2", ...).
                valores: tupla (kx, ky) con la pendiente calculada.

            Devuelve:
                Un MathTex con la pendiente formateada a 2 decimales.
            """
            return MathTex(
                rf"k_{nombre_k} = ({valores[0]:+.2f},\ {valores[1]:+.2f})",
                font_size=18,
            )

        rejilla_k = VGroup(
            VGroup(linea_k("1", paso["k1"]), linea_k("2", paso["k2"])).arrange(
                RIGHT, buff=0.5, aligned_edge=UP
            ),
            VGroup(linea_k("3", paso["k3"]), linea_k("4", paso["k4"])).arrange(
                RIGHT, buff=0.5, aligned_edge=UP
            ),
        )
        rejilla_k.arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        rejilla_k.next_to(formula, DOWN, buff=0.3)
        promedio = MathTex(
            rf"\bar{{k}} = ({paso['promedio'][0]:+.2f},\ "
            rf"{paso['promedio'][1]:+.2f})"
            rf"\quad \Rightarrow \quad (x_1,\ y_1) = "
            rf"({paso['estado'][0]:.2f},\ {paso['estado'][1]:.2f})",
            font_size=18,
        )
        promedio.next_to(rejilla_k, DOWN, buff=0.2)
        # Mecanismo calculado en vivo (nada fijado a mano): las
        # derivadas en (x0, y0) y sus dos terminos, nacen delta*x0*y0
        # zorros por conversion y mueren gamma*y0 por mortalidad.
        # El signo usa el menos tipografico (−) para que el texto en
        # pantalla sea identico al de antes.
        from depredador_presa.core import PARAMETROS_BASE

        dx0, dy0 = derivadas(x0, y0, PARAMETROS_BASE)
        nacen = PARAMETROS_BASE.delta * x0 * y0
        mueren = PARAMETROS_BASE.gamma * y0
        signo_dx = "\u2212" if dx0 < 0 else "+"
        signo_dy = "\u2212" if dy0 < 0 else "+"
        mecanismo = VGroup(
            Text(f"Con {x0:.0f} conejos y {y0:.0f} zorros:", font_size=16),
            Text(f"los conejos caen (dx/dt = {signo_dx}{abs(dx0):.0f}),", font_size=16),
            Text(f"los zorros crecen (dy/dt = {signo_dy}{abs(dy0):.0f}):", font_size=16),
            Text(f"nacen {nacen:.0f} zorros (δxy = {nacen:.0f}),", font_size=16),
            Text(f"solo mueren {mueren:.0f} (γy = {mueren:.0f}).", font_size=16),
        )
        mecanismo.arrange(DOWN, buff=0.12, aligned_edge=LEFT)
        mecanismo.next_to(promedio, DOWN, buff=0.3)
        contraste = VGroup(
            MathTex(
                rf"\text{{Euler (1 pendiente): }} \Delta V = {deriva_euler:.2f}"
                rf"\text{{ en 60 u.t.}}",
                font_size=17,
            ),
            MathTex(
                rf"\text{{RK4 (4 pendientes): }} \Delta V = "
                rf"{mantisa_rk4}\times 10^{{{exponente_rk4}}}",
                font_size=17,
            ),
            Text("La órbita se cierra: el ciclo no se apaga.", font_size=15),
        )
        contraste.arrange(DOWN, buff=0.2, aligned_edge=LEFT)
        contraste.next_to(mecanismo, DOWN, buff=0.3)

        self.play(FadeIn(titulo), FadeIn(subtitulo), run_time=1.0)
        self.wait(0.4)
        self.play(Write(formula), run_time=1.4)
        self.wait(0.4)
        self.play(FadeIn(rejilla_k), FadeIn(promedio), run_time=1.6)
        self.wait(1.0)
        self.play(FadeIn(mecanismo), run_time=1.0)
        self.wait(0.5)
        self.play(FadeIn(contraste), run_time=1.0)
        self.wait(1.0)
        bloque = VGroup(titulo, subtitulo, formula, rejilla_k, promedio, mecanismo, contraste)
        self.play(FadeOut(bloque), run_time=0.6)

    def _escenario(self, nombre, params, etiqueta, titulo_fijo, ecs, duracion, periodo):
        """Anima un escenario completo: series temporales + retrato de fase.

        Copia la geometria exacta de la v0.1.0 (ejes temporales en
        [0.15, 0.95] de 3.5x1.8, retrato de fase en [0.15, -2.2] de
        3.5x2.0, titulo y ecuaciones fijas arriba, contadores abajo).
        Al terminar el trazado muestra una linea corta con los datos
        del escenario; en el base, ademas, los marcadores de desfase
        sobre la grafica temporal.

        Parametros:
            nombre: clave del escenario en ESCENARIOS.
            params: parametros del modelo (Parametros).
            etiqueta: texto descriptivo del escenario.
            titulo_fijo: titulo que permanece visible arriba.
            ecs: ecuaciones pequenas que permanecen visibles arriba.
            duracion: duracion del trazado, en segundos.
            periodo: periodo medido de la orbita, en unidades de tiempo.

        Devuelve:
            None (anima la escena).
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
        ejes_fase.move_to([0.15, -2.2, 0])
        etiqueta_fase = Text("Retrato de fase: la orbita es cerrada", font_size=14)
        etiqueta_fase.next_to(leyenda_ts, DOWN, buff=0.3)
        etiqueta_fase.shift(RIGHT * 0.35)
        punto_eq = Dot(ejes_fase.c2p(x_est, y_est), color=YELLOW, radius=0.07)
        # A la derecha del punto, salvo que el equilibrio caiga en la
        # mitad derecha del retrato (gamma_alta): ahi la etiqueta a la
        # izquierda se sale del retrato y la orbita la atraviesa; va
        # encima del punto, acortada a las coordenadas (dentro del
        # hueco de la orbita: rama superior a 0.81 u. por encima).
        if x_est >= x_max_fase / 2.0:
            texto_eq = Text(f"({x_est:.2f}, {y_est:.2f})", font_size=13)
            texto_eq.next_to(punto_eq, UP, buff=0.15)
        else:
            texto_eq = Text(f"equilibrio ({x_est:.2f}, {y_est:.2f})", font_size=13)
            texto_eq.next_to(punto_eq, RIGHT, buff=0.15)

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
            run_time=duracion,
            rate_func=linear,
        )
        self.wait(0.5)

        # ---- Datos del escenario al terminar el trazado (en vivo).
        extras = []
        if nombre == "base":
            t_mx, x_max, t_my, y_max, desfase = picos_desfase(t, xs, ys)
            linea_x = DashedLine(
                ejes_ts.c2p(t_mx, 0),
                ejes_ts.c2p(t_mx, x_max),
                color=COLOR_PRESA,
                dash_length=0.08,
            )
            linea_y = DashedLine(
                ejes_ts.c2p(t_my, 0),
                ejes_ts.c2p(t_my, y_max),
                color=COLOR_DEPREDADOR,
                dash_length=0.08,
            )
            punto_mx = Dot(ejes_ts.c2p(t_mx, x_max), color=COLOR_PRESA, radius=0.07)
            punto_my = Dot(ejes_ts.c2p(t_my, y_max), color=COLOR_DEPREDADOR, radius=0.07)
            # Etiquetas junto a los picos, por encima de ellos (ahi no
            # pasa ninguna curva: la de conejos toca su maximo en el
            # punto y la de zorros desciende desde el suyo). La de
            # conejos lleva su instante; la de zorros NO puede: con
            # "(t = ...)" la atravesaban la linea verde discontinua
            # (t = 10.08) y los flancos del segundo pico verde, y no
            # cabe entre ambos (0.47 u. libres para 1.21 u. de texto).
            # Los dos instantes se recogen en el pie (ver abajo).
            # Sin el shift a la izquierda en mx: con el, el "13.68"
            # lo atravesaba el tick del 15.0 del eje Y temporal.
            etiqueta_mx = Text(
                f"{x_max:.2f} (t = {t_mx:.2f})", font_size=13, color=COLOR_PRESA
            )
            etiqueta_mx.next_to(punto_mx, UP, buff=0.05)
            etiqueta_my = Text(f"{y_max:.2f}", font_size=13, color=COLOR_DEPREDADOR)
            etiqueta_my.next_to(punto_my, UP, buff=0.05)
            etiqueta_my.shift(RIGHT * 0.3)
            extras += [linea_x, linea_y, punto_mx, punto_my, etiqueta_mx, etiqueta_my]
            texto_datos = Text(
                f"Zorros tras conejos: {desfase:.2f} u.t. "
                f"({t_mx:.2f} → {t_my:.2f})",
                font_size=12,
            )
        elif nombre == "beta_alta":
            texto_datos = Text(
                f"Conejos de {xs.max():.2f} a {xs.min():.2f} · "
                f"T = {periodo:.2f}",
                font_size=12,
            )
        else:
            texto_datos = Text(
                f"Conejos a {xs.max():.2f} · T = {periodo:.2f}",
                font_size=12,
            )
        # Debajo de la etiqueta de fase, con el borde izquierdo
        # anclado a la linea del eje Y de los ejes de fase (respiro
        # 0.1): centrado, el texto es mas ancho que los ejes y su
        # primera letra choca con el eje. No vale align_to con
        # ejes_fase: su caja incluye los numeros del eje Y y dejaria
        # el texto a la izquierda de la linea, cruzandola.
        texto_datos.next_to(etiqueta_fase, DOWN, buff=0.12)
        borde_eje_y = ejes_fase.c2p(0, 0)[0] + 0.1
        texto_datos.shift(RIGHT * (borde_eje_y - texto_datos.get_left()[0]))
        extras.append(texto_datos)
        self.play(*[FadeIn(e) for e in extras], run_time=1.0)
        self.wait(1.2)
        self.play(
            FadeOut(cabecera),
            FadeOut(ejes_ts),
            FadeOut(leyenda_ts),
            FadeOut(ejes_fase),
            FadeOut(etiqueta_fase),
            FadeOut(punto_eq),
            FadeOut(texto_eq),
            FadeOut(curva_x),
            FadeOut(curva_y),
            FadeOut(orbita),
            FadeOut(texto_contador),
            FadeOut(punto_x),
            FadeOut(punto_y),
            FadeOut(punto_fase),
            *[FadeOut(e) for e in extras],
            run_time=0.6,
        )
