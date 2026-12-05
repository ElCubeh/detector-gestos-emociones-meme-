from collections import deque
from dataclasses import dataclass, field
import math
import os
import time
import cv2
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision
import requests

from config import CATALOGO, GESTOS_MANO, MODELO_GESTOS, URL_MODELO_GESTOS


@dataclass
class ResultadoManos:
    clave_prioritaria: str | None = None
    gesto_clave: str | None = None
    texto_gesto: str = ""
    mov_visible: str = ""
    color_banner: tuple = (0, 235, 255)
    activo_nerd: bool = False
    activo_shush: bool = False
    activo_67: bool = False
    manos_dibujables: list = field(default_factory=list)
    manos_censuradas: list = field(default_factory=list)
    manos_ordenadas: list = field(default_factory=list)
    corazones: list = field(default_factory=list)
    estela_indice: list = field(default_factory=list)


def asegurar_modelo_gestos():
    if os.path.exists(MODELO_GESTOS):
        return MODELO_GESTOS

    print("Descargando modelo de manos y gestos de MediaPipe (solo la primera vez)...")
    resp = requests.get(URL_MODELO_GESTOS, timeout=30)
    resp.raise_for_status()
    with open(MODELO_GESTOS, "wb") as f:
        f.write(resp.content)
    print("Modelo de manos descargado correctamente.")
    return MODELO_GESTOS


def distancia_2d(p1, p2):
    return math.hypot(p1.x - p2.x, p1.y - p2.y)


def es_indice_levantado(lms):
    indice_arriba = (
        lms[8].y < lms[6].y < lms[5].y
        and distancia_2d(lms[8], lms[0]) > distancia_2d(lms[6], lms[0]) * 1.15
    )
    if not indice_arriba:
        return False

    doblados = sum(
        1 for tip, pip in ((12, 10), (16, 14), (20, 18))
        if lms[tip].y > lms[pip].y - 0.02
        or distancia_2d(lms[tip], lms[0]) < distancia_2d(lms[pip], lms[0]) * 1.12
    )
    return doblados >= 2


def es_dedo_corazon(lms):
    d_medio_tip = distancia_2d(lms[12], lms[0])
    d_medio_pip = distancia_2d(lms[10], lms[0])
    if not (lms[12].y < lms[10].y < lms[9].y and d_medio_tip > d_medio_pip * 1.22):
        return False

    for tip, pip in ((8, 6), (16, 14), (20, 18)):
        d_tip = distancia_2d(lms[tip], lms[0])
        d_pip = distancia_2d(lms[pip], lms[0])
        doblado = (lms[tip].y > lms[pip].y - 0.015) or (d_tip < d_pip * 1.12)
        if not doblado or d_medio_tip < d_tip * 1.25:
            return False
    return True


def es_gesto_rock(lms):
    indice_arriba = (
        lms[8].y < lms[6].y < lms[5].y
        and distancia_2d(lms[8], lms[0]) > distancia_2d(lms[6], lms[0]) * 1.15
    )
    menique_arriba = (
        lms[20].y < lms[18].y < lms[17].y
        and distancia_2d(lms[20], lms[0]) > distancia_2d(lms[18], lms[0]) * 1.12
    )
    if not (indice_arriba and menique_arriba):
        return False

    for tip, pip in ((12, 10), (16, 14)):
        doblado = (
            lms[tip].y > lms[pip].y - 0.015
            or distancia_2d(lms[tip], lms[0]) < distancia_2d(lms[pip], lms[0]) * 1.12
        )
        if not doblado:
            return False
    return True


def es_corazon_coreano(lms):
    escala = distancia_2d(lms[0], lms[9])
    if escala < 1e-5:
        return False

    for tip, pip in ((12, 10), (16, 14), (20, 18)):
        doblado = (
            lms[tip].y > lms[pip].y - 0.015
            or distancia_2d(lms[tip], lms[0]) < distancia_2d(lms[pip], lms[0]) * 1.15
        )
        if not doblado:
            return False

    dist_puntas = min(distancia_2d(lms[4], lms[8]), distancia_2d(lms[4], lms[7]))
    if dist_puntas > escala * 0.42:
        return False

    return (
        distancia_2d(lms[8], lms[0]) > escala * 1.05
        and lms[8].y < lms[5].y - 0.015
        and lms[4].y < lms[5].y
        and lms[8].y < lms[12].y
        and lms[4].y < lms[12].y
    )


def es_gesto_perfect(lms):
    escala = distancia_2d(lms[0], lms[9])
    if escala < 1e-5 or distancia_2d(lms[4], lms[8]) > escala * 0.36:
        return False

    for tip, pip in ((12, 10), (16, 14), (20, 18)):
        estirado = (
            distancia_2d(lms[tip], lms[0]) > distancia_2d(lms[pip], lms[0]) * 1.15
            and lms[tip].y < lms[pip].y + 0.02
        )
        if not estirado:
            return False

    return distancia_2d(lms[12], lms[4]) >= escala * 0.45


def es_indice_en_gafas(lms, caja_cara, ancho, alto):
    x, y, w, h = caja_cara
    px = lms[8].x * ancho
    py = lms[8].y * alto
    return abs(px - (x + w * 0.50)) <= w * 0.30 and abs(py - (y + h * 0.35)) <= h * 0.18


def es_indice_en_boca(lms, caja_cara, ancho, alto):
    if not es_indice_levantado(lms):
        return False

    x, y, w, h = caja_cara
    boca_x, boca_y = x + w * 0.50, y + h * 0.75
    for idx in (8, 7):
        px, py = lms[idx].x * ancho, lms[idx].y * alto
        if abs(px - boca_x) <= w * 0.28 and abs(py - boca_y) <= h * 0.19:
            return True
    return False


def detectar_gesto_nerd(manos, caja_cara, ancho, alto):
    if len(manos) != 2 or not caja_cara:
        return False

    for i, j in ((0, 1), (1, 0)):
        if (
            es_indice_en_gafas(manos[i], caja_cara, ancho, alto)
            and es_indice_levantado(manos[j])
            and not es_indice_en_gafas(manos[j], caja_cara, ancho, alto)
        ):
            return True
    return False


def contar_oscilaciones(valores, umbral=0.045):
    cambios = 0
    direccion = 0
    extremo = valores[0]

    for v in valores[1:]:
        if direccion == 0:
            if v - extremo >= umbral:
                direccion, extremo = 1, v
            elif extremo - v >= umbral:
                direccion, extremo = -1, v
        elif direccion == 1:
            if v > extremo:
                extremo = v
            elif extremo - v >= umbral:
                direccion, extremo = -1, v
                cambios += 1
        elif direccion == -1:
            if v < extremo:
                extremo = v
            elif v - extremo >= umbral:
                direccion, extremo = 1, v
                cambios += 1
    return cambios


def detectar_gesto_67(historial_67, ahora):
    recientes = [p for p in historial_67 if ahora - p[0] <= 1.2]
    if len(recientes) < 8:
        return False

    ys_izq = [p[1] for p in recientes]
    ys_der = [p[2] for p in recientes]
    rango_izq = max(ys_izq) - min(ys_izq)
    rango_der = max(ys_der) - min(ys_der)
    if rango_izq < 0.05 or rango_der < 0.05:
        return False

    diffs = [yi - yd for yi, yd in zip(ys_izq, ys_der)]
    rango_diff = max(diffs) - min(diffs)
    if rango_diff < 0.09 or rango_diff < max(rango_izq, rango_der) * 1.15:
        return False

    return contar_oscilaciones(diffs, umbral=0.045) >= 2


def detectar_movimiento(historial_palma, ahora):
    recientes = [p for p in historial_palma if ahora - p[0] <= 0.45]
    if len(recientes) < 5:
        return ""

    pasos_x = [
        recientes[i][1] - recientes[i - 1][1]
        for i in range(1, len(recientes))
        if abs(recientes[i][1] - recientes[i - 1][1]) > 0.015
    ]
    cambios_dir = sum(
        1 for i in range(1, len(pasos_x))
        if (pasos_x[i] > 0) != (pasos_x[i - 1] > 0)
    )
    if cambios_dir >= 2 and sum(abs(p) for p in pasos_x) > 0.16:
        return "Saludando"

    dx = recientes[-1][1] - recientes[0][1]
    dy = recientes[-1][2] - recientes[0][2]
    if abs(dx) > 0.16 and abs(dx) > abs(dy) * 1.4:
        return "Mov. Derecha" if dx > 0 else "Mov. Izquierda"
    if abs(dy) > 0.16 and abs(dy) > abs(dx) * 1.4:
        return "Mov. Abajo" if dy > 0 else "Mov. Arriba"
    return ""


class AnalizadorManos:
    """Gestiona MediaPipe, el seguimiento de movimiento y todos los gestos de manos."""

    def __init__(self):
        ruta_modelo = asegurar_modelo_gestos()
        opciones = vision.GestureRecognizerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=ruta_modelo),
            running_mode=vision.RunningMode.VIDEO,
            num_hands=2,
            min_hand_detection_confidence=0.5,
            min_hand_presence_confidence=0.5,
            min_tracking_confidence=0.5,
        )
        self._recognizer = vision.GestureRecognizer.create_from_options(opciones)

        self._historial_palma = deque(maxlen=15)
        self._historial_67 = deque(maxlen=40)
        self._estela_indice = deque(maxlen=16)

        self._ultimo_movimiento = ""
        self._t_ultimo_movimiento = 0.0
        self._t_ultimo_67 = 0.0
        self._t_ultimo_nerd = 0.0
        self._t_ultimo_shush = 0.0
        self._t_ultima_peineta = 0.0
        self._ultimo_ts = 0

    def cerrar(self):
        self._recognizer.close()

    def procesar(self, frame_bgr, caja_cara, ahora) -> ResultadoManos:
        alto, ancho = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        ts_actual = max(int(time.monotonic() * 1000), self._ultimo_ts + 1)
        self._ultimo_ts = ts_actual

        res_mp = self._recognizer.recognize_for_video(mp_img, ts_actual)
        salida = ResultadoManos()

        if res_mp.hand_landmarks:
            for i, hand_lms in enumerate(res_mp.hand_landmarks):
                if es_dedo_corazon(hand_lms):
                    self._t_ultima_peineta = ahora
                    salida.manos_censuradas.append(hand_lms)
                    continue

                if caja_cara and es_indice_en_boca(hand_lms, caja_cara, ancho, alto):
                    self._t_ultimo_shush = ahora

                etiqueta = ""
                if es_gesto_perfect(hand_lms):
                    etiqueta = CATALOGO["perfect"]["nombre"]
                    if salida.gesto_clave is None:
                        salida.gesto_clave, salida.texto_gesto = "perfect", etiqueta
                elif es_corazon_coreano(hand_lms):
                    etiqueta = CATALOGO["amor"]["nombre"]
                    hx = int(((hand_lms[4].x + hand_lms[8].x) / 2) * ancho)
                    hy = max(int(min(hand_lms[4].y, hand_lms[8].y) * alto) - 24, 25)
                    salida.corazones.append((hx, hy))
                    if salida.gesto_clave is None:
                        salida.gesto_clave, salida.texto_gesto = "amor", etiqueta
                elif es_gesto_rock(hand_lms):
                    etiqueta = CATALOGO["rock"]["nombre"]
                    if salida.gesto_clave is None:
                        salida.gesto_clave, salida.texto_gesto = "rock", etiqueta
                elif i < len(res_mp.gestures) and res_mp.gestures[i]:
                    cat = res_mp.gestures[i][0]
                    if cat.category_name in GESTOS_MANO and cat.score > 0.55:
                        datos_g = GESTOS_MANO[cat.category_name]
                        etiqueta = datos_g["nombre"]
                        if salida.gesto_clave is None:
                            salida.gesto_clave, salida.texto_gesto = datos_g["clave"], etiqueta

                salida.manos_dibujables.append((hand_lms, etiqueta))

                if i == 0:
                    palma = hand_lms[9]
                    self._historial_palma.append((ahora, palma.x, palma.y))
                    self._estela_indice.append((int(hand_lms[8].x * ancho), int(hand_lms[8].y * alto)))

                    mov = detectar_movimiento(self._historial_palma, ahora)
                    if mov:
                        self._ultimo_movimiento = mov
                        self._t_ultimo_movimiento = ahora

            if len(res_mp.hand_landmarks) == 2 and not salida.manos_censuradas:
                if detectar_gesto_nerd(res_mp.hand_landmarks, caja_cara, ancho, alto):
                    self._t_ultimo_nerd = ahora

                salida.manos_ordenadas = sorted(res_mp.hand_landmarks, key=lambda lms: lms[9].x)
                self._historial_67.append(
                    (ahora, salida.manos_ordenadas[0][9].y, salida.manos_ordenadas[1][9].y)
                )
                if detectar_gesto_67(self._historial_67, ahora):
                    self._t_ultimo_67 = ahora
        else:
            self._historial_palma.clear()
            self._estela_indice.clear()

        salida.estela_indice = list(self._estela_indice)

        # Prioridad de estados especiales activos
        activo_peineta = (ahora - self._t_ultima_peineta) < 1.2
        activo_nerd = (not activo_peineta) and (ahora - self._t_ultimo_nerd) < 1.5
        activo_shush = (not activo_peineta and not activo_nerd) and (ahora - self._t_ultimo_shush) < 1.2
        activo_67 = (
            not activo_peineta and not activo_nerd and not activo_shush
            and (ahora - self._t_ultimo_67) < 1.8
        )

        salida.activo_nerd = activo_nerd
        salida.activo_shush = activo_shush
        salida.activo_67 = activo_67

        if activo_peineta:
            salida.clave_prioritaria = "peineta"
            salida.mov_visible = "CENSURADO"
            salida.color_banner = (45, 45, 255)
        elif activo_nerd:
            salida.clave_prioritaria = "nerd"
            salida.mov_visible = "ERM, ACTUALLY..."
            salida.color_banner = (255, 200, 40)
        elif activo_shush:
            salida.clave_prioritaria = "shush"
            salida.mov_visible = "SHHH... CALLA"
            salida.color_banner = (255, 160, 90)
        elif activo_67:
            salida.clave_prioritaria = "67"
            salida.mov_visible = "6 - 7!"
            salida.color_banner = (0, 180, 255)
        elif (ahora - self._t_ultimo_movimiento) < 1.0:
            salida.mov_visible = self._ultimo_movimiento
            salida.color_banner = (0, 235, 255)

        return salida