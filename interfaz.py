import os
import time
import cv2
import numpy as np
from PIL import Image, ImageSequence

from config import ANCHO_PANEL, CARPETA_MEMES, CATALOGO, CONEXIONES_MANO, EMOCIONES, EXTENSIONES


def _ajustar_imagen_pil(pil_img, ancho_caja, alto_caja, fondo=(32, 32, 32)):
    img = pil_img.convert("RGBA")
    w, h = img.size
    escala = min(ancho_caja / w, alto_caja / h)
    nuevo_w = max(1, int(w * escala))
    nuevo_h = max(1, int(h * escala))

    redim = img.resize((nuevo_w, nuevo_h), Image.Resampling.LANCZOS)
    lienzo = Image.new("RGBA", (ancho_caja, alto_caja), (*fondo, 255))
    lienzo.paste(redim, ((ancho_caja - nuevo_w) // 2, (alto_caja - nuevo_h) // 2), redim)
    return cv2.cvtColor(np.array(lienzo.convert("RGB")), cv2.COLOR_RGB2BGR)


class GestorMemes:
    """Carga y reproduce imagenes estaticas y GIFs animados ajustados al panel."""

    def __init__(self, carpeta=CARPETA_MEMES):
        self.carpeta = carpeta
        self.memes = {}
        self._cargado = False

    @property
    def cargado(self):
        return self._cargado

    def invalidar(self):
        self._cargado = False

    def tiene(self, clave):
        return clave in self.memes

    def cargar(self, ancho_caja, alto_caja):
        os.makedirs(self.carpeta, exist_ok=True)
        archivos = {}

        for nombre_archivo in os.listdir(self.carpeta):
            base, ext = os.path.splitext(nombre_archivo)
            if ext.lower() in EXTENSIONES:
                archivos[base.lower()] = os.path.join(self.carpeta, nombre_archivo)

        self.memes = {}
        cargados = []

        for clave, info in CATALOGO.items():
            posibles = (clave,) + info.get("aliases", ())
            ruta = next((archivos[n] for n in posibles if n in archivos), None)
            if not ruta:
                continue
            try:
                with Image.open(ruta) as im:
                    frames = []
                    duraciones = []
                    for f in ImageSequence.Iterator(im):
                        frames.append(_ajustar_imagen_pil(f.copy(), ancho_caja, alto_caja))
                        duraciones.append(max(f.info.get("duration", 100), 40) / 1000.0)
                self.memes[clave] = {
                    "frames": frames,
                    "duraciones": duraciones,
                    "total": sum(duraciones),
                }
                cargados.append(f"{clave} ({os.path.basename(ruta)})")
            except Exception as e:
                print(f"Error cargando {ruta}: {e}")

        self._cargado = True
        print(f"Memes cargados ({len(cargados)}): {', '.join(cargados) or 'ninguno'}")

    def obtener_frame(self, clave, t_actual):
        meme_data = self.memes.get(clave)
        if not meme_data:
            return None

        frames = meme_data["frames"]
        if len(frames) == 1:
            return frames[0]

        t = t_actual % meme_data["total"]
        acum = 0.0
        for frame, dur in zip(frames, meme_data["duraciones"]):
            acum += dur
            if t <= acum:
                return frame
        return frames[-1]


def _dibujar_mano(frame, landmarks, etiqueta=""):
    alto, ancho = frame.shape[:2]
    puntos = [(int(lm.x * ancho), int(lm.y * alto)) for lm in landmarks]

    for a, b in CONEXIONES_MANO:
        cv2.line(frame, puntos[a], puntos[b], (0, 235, 255), 2, cv2.LINE_AA)

    for i, (px, py) in enumerate(puntos):
        es_punta = i in (4, 8, 12, 16, 20)
        cv2.circle(
            frame, (px, py),
            5 if es_punta else 3,
            (255, 100, 50) if es_punta else (255, 255, 255),
            -1, cv2.LINE_AA
        )

    if etiqueta:
        xs = [p[0] for p in puntos]
        ys = [p[1] for p in puntos]
        cv2.putText(
            frame, etiqueta, (max(min(xs), 10), max(min(ys) - 12, 25)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 235, 255), 2, cv2.LINE_AA
        )


def _dibujar_corazon(frame, cx, cy, r=9):
    color = (140, 60, 255)
    cv2.circle(frame, (cx - r, cy), r, color, -1, cv2.LINE_AA)
    cv2.circle(frame, (cx + r, cy), r, color, -1, cv2.LINE_AA)
    pts = np.array([
        [cx - int(1.9 * r), cy + int(0.35 * r)],
        [cx, cy],
        [cx + int(1.9 * r), cy + int(0.35 * r)],
        [cx, cy + int(2.3 * r)],
    ], np.int32)
    cv2.fillPoly(frame, [pts], color, cv2.LINE_AA)


def _dibujar_gafas_nerd(frame, caja_cara):
    x, y, w, h = caja_cara
    cy = int(y + h * 0.36)
    lx = int(x + w * 0.31)
    rx = int(x + w * 0.69)
    radio = max(12, int(w * 0.16))

    cv2.circle(frame, (lx, cy), radio, (15, 15, 15), 5, cv2.LINE_AA)
    cv2.circle(frame, (rx, cy), radio, (15, 15, 15), 5, cv2.LINE_AA)
    cv2.line(frame, (lx + radio, cy), (rx - radio, cy), (15, 15, 15), 4, cv2.LINE_AA)
    cv2.ellipse(frame, (lx, cy), (radio - 4, radio - 4), 0, 210, 260, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.ellipse(frame, (rx, cy), (radio - 4, radio - 4), 0, 210, 260, (255, 255, 255), 2, cv2.LINE_AA)


def _censurar_mano(frame, lms):
    alto, ancho = frame.shape[:2]
    xs = [int(lm.x * ancho) for lm in lms]
    ys = [int(lm.y * alto) for lm in lms]

    margen = 22
    x1, y1 = max(min(xs) - margen, 0), max(min(ys) - margen, 0)
    x2, y2 = min(max(xs) + margen, ancho), min(max(ys) + margen, alto)
    if x2 - x1 < 15 or y2 - y1 < 15:
        return

    roi = frame[y1:y2, x1:x2]
    pequeno = cv2.resize(roi, (10, 10), interpolation=cv2.INTER_LINEAR)
    frame[y1:y2, x1:x2] = cv2.resize(pequeno, (x2 - x1, y2 - y1), interpolation=cv2.INTER_NEAREST)

    cv2.rectangle(frame, (x1, y1), (x2, y2), (45, 45, 255), 2)
    cv2.putText(
        frame, "CENSURADO", (x1 + 6, max(y1 - 8, 22)),
        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (45, 45, 255), 2, cv2.LINE_AA
    )


def dibujar_efectos_video(frame, estado_cara, res_manos):
    """Pinta esqueletos, estela, recuadro facial y efectos especiales sobre la camara."""
    alto, ancho = frame.shape[:2]
    caja_actual = estado_cara["caja_actual"]
    caja_memoria = estado_cara["caja_memoria"]
    emocion_clave = estado_cara["emocion_clave"]

    for lms, etiqueta in res_manos.manos_dibujables:
        _dibujar_mano(frame, lms, etiqueta)

    for hx, hy in res_manos.corazones:
        _dibujar_corazon(frame, hx, hy)

    estela = res_manos.estela_indice
    for i in range(1, len(estela)):
        grosor = max(1, int((i / len(estela)) * 5))
        cv2.line(frame, estela[i - 1], estela[i], (0, 200, 255), grosor, cv2.LINE_AA)

    if caja_actual and emocion_clave:
        x, y, w, h = caja_actual
        info_cara = EMOCIONES.get(emocion_clave, EMOCIONES["neutral"])
        cv2.rectangle(frame, (x, y), (x + w, y + h), info_cara["color"], 2)
        cv2.putText(
            frame, info_cara["nombre"], (x, max(y - 10, 25)),
            cv2.FONT_HERSHEY_SIMPLEX, 0.8, info_cara["color"], 2, cv2.LINE_AA
        )

    for lms_c in res_manos.manos_censuradas:
        _censurar_mano(frame, lms_c)

    if res_manos.activo_nerd and caja_memoria:
        _dibujar_gafas_nerd(frame, caja_memoria)

    if res_manos.activo_shush and caja_memoria:
        cx, cy, cw, ch = caja_memoria
        pos = (cx + cw + 10, int(cy + ch * 0.72))
        cv2.putText(frame, "SHHH...", pos, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
        cv2.putText(frame, "SHHH...", pos, cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 160, 90), 2, cv2.LINE_AA)

    if res_manos.activo_67 and len(res_manos.manos_ordenadas) == 2:
        for numero, lms in zip(("6", "7"), res_manos.manos_ordenadas):
            px = int(lms[9].x * ancho) - 22
            py = max(int(lms[9].y * alto) - 45, 55)
            cv2.putText(frame, numero, (px, py), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 0, 0), 8, cv2.LINE_AA)
            cv2.putText(frame, numero, (px, py), cv2.FONT_HERSHEY_SIMPLEX, 2.2, (0, 180, 255), 4, cv2.LINE_AA)

    if res_manos.mov_visible:
        cv2.rectangle(frame, (10, alto - 45), (295, alto - 10), (20, 20, 20), -1)
        cv2.putText(
            frame, res_manos.mov_visible.upper(), (20, alto - 20),
            cv2.FONT_HERSHEY_SIMPLEX, 0.7, res_manos.color_banner, 2, cv2.LINE_AA
        )


def _dibujar_cartel_defecto(panel, x, y, w, h, linea1, linea2, archivo, color):
    cv2.rectangle(panel, (x, y), (x + w, y + h), (22, 24, 36), -1)
    cy = y + h // 2
    if linea2:
        cv2.putText(panel, linea1, (x + 28, cy - 16), cv2.FONT_HERSHEY_SIMPLEX, 1.35, color, 3, cv2.LINE_AA)
        cv2.putText(panel, linea2, (x + 28, cy + 32), cv2.FONT_HERSHEY_SIMPLEX, 1.25, color, 3, cv2.LINE_AA)
    else:
        cv2.putText(panel, linea1, (x + 42, cy + 12), cv2.FONT_HERSHEY_SIMPLEX, 2.3, color, 5, cv2.LINE_AA)
    cv2.putText(
        panel, f"Pon tu meme en {CARPETA_MEMES}/{archivo}",
        (x + 25, y + h - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (190, 190, 190), 1, cv2.LINE_AA
    )


CARTELES_DEFECTO = {
    "67":      ("6 - 7", "", "67.gif"),
    "nerd":    ("ERM,", "ACTUALLY...", "nerd.jpg"),
    "shush":   ("SHHH...", "SILENCIO", "callar.jpg"),
    "peineta": ("CENSURADO", "(18+)", "peineta.jpg"),
}


def construir_panel_meme(
    alto_video, clave_activa, es_gesto, emociones_promedio,
    gestor_memes, texto_mano, texto_movimiento, ancho_panel=ANCHO_PANEL
):
    panel = np.full((alto_video, ancho_panel, 3), 24, dtype=np.uint8)
    margen_x = 20
    ancho_meme = ancho_panel - margen_x * 2
    y_meme = 62
    alto_meme = alto_video - 220

    if not clave_activa:
        cv2.putText(
            panel, "MODO MEME + MANOS", (margen_x, 36),
            cv2.FONT_HERSHEY_SIMPLEX, 0.78, (220, 220, 220), 2, cv2.LINE_AA
        )
        cv2.rectangle(panel, (margen_x, y_meme), (margen_x + ancho_meme, y_meme + alto_meme), (60, 60, 60), 1)
        cv2.putText(
            panel, "Buscando rostro o mano...", (65, y_meme + alto_meme // 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.65, (170, 170, 170), 1, cv2.LINE_AA
        )
        return panel

    info = CATALOGO.get(clave_activa, EMOCIONES["neutral"])
    color = info["color"]

    cv2.putText(panel, info["nombre"].upper(), (margen_x, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.78, color, 2, cv2.LINE_AA)

    if clave_activa in CARTELES_DEFECTO:
        badge = "MEME!"
    elif es_gesto:
        badge = "GESTO"
    else:
        badge = f"{emociones_promedio.get(clave_activa, 0):.0f}%"
    cv2.putText(panel, badge, (ancho_panel - 100, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (235, 235, 235), 2, cv2.LINE_AA)

    frame_meme = gestor_memes.obtener_frame(clave_activa, time.time())
    if frame_meme is not None:
        panel[y_meme:y_meme + alto_meme, margen_x:margen_x + ancho_meme] = frame_meme
    elif clave_activa in CARTELES_DEFECTO:
        l1, l2, archivo = CARTELES_DEFECTO[clave_activa]
        _dibujar_cartel_defecto(panel, margen_x, y_meme, ancho_meme, alto_meme, l1, l2, archivo, color)
    else:
        cv2.rectangle(panel, (margen_x, y_meme), (margen_x + ancho_meme, y_meme + alto_meme), (38, 38, 38), -1)
        cv2.putText(
            panel, f"Falta: {CARPETA_MEMES}/{clave_activa}.jpg",
            (margen_x + 30, y_meme + alto_meme // 2),
            cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA
        )

    cv2.rectangle(panel, (margen_x, y_meme), (margen_x + ancho_meme, y_meme + alto_meme), color, 2)

    y_info = y_meme + alto_meme + 24
    estado_mano = texto_mano or "Sin gesto"
    if texto_movimiento:
        estado_mano = f"{estado_mano} | {texto_movimiento}"
    cv2.putText(panel, f"Mano: {estado_mano}", (margen_x, y_info), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 235, 255), 1, cv2.LINE_AA)

    y_sep = y_info + 12
    cv2.line(panel, (margen_x, y_sep), (ancho_panel - margen_x, y_sep), (65, 65, 65), 1)

    top_emociones = sorted(emociones_promedio.items(), key=lambda x: x[1], reverse=True)[:4]
    for i, (clave, valor) in enumerate(top_emociones):
        y = y_sep + 24 + i * 25
        datos = EMOCIONES.get(clave, EMOCIONES["neutral"])
        cv2.putText(panel, f"{datos['nombre']}: {valor:.0f}%", (margen_x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 235), 1, cv2.LINE_AA)
        ancho_barra = int((valor / 100.0) * 185)
        cv2.rectangle(panel, (175, y - 11), (360, y), (55, 55, 55), -1)
        cv2.rectangle(panel, (175, y - 11), (175 + ancho_barra, y), datos["color"], -1)

    return panel