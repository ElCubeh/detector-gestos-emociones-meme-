from collections import deque
import threading
import time
import cv2
from deepface import DeepFace

from config import ANCHO_ANALISIS_CARA, INTERVALO_ANALISIS_CARA


class AnalizadorFacial:
    """Ejecuta el analisis de emociones en un hilo secundario sin bloquear la camara."""

    def __init__(self, intervalo=INTERVALO_ANALISIS_CARA, ancho_proc=ANCHO_ANALISIS_CARA):
        self.intervalo = intervalo
        self.ancho_proc = ancho_proc

        self._lock = threading.Lock()
        self._evento = threading.Event()
        self._activo = False
        self._hilo = None

        self._frame_pendiente = None
        self._ultimo_envio = 0.0

        self._historial = deque(maxlen=5)
        self._ultima_caja = None
        self._t_ultima_cara = 0.0
        self._emocion_clave = None
        self._emociones_promedio = {}

    def iniciar(self):
        self._activo = True
        self._hilo = threading.Thread(target=self._bucle, daemon=True)
        self._hilo.start()

    def detener(self):
        self._activo = False
        self._evento.set()
        if self._hilo and self._hilo.is_alive():
            self._hilo.join(timeout=1.5)

    def enviar_frame(self, frame, ahora):
        """Entrega una copia reducida al hilo solo si ya paso el intervalo y esta libre."""
        if (ahora - self._ultimo_envio) < self.intervalo:
            return

        with self._lock:
            if self._frame_pendiente is not None:
                return
            self._ultimo_envio = ahora
            self._frame_pendiente = frame.copy()

        self._evento.set()

    def obtener_estado(self, ahora):
        """Devuelve un snapshot seguro para pintar el recuadro y las barras."""
        with self._lock:
            edad = ahora - self._t_ultima_cara
            return {
                "caja_actual": self._ultima_caja if edad < 1.0 else None,
                "caja_memoria": self._ultima_caja if edad < 3.0 else None,
                "emocion_clave": self._emocion_clave,
                "emociones_promedio": dict(self._emociones_promedio),
            }

    def _bucle(self):
        while self._activo:
            self._evento.wait(timeout=0.5)
            self._evento.clear()
            if not self._activo:
                break

            with self._lock:
                frame = self._frame_pendiente
                self._frame_pendiente = None

            if frame is None:
                continue

            self._analizar(frame)

    def _analizar(self, frame):
        alto, ancho = frame.shape[:2]
        factor = 1.0
        frame_proc = frame

        if ancho > self.ancho_proc:
            factor = ancho / self.ancho_proc
            frame_proc = cv2.resize(frame, (self.ancho_proc, int(alto / factor)))

        try:
            resultados = DeepFace.analyze(
                frame_proc,
                actions=["emotion"],
                detector_backend="opencv",
                enforce_detection=False,
                silent=True,
            )
            if not resultados:
                return

            rostro = resultados[0]
            region = rostro.get("region", {})
            confianza = rostro.get("face_confidence", 0)

            if confianza > 0.5 and region.get("w", 0) < frame_proc.shape[1] * 0.9:
                caja_orig = (
                    int(region["x"] * factor),
                    int(region["y"] * factor),
                    int(region["w"] * factor),
                    int(region["h"] * factor),
                )
                emociones = rostro["emotion"]
                self._historial.append(emociones)

                promedio = {
                    k: sum(h[k] for h in self._historial) / len(self._historial)
                    for k in emociones.keys()
                }
                dominante = max(promedio, key=promedio.get)

                with self._lock:
                    self._ultima_caja = caja_orig
                    self._t_ultima_cara = time.time()
                    self._emociones_promedio = promedio
                    self._emocion_clave = dominante
        except Exception as e:
            print(f"Aviso en analisis facial: {e}")