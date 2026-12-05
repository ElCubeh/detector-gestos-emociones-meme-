import time
import cv2
import numpy as np

from cara import AnalizadorFacial
from config import ANCHO_PANEL, FUENTE_VIDEO
from interfaz import GestorMemes, construir_panel_meme, dibujar_efectos_video
from manos import AnalizadorManos


def normalizar_tamano(frame):
    alto, ancho = frame.shape[:2]
    if ancho > 860:
        escala = 860 / ancho
        return cv2.resize(frame, (860, int(alto * escala)))
    if alto < 460:
        escala = 480 / alto
        return cv2.resize(frame, (int(ancho * escala), 480))
    return frame


def elegir_clave_panel(estado_cara, res_manos, gestor_memes):
    """Prioridad: 1) Gestos especiales, 2) Gesto de 1 mano con meme, 3) Emocion facial."""
    if res_manos.clave_prioritaria:
        return res_manos.clave_prioritaria, True
    if res_manos.gesto_clave and gestor_memes.tiene(res_manos.gesto_clave):
        return res_manos.gesto_clave, True
    return estado_cara["emocion_clave"], False


def main():
    cap = cv2.VideoCapture(FUENTE_VIDEO)
    if not cap.isOpened():
        print("Error: No se pudo abrir la fuente de video.")
        return

    analizador_cara = AnalizadorFacial()
    analizador_manos = AnalizadorManos()
    gestor_memes = GestorMemes()

    analizador_cara.iniciar()
    print("Controles: 'r' recargar memes | 'q' salir.")

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = normalizar_tamano(frame)
            alto = frame.shape[0]
            ahora = time.time()

            if not gestor_memes.cargado:
                gestor_memes.cargar(ANCHO_PANEL - 40, alto - 220)

            # 1. Envia frame al hilo facial sin bloquear y lee el ultimo resultado
            analizador_cara.enviar_frame(frame, ahora)
            estado_cara = analizador_cara.obtener_estado(ahora)

            # 2. Analiza manos en tiempo real usando la memoria facial
            res_manos = analizador_manos.procesar(frame, estado_cara["caja_memoria"], ahora)

            # 3. Dibuja efectos y compone la ventana final
            clave_panel, es_gesto = elegir_clave_panel(estado_cara, res_manos, gestor_memes)
            dibujar_efectos_video(frame, estado_cara, res_manos)

            panel = construir_panel_meme(
                alto,
                clave_panel,
                es_gesto,
                estado_cara["emociones_promedio"],
                gestor_memes,
                res_manos.texto_gesto,
                res_manos.mov_visible,
            )
            cv2.imshow("Detector de Emociones y Manos", np.hstack((frame, panel)))

            tecla = cv2.waitKey(1) & 0xFF
            if tecla == ord("q"):
                break
            elif tecla == ord("r"):
                print("Recargando memes...")
                gestor_memes.invalidar()
    finally:
        analizador_cara.detener()
        analizador_manos.cerrar()
        cap.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()