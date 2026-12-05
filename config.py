# Fuente de video (0 o 1 para webcam, o ruta a un archivo .mp4)
FUENTE_VIDEO = 1

# Optimizacion del hilo facial
INTERVALO_ANALISIS_CARA = 0.22   # Segundos entre analisis (~4.5 por segundo)
ANCHO_ANALISIS_CARA = 480        # Resolucion reducida solo para DeepFace

CARPETA_MEMES = "memes"
ANCHO_PANEL = 380

MODELO_GESTOS = "gesture_recognizer.task"
URL_MODELO_GESTOS = (
    "https://storage.googleapis.com/mediapipe-models/"
    "gesture_recognizer/gesture_recognizer/float16/1/gesture_recognizer.task"
)

CONEXIONES_MANO = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (5, 9), (9, 10), (10, 11), (11, 12),
    (9, 13), (13, 14), (14, 15), (15, 16),
    (13, 17), (17, 18), (18, 19), (19, 20),
    (0, 17),
]

EMOCIONES = {
    "happy":    {"nombre": "Alegria",  "aliases": ("alegria",),  "color": (0, 215, 100)},
    "sad":      {"nombre": "Tristeza", "aliases": ("tristeza",), "color": (235, 140, 50)},
    "angry":    {"nombre": "Enfado",   "aliases": ("enfado",),   "color": (50, 50, 235)},
    "surprise": {"nombre": "Sorpresa", "aliases": ("sorpresa",), "color": (0, 215, 255)},
    "fear":     {"nombre": "Miedo",    "aliases": ("miedo",),    "color": (210, 90, 190)},
    "disgust":  {"nombre": "Asco",     "aliases": ("asco",),     "color": (60, 185, 95)},
    "neutral":  {"nombre": "Neutro",   "aliases": ("neutro",),   "color": (200, 200, 200)},
}

# Gestos base activos de MediaPipe
GESTOS_MANO = {
    "Thumb_Up":   {"clave": "thumb_up",   "nombre": "Pulgar arriba",  "aliases": ("pulgar_arriba",),  "color": (0, 230, 120)},
    "Thumb_Down": {"clave": "thumb_down", "nombre": "Pulgar abajo",   "aliases": ("pulgar_abajo",),   "color": (60, 70, 240)},
    "Victory":    {"clave": "victory",    "nombre": "Paz / Victoria", "aliases": ("victoria", "paz"), "color": (0, 220, 255)},
}

CATALOGO = dict(EMOCIONES)
for _g in GESTOS_MANO.values():
    CATALOGO[_g["clave"]] = _g

# Gestos personalizados de memes
CATALOGO.update({
    "67":      {"nombre": "SIX SEVEN",     "aliases": ("six_seven",),                              "color": (0, 180, 255)},
    "nerd":    {"nombre": "Erm, Actually", "aliases": ("gafas", "actually", "de_hecho"),           "color": (255, 200, 40)},
    "shush":   {"nombre": "Shhh... Calla", "aliases": ("callar", "silencio", "shh", "mewing"),     "color": (255, 160, 90)},
    "peineta": {"nombre": "Censurado",     "aliases": ("corte", "dedo", "middle_finger"),          "color": (45, 45, 255)},
    "rock":    {"nombre": "ROCK!",         "aliases": ("cuernos", "metal"),                        "color": (60, 60, 240)},
    "amor":    {"nombre": "Corazon",       "aliases": ("corazon", "corazon_coreano", "love"),      "color": (140, 60, 255)},
    "perfect": {"nombre": "Perfect!",      "aliases": ("ok", "perfecto", "chef_kiss", "nice"),     "color": (0, 215, 255)},
})

EXTENSIONES = (".png", ".jpg", ".jpeg", ".webp", ".gif")