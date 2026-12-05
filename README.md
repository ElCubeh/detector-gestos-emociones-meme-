# detector-gestos-emociones-meme-
Aplicación modular en Python que combina OpenCV, DeepFace y MediaPipe para detectar en tiempo real emociones faciales, movimientos y gestos de manos personalizados con memes :D .

Para poner a funcionar el proyecto desde cero, solo tienes que abrir la carpeta en VS Code, abrir la terminal y seguir estos pasos:

1. Crear y activar el entorno virtual
Así aislamos todas las librerías del proyecto para no ensuciar tu instalación de Python:

PowerShell
python -m venv venv
.\venv\Scripts\Activate.ps1

2. Instalar las dependencias principales

PowerShell
pip install deepface mediapipe pillow requests
3. Ajustar OpenCV para la cámara y la detección facial
Como deepface instala por defecto una versión de OpenCV sin ventanas gráficas (headless), la sustituimos por la versión contrib completa para que se abra la ventana del vídeo y funcione bien el detector de caras:

PowerShell
pip uninstall -y opencv-contrib-python-headless opencv-python
pip install opencv-contrib-python
4. Arrancar el proyecto

PowerShell
python main.py
La primera vez tardará unos segundos porque descarga automáticamente los modelos de emociones y de gestos. Con la cámara abierta, solo tienes que ir guardando tus imágenes o GIFs dentro de la carpeta memes/, pulsar r si quieres recargarlos al vuelo sin cerrar nada y q para salir.
