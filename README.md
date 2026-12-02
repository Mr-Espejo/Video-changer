# Video Changer

MVP en Python para componer un rostro, el pelo y la ropa de una fotografía sobre un fragmento de video de cinco segundos. La demo usa el movimiento corporal, el encuadre y el audio del video. Los labios y la mandíbula se animan a partir de los movimientos del video. La perspectiva y la ropa se aproximan a partir de una sola fotografía.

El render funciona en CPU con MediaPipe, OpenCV, NumPy y FFmpeg. Los modelos incluidos permiten ejecutar el procesamiento sin llamadas a servicios externos.

## Instalación

Instala Python **3.12 de 64 bits** y FFmpeg **7.1 o posterior** con `ffmpeg`, `ffprobe` y `libx264` disponibles en `PATH`.

En Linux o Codex Cloud:

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```

En Windows, desde PowerShell:

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Renderizar un retrato sobre la postura original

Coloca un video y una foto frontal, ambos con una sola persona visible, en `input/`. Cambia las rutas y el segundo inicial según tu material.

```bash
.venv/bin/python apply_mask.py "input/mi_video.mp4" --portrait "input/mi_retrato.jpg" --keep-posture --portrait-outfit --start 0
```

```powershell
.\.venv\Scripts\python.exe apply_mask.py "input\mi_video.mp4" --portrait "input\mi_retrato.jpg" --keep-posture --portrait-outfit --start 0
```

Encontrarás `demo_5s.mp4` y `comparison_5s.mp4` en `output/outfit/`. La comparación muestra el original a la izquierda. Usa `--output` para elegir otra carpeta. Un recorte adecuado contiene cinco segundos de un plano continuo y un rostro claramente visible.

Otros modos disponibles:

- `--portrait FOTO --keep-posture` integra rostro y pelo y conserva el vestuario del video.
- `--portrait FOTO --full-portrait` anima la fotografía completa.
- Ejecutar sin `--portrait` aplica el visor opaco original del MVP.
- `--foreground MÁSCARA` permite colocar un objeto fijo delante del pelo, mediante una máscara en gris de la resolución del video.

El render se probó en Linux con CPU. Las dependencias tienen ruedas para Windows x64. La ejecución en Windows queda por verificar. La reconstrucción del fondo y las oclusiones son aproximadas, especialmente en giros marcados.

## Reutilizar en Codex Cloud

Vincula este repositorio al entorno que selecciones para la tarea. En una tarea nueva, proporciona el video y la foto y pide «Ejecuta el flujo de retrato del repositorio con mi video y mi foto. Entrégame la demo de cinco segundos y la comparación».

## Modelos y licencias

Los modelos y la malla canónica proceden de Google MediaPipe. Se incluye la licencia Apache 2.0. [Licencia](assets/MediaPipe-LICENSE.txt) · [Face Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/face_landmarker) · [Image Segmenter](https://developers.google.com/edge/mediapipe/solutions/vision/image_segmenter) · [Malla canónica](https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj)
