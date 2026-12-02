# Instrucciones para tareas de renderizado

Cuando el usuario pida ejecutar el flujo, usa `apply_mask.py` con el video y la fotografía disponibles en la tarea. Sigue el comando del README para componer el retrato con su pelo y ropa sobre el movimiento y encuadre originales. Selecciona cinco segundos con cara visible si el usuario no indica el inicio.

Ejecuta el procesamiento en CPU con los modelos de `assets/`. Usa el entorno virtual de la tarea e instala `requirements.txt` si faltan dependencias. Comprueba que FFmpeg y FFprobe están disponibles.

Comprueba que se generen los dos MP4 y se puedan decodificar. Usa FFprobe para revisar duración, resolución, cadencia y pista de audio. Inspecciona fotogramas de distintas partes del clip. Enlaza los archivos finales en la respuesta.

Los archivos de entrada y los renders se guardan en `input/` y `output/`, respectivamente, y se excluyen de Git.
