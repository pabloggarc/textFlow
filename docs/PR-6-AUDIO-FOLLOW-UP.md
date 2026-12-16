# Seguimiento del PR #6: transcripción de audio

El [PR #6](https://github.com/sudebaker/textFlow/pull/6) se integró en `main` en `6438c002`. Esta nota registra trabajo pendiente: la integración no corrige los dos hallazgos.

## 1. El perfil GPU por defecto supera el presupuesto de una L40

El [overlay GPU](../deploy/docker/docker-compose.gpu.yml) activa Whisper y Qwen en la GPU 0 y deja a vLLM con `--gpu-memory-utilization 0.85`. Según las [mediciones del PR](GPU.md#reparto-de-la-memoria-de-la-gpu), en una L40 de 48 GB quedan unos 7 GB. Whisper y Qwen juntos alcanzaron aproximadamente 8,2 GB con un minuto de audio; Qwen por sí solo llegó a 12,3 GB con una hora. El arranque o la primera transcripción pueden fallar por falta de VRAM, según qué servicio reserve memoria primero.

- **Mientras tanto:** no usar el overlay completo con sus valores por defecto en una sola L40. Separar vLLM en otra GPU o backend, o ajustar su reserva según el máximo medido bajo carga.
- **Corrección propuesta:** hacer Qwen optativo, con retorno a Whisper cuando no esté configurado, o expresar un presupuesto compatible al habilitarlo. No dar por suficiente un porcentaje fijo sin medir el resto de cargas.
- **Aceptación:** arranque en frío del stack completo en una GPU; transcribir castellano y chino con vLLM activo y verificar el pico de VRAM con audio largo. Sin Qwen, el chino debe seguir funcionando con Whisper.

## 2. Qwen puede devolver éxito con texto vacío o incompleto

El [endpoint de Qwen](../deploy/docker/qwen-asr/app/main.py) reconstruye `text` a partir de los segmentos. Si el modelo devuelve texto pero no marcas de tiempo, responde HTTP 200 con texto vacío. Si el [alineador](../deploy/docker/qwen-asr/app/segments.py) no cubre el final, puede descartar ese texto. El [worker](../cmd/audio-worker/worker.py) persiste el texto que recibe, no el original del modelo.

- **Corrección propuesta:** preservar el texto original. Si la alineación no cubre la transcripción, devolver el texto sin segmentos antes que perder contenido o inventar tiempos. Si la alineación es completa, comprobar que el texto, los segmentos y los offsets usados para ubicar entidades siguen siendo coherentes.
- **Aceptación:** añadir pruebas con una respuesta con texto sin tiempos, una alineación parcial y una completa. En los dos primeros casos el texto debe llegar íntegro al worker; en el tercero, verificar posiciones de entidades con caracteres chinos y signos de puntuación.

## Evidencia

La [CI #112](https://github.com/sudebaker/textFlow/actions/runs/49768950011) del PR pasó Go, Python y calidad de código. Este documento recoge los resultados de la revisión del código y las mediciones de VRAM declaradas por el autor; no equivale a una nueva prueba física del stack.
