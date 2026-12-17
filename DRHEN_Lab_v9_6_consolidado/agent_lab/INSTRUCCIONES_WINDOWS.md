# Cómo ejecutar el laboratorio en tu portátil (Windows, RTX 4060 8 GB)

Todo corre en tu equipo. El laboratorio solo usa la biblioteca estándar de Python: no hay que instalar paquetes de Python.

## 0. Lo que necesitas instalar (una vez)

1. **Python 3.10 o superior** (python.org). Marca «Add python.exe to PATH» al instalar.
2. **Ollama para Windows** (ollama.com). Es el servidor que ejecuta el modelo en tu GPU.
3. **Docker Desktop** (recomendado; es la caja aislada donde se ejecuta el código que escribe el modelo). Tras instalarlo y arrancarlo, una sola vez:
   `docker pull python:3.12-slim`
   Si no quieres Docker, usa `--sin-docker` (ver «Seguridad» más abajo).

## 1. Descargar el modelo

Empieza con el que seguro cabe entero en 8 GB de VRAM:

```
ollama pull qwen2.5-coder:7b
```

Cuando termine, ejecuta `ollama ps` tras hacerle una pregunta (`ollama run qwen2.5-coder:7b`, escribe «hola», sal con `/bye`) y mira la columna PROCESSOR: debe decir **100% GPU**. Si dice «CPU/GPU» el modelo no cabe y irá mucho más lento.

### ¿Cuál es «el más grande que cabe»?

| Perfil (`--config`) | Modelo | Tamaño aprox. | ¿Cabe en 8 GB? | Cuándo usarlo |
|---|---|---|---|---|
| `laptop_4060_seguro` | `qwen2.5-coder:7b` | ≈ 5 GB | Sí, con margen | **Empieza aquí** |
| `laptop_4060_mayor` | `qwen3:8b` | ≈ 5 GB | Sí | Si quieres comparar otra familia |
| `laptop_4060_extremo` | `qwen3-coder:30b` (MoE) | ≈ 19 GB | **No**: se vuelca a RAM | Solo con ≥ 32 GB de RAM y mucha paciencia |

Los modelos densos de 14 B en Q4 pesan ≈ 9 GB: no caben enteros en 8 GB y se volcarán parcialmente a RAM (más lentos). Los nombres y tamaños salen de las páginas de Ollama y guías de terceros consultadas en noviembre de 2026; **comprueba en ollama.com/library** antes de descargar, porque cambian rápido. Para usar otro modelo, copia un perfil de `config/`, cambia `"nombre"` y pásalo con `--config`.

## 2. Pasos (en una ventana de «Símbolo del sistema» dentro de esta carpeta)

Cada paso tiene su `.bat` (doble clic) o su orden equivalente:

| Paso | Orden | Qué hace | Duración |
|---|---|---|---|
| 1 | `python -m drhen_agent selftest` (`1_autoprueba.bat`) | Prueba el laboratorio sin modelo ni GPU | < 2 min |
| 2 | `python -m drhen_agent doctor` (`2_diagnostico.bat`) | Comprueba Python, RAM, GPU, Docker, el modelo y mide tokens/s | 1–2 min |
| 3 | `python -m drhen_agent run --preset humo` (`3_prueba_humo.bat`) | 6 tareas con 1 condición: ¿todo conecta de extremo a extremo? | ≈ 10–20 min |
| 4 | `python -m drhen_agent run --preset rapido` (`4_experimento_rapido.bat`) | 3 condiciones (sin memoria / apuntes / ambos) × 10 tareas + sondeos | ≈ 1–2 h |
| 5 | `python -m drhen_agent run --preset medio` | 5 condiciones, 30 tareas, 3 sondeos, deriva del mundo | varias horas |
| 6 | `python -m drhen_agent empaquetar` (`5_empaquetar_ultimo.bat`) | Crea `paquete_para_claude.zip` | segundos |

`python -m drhen_agent plan --preset rapido --tok-s 35` te da una estimación de tiempo con la velocidad que midió `doctor`.

**Recomendación:** haz 1 → 2 → 3 y envíame el paquete (paso 6) antes de lanzar el 4 o el 5. Si algo falla, quiero verlo pronto.

Si lo interrumpes (Ctrl+C o apagas el equipo), continúa con:
`python -m drhen_agent run --preset rapido --reanudar --salida resultados\NOMBRE_DE_LA_CARPETA`
(se retoma desde el último ciclo completo).

## 3. Qué me envías

El archivo `resultados\<fecha>\paquete_para_claude.zip` (lo crea el paso 6). Contiene el informe, el entorno, las tareas que fallaron y algunas transcripciones. No contiene tus archivos personales. Si algo falla antes de generar informe, envíame la salida de `doctor` (copia y pega el texto de la ventana).

## 4. Qué significa lo que verás

- Se mide sobre todo el **acierto al primer intento**: es lo que la memoria puede mejorar. El éxito final se infla porque los mensajes de fallo ya contienen la regla.
- «Sueño»: al terminar cada ciclo de tareas, el agente consolida sus apuntes en expertos pequeños **en CPU**, con el modelo grande parado. No hay entrenamiento en paralelo.
- C4 (expertos placebo) es el control: si un experto real no supera al placebo, no se puede afirmar que su contenido aporte nada.
- Con pocas tareas y una semilla los resultados son ruidosos; el informe marca «sin diferencia demostrable» cuando el intervalo cruza 0. Eso es un resultado válido, no un fallo.

## 5. Seguridad

- El modelo solo puede: escribir `solution.py`, leer `solution.py` y `tarea.json`, buscar en sus apuntes y consultar sus expertos. No puede leer las pruebas, ni usar red, ni abrir una terminal.
- Su código se revisa antes de ejecutarse (solo `html`, `re`, `datetime`, etc.; nada de `os`, `open`, `eval`…). Esa revisión **no es una garantía**: la barrera real es Docker (sin red, disco de solo lectura, sin privilegios, 512 MB, 1 CPU, 20 s).
- `--sin-docker` ejecuta ese código revisado como subproceso de tu equipo, sin aislamiento. Úsalo solo para la prueba de humo si no tienes Docker.
- El cliente solo acepta modelos en `127.0.0.1`/`localhost`.
- No se conecta a Internet en ningún momento (salvo que tú descargues modelos o la imagen de Docker).

## 6. Problemas típicos

| Síntoma | Causa probable | Qué hacer |
|---|---|---|
| `doctor` dice «No se pudo conectar» | Ollama no está en marcha | Abre Ollama (icono en la bandeja) o `ollama serve` |
| «Falta la imagen python:3.12-slim» | No hiciste `docker pull` | `docker pull python:3.12-slim` |
| Muy lento (< 8 tok/s) | El modelo no cabe en VRAM | `ollama ps`; baja a un modelo más pequeño o cierra programas que usan GPU |
| Muchas «sin_formato» en el informe | Modelo demasiado pequeño o cuantización agresiva | Prueba otro modelo; baja `temperatura` a 0.1 |
| Tiempo de espera agotado | Modelo lento o respuesta larguísima | Sube `timeout_s` o baja `max_tokens` en el perfil |
