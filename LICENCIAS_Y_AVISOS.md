# Licencias y avisos

## Código y documentos propios del proyecto Aithernite / DRHEN
**No tienen licencia asignada.** Antes de publicar el repositorio, el autor debe elegir una (por ejemplo MIT, Apache-2.0 o GPL) y añadir un archivo `LICENSE` en la raíz. Hasta entonces, todos los derechos están reservados por defecto.

## Bibliotecas de terceros incluidas en `Aithernite_2_laboratorio.zip` (carpeta `ThirdParties/`)
Cada una conserva su licencia original:
- **SFML 3.1.0** — `ThirdParties/SFML-3.1.0/license.md`
- **Dear ImGui** — `ThirdParties/imgui/LICENSE.txt`
- **imgui-SFML** (Elias Daler, MIT) — `ThirdParties/imgui-sfml/LICENSE`
El visualizador que las usa es opcional (`-DDRHEN_BUILD_VISUALIZER=OFF` las excluye de la compilación). Si no se quiere redistribuir binarios de terceros, pueden eliminarse del paquete; las pruebas y los experimentos no las necesitan.

## Gaming
`Aithernite_4_gaming.zip` contiene código Python propio. Sus dependencias (PyTorch, ViZDoom, NumPy) no se incluyen y tienen sus propias licencias. Los puntos de control `.pt` son artefactos entrenados por el autor.

## Datos
Los datos de los experimentos (CSV, registros, modelos pequeños) son sintéticos y se generaron en este proyecto; no contienen datos personales.

## Autoría de la ejecución
Parte de los experimentos fue ejecutada y analizada con un asistente de IA (Claude, de Anthropic); se indica en el informe técnico (§1.2).
