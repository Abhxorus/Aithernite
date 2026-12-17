Aithernite

Laboratorio de investigación exploratoria (antes D.R.H.E.N.) sobre cómo hacer modelos de secuencia pequeños que aprendan varias tareas sin olvidar, para poder ejecutarlos en un equipo personal. Código en C++20; la herramienta de pruebas en juegos está en Python.

Estado: exploratorio, no revisado por pares, escala de juguete (1 a 40 mil parámetros, tareas sintéticas). Los resultados no se deben extrapolar a modelos de lenguaje reales.

Resultado principal

Con las tareas actuales, un banco de redes mínimas independientes (13 232 parámetros en total, 52 928 B) es más ligero y preciso que PackNet30 (159 232 B) o la derivación 3DSC. Ninguna técnica de compartición probada ha demostrado ahorrar memoria. Los resultados negativos se publican junto con los positivos.

Informe completo: AITHERNITE_informe_cientifico.md

Contenido del repositorio
Ruta	Qué contiene
AITHERNITE_informe_cientifico.md	informe técnico con todos los resultados, rotulados como medido / calculado / interpretación / hipótesis
DRHEN_Lab_v9_6_consolidado/	laboratorio DRHEN: biblioteca C++20 (SNN, SSM, Hyena, TinyGPT/GRU), pruebas y programas de experimentos
ssm/	informes y datos de la etapa SSM / TinyGPT / GRU
hyena/	informes y datos de la rama Hyena (cinco tareas, pila congelada)
3dsc/	experimentos 3DSC: derivación (A, A2, A2b, A3), portabilidad, línea base mínima (P1), PackNet pequeño (P2, P3)
modelos/	modelos entrenados (PackNet30, semillas 101–103) y bases Z0 (semillas 101 y 102)
DRHEN_Gaming_v0_2.zip	herramienta Gaming v0.2 (ViZDoom + PPO), sin ejecutar de extremo a extremo
v0_1_evidencia/	evidencia de Gaming v0.1: sesión de 30 episodios, checkpoint y registros, sin modificar
MANIFEST_SHA256.txt, SHA256SUMS.txt	sumas de verificación para comprobar la integridad
LEEME.md, LEEME_PUBLICACION.md	notas de la publicación y guía de cada paquete
LICENSE, NOTICE, LICENCIAS_Y_AVISOS.md	licencia, avisos y licencias de terceros
REFERENCIAS.md, CITATION.cff	referencias bibliográficas y metadatos de cita
Compilar y probar el laboratorio
bash
cd DRHEN_Lab_v9_6_consolidado
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DDRHEN_BUILD_VISUALIZER=OFF
cmake --build build -j2
ctest --test-dir build

Verificado con GCC 13.3 en Linux (compila sin errores; 15/15 pruebas de ctest más learning_tests). MSVC no está certificado. Los ejecutables de los experimentos quedan en build/experimentos/; cada informe indica su línea de órdenes, semillas y salidas.

Limitaciones principales
Escala de juguete, vocabulario 16, 2 a 5 semillas por condición.
En la familia Hyena la tarea de asociación no supera 0,61; el SSM sí la aprende (0,986). Derivación, PackNet y red mínima no se repitieron con el SSM.
Gaming: una sola sesión de 30 episodios y una semilla; no permite afirmar aprendizaje.
Gran parte de los experimentos fue ejecutada y analizada con un asistente de IA (Claude); el código y los datos crudos se publican para su verificación independiente.

Detalle completo en la sección 6 del informe.

Licencia y créditos

Licencia Apache-2.0. Puedes usar, modificar y redistribuir el código, incluso con fines comerciales, conservando el aviso de copyright y el archivo NOTICE. Si lo usas en un trabajo académico, cítalo con CITATION.cff (botón Cite this repository de GitHub).

Aithernite implementa métodos publicados por otros autores; véase REFERENCIAS.md. Las bibliotecas de terceros (SFML, Dear ImGui, imgui-SFML) conservan sus propias licencias; véase LICENCIAS_Y_AVISOS.md. ViZDoom y los WAD de Doom no se incluyen y se instalan por separado.
