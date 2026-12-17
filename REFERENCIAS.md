# Referencias — Aithernite

Aithernite implementa **métodos publicados** en el laboratorio DRHEN. Las ideas y arquitecturas descritas en los artículos no están sujetas a derechos de autor; esta lista reconoce a sus autores y permite rastrear de dónde viene cada componente. Los resultados de este proyecto son de escala de juguete y no reproducen ni validan los resultados de esos artículos.

> Nota de verificación: las referencias se redactaron de memoria del asistente y se contrastaron solo parcialmente con fuentes web. Antes de publicar, comprueba cada identificador arXiv/DOI en el enlace indicado.

## 1. Arquitecturas de secuencia usadas

| Componente en Aithernite | Referencia |
|---|---|
| `TinyGPT` (control con atención) | Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., Polosukhin, I. (2017). *Attention Is All You Need.* NeurIPS 30. arXiv:1706.03762. https://arxiv.org/abs/1706.03762 |
| `GRU` (control recurrente) | Cho, K., van Merriënboer, B., Gulcehre, C., Bahdanau, D., Bougares, F., Schwenk, H., Bengio, Y. (2014). *Learning Phrase Representations using RNN Encoder–Decoder for Statistical Machine Translation.* EMNLP. arXiv:1406.1078. https://arxiv.org/abs/1406.1078 |
| SSM selectivo (rama SSM, estilo Mamba) | Gu, A., Dao, T. (2023). *Mamba: Linear-Time Sequence Modeling with Selective State Spaces.* arXiv:2312.00752. https://arxiv.org/abs/2312.00752 |
| Base de los modelos de espacio de estados | Gu, A., Goel, K., Ré, C. (2022). *Efficiently Modeling Long Sequences with Structured State Spaces (S4).* ICLR. arXiv:2111.00396. https://arxiv.org/abs/2111.00396 |
| `HyenaLM` / `HyenaStackLM` (convolución larga con filtro generado por FFN y compuertas) | Poli, M., Massaroli, S., Nguyen, E., Fu, D. Y., Dao, T., Baccus, S., Bengio, Y., Ermon, S., Ré, C. (2023). *Hyena Hierarchy: Towards Larger Convolutional Language Models.* ICML. arXiv:2302.10866. https://arxiv.org/abs/2302.10866 |

## 2. Aprendizaje continuo y poda

| Componente | Referencia |
|---|---|
| PackNet (congelar por tarea mediante poda iterativa y máscaras anidadas) | Mallya, A., Lazebnik, S. (2018). *PackNet: Adding Multiple Tasks to a Single Network by Iterative Pruning.* CVPR. arXiv:1711.05769. https://arxiv.org/abs/1711.05769 |
| EWC (control contra el olvido) | Kirkpatrick, J., et al. (2017). *Overcoming catastrophic forgetting in neural networks.* PNAS 114(13), 3521–3526. arXiv:1612.00796. https://arxiv.org/abs/1612.00796 |
| Poda por magnitud (selección `mag`) | Han, S., Pool, J., Tran, J., Dally, W. J. (2015). *Learning both Weights and Connections for Efficient Neural Networks.* NeurIPS. arXiv:1506.02626. https://arxiv.org/abs/1506.02626 |
| Importancia por Taylor de primer orden (selección `grad`, w²·mean g²) | Molchanov, P., Mallya, A., Tyree, S., Frosio, I., Kautz, J. (2019). *Importance Estimation for Neural Network Pruning.* CVPR. arXiv:1906.10771. https://arxiv.org/abs/1906.10771 |

## 3. Gaming

| Componente | Referencia |
|---|---|
| Entorno ViZDoom | Kempka, M., Wydmuch, M., Runc, G., Toczek, J., Jaśkowski, W. (2016). *ViZDoom: A Doom-based AI Research Platform for Visual Reinforcement Learning.* IEEE CIG. arXiv:1605.02097. https://arxiv.org/abs/1605.02097 |
| Algoritmo PPO | Schulman, J., Wolski, F., Dhariwal, P., Radford, A., Klimov, O. (2017). *Proximal Policy Optimization Algorithms.* arXiv:1707.06347. https://arxiv.org/abs/1707.06347 |

## 4. Software de terceros incluido o requerido

| Software | Uso | Licencia (verificar en su repositorio) |
|---|---|---|
| SFML 3.1.0 | visualizador del laboratorio | zlib/libpng |
| Dear ImGui | interfaz del visualizador | MIT |
| imgui-SFML | enlace ImGui–SFML | MIT |
| ViZDoom (no incluido) | entorno de Gaming; se instala aparte | verificar `LICENSE` del proyecto |
| `freedoom2.wad` / WAD de Doom (no incluidos) | assets del entorno; ViZDoom usa Freedoom por defecto | Freedoom: BSD-3 (verificar); los WAD originales de Doom no se pueden redistribuir |

Las licencias de la tabla 4 son las que el asistente cree correctas y **no están verificadas**; consulta los `LICENSE` originales y el archivo `LICENCIAS_Y_AVISOS.md` del paquete.

## 5. Lo que es propio de este proyecto

- Los conceptos de **DRHEN** y **3DSC** (dimensión z de memoria, derivación Z0 → Z1 por conjuntos de pesos exclusivos, configuraciones guardadas como deltas), el banco de cinco tareas, los programas de experimentos, la línea base de red mínima y los informes.
- Algunas ideas cercanas existen en la literatura (PackNet, aprendizaje continuo basado en máscaras, ajuste fino disperso, "task vectors"/deltas de pesos). Aithernite no reclama novedad sobre ellas; lo que aporta es el conjunto de mediciones y los resultados, incluidos los negativos.
