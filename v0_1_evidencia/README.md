# DRHEN Gaming v0.1

Runtime independiente para conectar cerebros DRHEN/Aithernite con videojuegos. Esta primera entrega contiene el núcleo de sesiones, contrato de adaptadores, registro de trayectorias, un conector real opcional de ViZDoom, un entorno simulado de pruebas, un cerebro PPO MLP de referencia y un puente de intercambio por archivos con Aithernite.

## Qué incluye

- `GameConnector`: interfaz común para ViZDoom y futuros conectores (Godot/Unity).
- `BrainAdapter`: contrato para importar arquitecturas del laboratorio sin acoplar el núcleo a PyTorch ni a una arquitectura concreta.
- `GamingRunner`: ciclo observación → cerebro → acción → feedback → registro y entrenamiento opcional.
- `SessionRecorder`: separa `trajectory.jsonl` (solo información entregada al cerebro y acciones) de `privileged_telemetry.jsonl` (datos internos del juego para análisis).
- `PPOBrain`: baseline entrenable para validar que el entrenamiento ocurre desde Gaming. No representa H-A-H-A-H ni sustituye arquitecturas Aithernite.
- `LabBridge`: intercambio por carpetas `inbox/` y `outbox/`, con manifiesto y SHA-256. No presupone una API privada del laboratorio que todavía no está conectada.
- `MockDoomConnector`: permite probar el ciclo sin instalar Doom; no debe usarse para publicar métricas de Doom.

## Instalación en Windows 11 / PowerShell

```powershell
cd DRHEN_Gaming_v0_1
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[train,doom,dev]"
```

Si solo quieres probar el núcleo sin Doom ni PyTorch:

```powershell
pip install -e ".[dev]"
```

## Comprobación

```powershell
drhen-gaming doctor
pytest -q
```

## Primera prueba sin ViZDoom

```powershell
drhen-gaming run --env mock --brain random --episodes 2 --steps 250 --mode evaluation
```

## Primera sesión ViZDoom

```powershell
drhen-gaming run --env vizdoom --scenario basic --brain random --episodes 2 --steps 1000 --visible
```

Para entrenar el baseline PPO dentro de Gaming:

```powershell
drhen-gaming run --env vizdoom --scenario basic --brain ppo --mode training --episodes 20 --steps 1000 --visible
```

Los checkpoints quedan en `checkpoints/` y los registros en `runs/<session_id>/`.

## Intercambio con Aithernite

Importar un checkpoint al inbox local:

```powershell
drhen-gaming import-brain "C:\ruta\al\checkpoint.pt" --brain-id hah-r10-seed101
```

Exportar resultados de una sesión:

```powershell
drhen-gaming export "runs\<session_id>"
```

Esto crea un paquete en `lab_exchange/outbox/` con manifiesto, tamaños y hashes. En v0.1 es un puente por archivos, no una conexión automática al proceso interno de Aithernite. Para activar carga/entrenamiento de una arquitectura concreta del laboratorio, hay que implementar su `BrainAdapter` y mapear su formato de checkpoint sin alterar el modelo original.

## Contrato para integrar una arquitectura Aithernite

Implementar estos miembros en una clase:

```python
class MyAitherniteBrain:
    brain_id: str
    observation_size: int
    action_count: int
    def act(self, observation: list[float], deterministic: bool = False) -> tuple[int, dict]: ...
    def observe_transition(self, transition): ...
    def learn(self) -> dict[str, float]: ...
    def save_checkpoint(self, path: str) -> None: ...
    def load_checkpoint(self, path: str) -> None: ...
```

`learn()` debe ser un no-op en evaluación y actualizar únicamente el modelo cargado en memoria durante entrenamiento. La interfaz no presupone que todas las arquitecturas usen PPO, gradiente o incluso PyTorch.

## Límites conocidos de v0.1

1. El conector ViZDoom usa variables de juego estructuradas como entrada principal. La captura RGB está disponible opcionalmente, pero aún no existe un encoder visual integrado.
2. El baseline PPO es una MLP nueva, no H-A-H-A-H. Sirve para verificar el ciclo de entrenamiento; no es una comparación de arquitecturas.
3. El puente Aithernite es por archivos. La integración directa requiere conocer el loader/checkpoint/API real del laboratorio.
4. No incluye GUI todavía. Es una base ejecutable por CLI para validar contratos y evitar construir una interfaz gráfica sobre un protocolo inestable.
5. La evaluación no usa datos privilegiados. El registrador los almacena en un archivo separado.
6. `max_steps` limita pasos de decisión del runner; `action_repeat` controla tics de juego por acción.

## Estructura

```text
DRHEN_Gaming_v0_1/
  drhen_gaming/
    brains/       # adaptadores de cerebros
    bridge/       # intercambio con Aithernite
    connectors/   # ViZDoom y conectores futuros
    recording/    # trayectorias y telemetría
    training/     # reservado para algoritmos desacoplados
    contracts.py
    runner.py
    cli.py
  tests/
  examples/
```

## Cargar una arquitectura externa como plugin

El programa acepta un adaptador Python sin modificar el núcleo:

```powershell
drhen-gaming run --env mock --brain-plugin "C:\ruta\hah_adapter.py:HAHAdapter" --checkpoint "C:\ruta\brain.pt" --mode training --episodes 10
```

El constructor debe aceptar `observation_size`, `action_count` y `seed`. El adaptador debe implementar `act`, `observe_transition`, `learn`, `save_checkpoint`, `load_checkpoint` y `brain_id`. La plantilla está en `examples/example_brain_adapter.py`. El entrenamiento real de cada arquitectura lo implementa su adaptador, no el conector de Doom.
