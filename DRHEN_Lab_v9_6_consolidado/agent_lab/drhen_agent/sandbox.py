# -*- coding: utf-8 -*-
"""Ejecución aislada de las pruebas y comprobación estática del código generado.

Capas (inspiradas en la separación sandbox / política de herramientas de OpenClaw):
  1. Política de herramientas (tools.py): qué puede pedir el agente. Lo denegado siempre gana.
  2. Comprobación estática (aquí): el código se rechaza antes de ejecutarse si usa módulos o nombres
     no permitidos. Es una barrera de revisión, NO una garantía de seguridad.
  3. Sandbox (aquí): Docker sin red, sistema de ficheros de solo lectura, sin capacidades, límites de
     memoria/CPU/procesos. Es la barrera real. El modo local no aísla nada.
"""
from __future__ import annotations

import ast
import os
import re
import shutil
import subprocess
import sys
import time
import uuid
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

IMPORTS_PERMITIDOS = {"html", "re", "datetime", "string", "typing", "dataclasses", "math", "itertools",
                      "functools", "collections", "textwrap", "decimal", "__future__"}
NOMBRES_PROHIBIDOS = {"eval", "exec", "compile", "open", "__import__", "input", "globals", "locals", "vars",
                      "breakpoint", "exit", "quit", "memoryview", "setattr", "delattr"}
DUNDER_PERMITIDOS = {"__init__", "__name__", "__doc__", "__str__", "__repr__", "__post_init__", "__len__",
                     "__iter__", "__eq__", "__hash__", "__main__"}
MAX_BYTES_FUENTE = 24_000

_RE_FALLA = re.compile(r"^FALLA \[(zf-R\d+|base|func)\] (.*)$")


@dataclass
class ResultadoPruebas:
    paso: bool = False
    violaciones: List[Tuple[str, str]] = field(default_factory=list)   # (regla|base|func, texto)
    salida: str = ""
    codigo_salida: Optional[int] = None
    tiempo_s: float = 0.0
    timeout: bool = False
    error_sandbox: Optional[str] = None
    estatico: List[str] = field(default_factory=list)

    def reglas_falladas(self) -> List[str]:
        return [v[0][3:] for v in self.violaciones if v[0].startswith("zf-")]

    def resumen_para_modelo(self, limite: int = 1800) -> str:
        if self.estatico:
            return "Código rechazado antes de ejecutarse:\n- " + "\n- ".join(self.estatico)
        if self.error_sandbox:
            return "Error del entorno de pruebas (no es culpa del código): " + self.error_sandbox
        if self.timeout:
            return "Las pruebas superaron el tiempo máximo (posible bucle infinito)."
        if self.paso:
            return "Todas las pruebas pasan."
        lineas = ["FALLA [%s] %s" % (r, t) for r, t in self.violaciones] or [self.salida[-limite:]]
        return "\n".join(lineas)[:limite]


def revisar_estatico(fuente: str) -> List[str]:
    """Devuelve la lista de problemas; vacía si el código es aceptable."""
    problemas: List[str] = []
    if len(fuente.encode("utf-8")) > MAX_BYTES_FUENTE:
        return ["El archivo es demasiado grande (máximo %d bytes)." % MAX_BYTES_FUENTE]
    try:
        arbol = ast.parse(fuente)
    except SyntaxError as e:
        return ["Error de sintaxis en la línea %s: %s" % (e.lineno, e.msg)]
    for nodo in ast.walk(arbol):
        if isinstance(nodo, ast.Import):
            for a in nodo.names:
                if a.name.split(".")[0] not in IMPORTS_PERMITIDOS:
                    problemas.append("Import no permitido: %s (línea %d)" % (a.name, nodo.lineno))
        elif isinstance(nodo, ast.ImportFrom):
            if nodo.level or (nodo.module or "").split(".")[0] not in IMPORTS_PERMITIDOS:
                problemas.append("Import no permitido: from %s (línea %d)" % (nodo.module, nodo.lineno))
        elif isinstance(nodo, ast.Name) and nodo.id in NOMBRES_PROHIBIDOS:
            problemas.append("Nombre no permitido: %s (línea %d)" % (nodo.id, nodo.lineno))
        elif isinstance(nodo, ast.Attribute):
            if nodo.attr.startswith("__") and nodo.attr.endswith("__") and nodo.attr not in DUNDER_PERMITIDOS:
                problemas.append("Atributo especial no permitido: %s (línea %d)" % (nodo.attr, nodo.lineno))
    return sorted(set(problemas))


def parsear_salida(salida: str) -> List[Tuple[str, str]]:
    out = []
    for linea in salida.splitlines():
        m = _RE_FALLA.match(linea.strip())
        if m:
            out.append((m.group(1), m.group(2)))
    return out


def _env_minimo(workspace: str, mundo: int) -> dict:
    env = {"ZF_WORK": workspace, "ZF_MUNDO": str(mundo), "PYTHONIOENCODING": "utf-8", "PYTHONDONTWRITEBYTECODE": "1"}
    for k in ("SYSTEMROOT", "PATH", "TEMP", "TMP"):
        if k in os.environ:
            env[k] = os.environ[k]
    return env


class SandboxBase:
    nombre = "base"
    aisla = False

    def disponible(self) -> Tuple[bool, str]:
        raise NotImplementedError

    def ejecutar(self, workspace: str, tests_dir: str, mundo: int, timeout_s: float) -> ResultadoPruebas:
        solucion = os.path.join(workspace, "solution.py")
        try:
            with open(solucion, "r", encoding="utf-8") as f:
                fuente = f.read()
        except OSError as e:
            return ResultadoPruebas(error_sandbox="No se pudo leer solution.py: %s" % e)
        est = revisar_estatico(fuente)
        if est:
            return ResultadoPruebas(estatico=est, paso=False)
        t0 = time.time()
        res = self._correr(workspace, tests_dir, mundo, timeout_s)
        res.tiempo_s = time.time() - t0
        res.violaciones = parsear_salida(res.salida)
        res.paso = (res.codigo_salida == 0 and not res.timeout and not res.error_sandbox
                    and "ZF_RESULTADO: OK" in res.salida)
        return res

    def _correr(self, workspace, tests_dir, mundo, timeout_s) -> ResultadoPruebas:
        raise NotImplementedError


class LocalSandbox(SandboxBase):
    """Subproceso local. NO aísla: solo limita tiempo y entorno. Úsalo únicamente con código revisado
    o en pruebas automáticas; para modelos reales usa Docker."""
    nombre = "local"
    aisla = False

    def disponible(self):
        return True, "subproceso local (sin aislamiento)"

    def _correr(self, workspace, tests_dir, mundo, timeout_s):
        kw = {}
        if os.name == "posix":
            def limites():
                import resource
                resource.setrlimit(resource.RLIMIT_CPU, (int(timeout_s) + 2, int(timeout_s) + 2))
                resource.setrlimit(resource.RLIMIT_FSIZE, (2_000_000, 2_000_000))
                resource.setrlimit(resource.RLIMIT_NPROC, (64, 64)) if hasattr(resource, "RLIMIT_NPROC") else None
            kw["preexec_fn"] = limites
        try:
            p = subprocess.run([sys.executable, "-B", "test_tarea.py"], cwd=tests_dir,
                               env=_env_minimo(os.path.abspath(workspace), mundo), capture_output=True,
                               timeout=timeout_s, **kw)
            salida = (p.stdout + p.stderr).decode("utf-8", "replace")
            return ResultadoPruebas(salida=salida[-6000:], codigo_salida=p.returncode)
        except subprocess.TimeoutExpired as e:
            partes = (e.stdout or b"") + (e.stderr or b"")
            return ResultadoPruebas(salida=partes.decode("utf-8", "replace")[-2000:], timeout=True)
        except Exception as e:  # pragma: no cover
            return ResultadoPruebas(error_sandbox="%s: %s" % (type(e).__name__, e))


_RE_IMAGEN = re.compile(r"^[a-z0-9][a-z0-9._/:@-]*$")
_RE_MEM = re.compile(r"^\d+[kKmMgG]?$")
_RE_CPUS = re.compile(r"^\d+(\.\d+)?$")


class DockerSandbox(SandboxBase):
    """Contenedor desechable: sin red, raíz de solo lectura, sin capacidades, con límites."""
    nombre = "docker"
    aisla = True

    def __init__(self, imagen="python:3.12-slim", memoria="512m", cpus="1", pids=128, docker_exe=None):
        if not _RE_IMAGEN.match(imagen):
            raise ValueError("Nombre de imagen no válido: %r" % imagen)
        if not _RE_MEM.match(str(memoria)):
            raise ValueError("Límite de memoria no válido: %r" % memoria)
        if not _RE_CPUS.match(str(cpus)):
            raise ValueError("Número de CPUs no válido: %r" % cpus)
        self.imagen, self.memoria, self.cpus, self.pids = imagen, str(memoria), str(cpus), int(pids)
        self.docker = docker_exe or shutil.which("docker") or "docker"

    def _argumentos(self, nombre, workspace, tests_dir, mundo):
        # Los montajes los fija este código; no hay argumentos libres ni acceso al socket de Docker.
        return [self.docker, "run", "--rm", "--name", nombre, "--network", "none",
                "--memory", self.memoria, "--memory-swap", self.memoria, "--cpus", self.cpus,
                "--pids-limit", str(self.pids), "--read-only", "--tmpfs", "/tmp:rw,size=16m",
                "--cap-drop", "ALL", "--security-opt", "no-new-privileges", "--user", "65534:65534",
                "-v", "%s:/work:ro" % os.path.abspath(workspace), "-v", "%s:/tests:ro" % os.path.abspath(tests_dir),
                "-e", "ZF_WORK=/work", "-e", "ZF_MUNDO=%d" % mundo, "-e", "PYTHONDONTWRITEBYTECODE=1",
                "-e", "PYTHONIOENCODING=utf-8", "-w", "/tests", self.imagen, "python", "-B", "test_tarea.py"]

    def disponible(self):
        try:
            p = subprocess.run([self.docker, "info", "--format", "{{.ServerVersion}}"], capture_output=True, timeout=20)
            if p.returncode != 0:
                return False, "Docker no responde: " + p.stderr.decode("utf-8", "replace")[:200]
            q = subprocess.run([self.docker, "image", "inspect", self.imagen], capture_output=True, timeout=20)
            if q.returncode != 0:
                return False, "Falta la imagen %s. Descárgala una vez con: docker pull %s" % (self.imagen, self.imagen)
            return True, "Docker %s, imagen %s" % (p.stdout.decode().strip(), self.imagen)
        except FileNotFoundError:
            return False, "No se encontró el ejecutable de Docker."
        except subprocess.TimeoutExpired:
            return False, "Docker no respondió a tiempo."

    def _correr(self, workspace, tests_dir, mundo, timeout_s):
        nombre = "zf-%s" % uuid.uuid4().hex[:12]
        try:
            p = subprocess.run(self._argumentos(nombre, workspace, tests_dir, mundo), capture_output=True,
                               timeout=timeout_s + 15)
            salida = (p.stdout + p.stderr).decode("utf-8", "replace")
            if p.returncode == 137:
                return ResultadoPruebas(salida=salida[-2000:], codigo_salida=137, timeout=False,
                                        error_sandbox="El contenedor fue terminado (¿memoria insuficiente?).")
            return ResultadoPruebas(salida=salida[-6000:], codigo_salida=p.returncode)
        except subprocess.TimeoutExpired:
            subprocess.run([self.docker, "kill", nombre], capture_output=True, timeout=20)
            return ResultadoPruebas(timeout=True)
        except Exception as e:
            return ResultadoPruebas(error_sandbox="%s: %s" % (type(e).__name__, e))


def crear_sandbox(cfg: dict) -> SandboxBase:
    modo = cfg.get("modo", "docker")
    if modo == "docker":
        return DockerSandbox(cfg.get("imagen", "python:3.12-slim"), cfg.get("memoria", "512m"),
                             cfg.get("cpus", "1"), cfg.get("pids", 128))
    if modo == "local":
        if not cfg.get("permitir_sin_aislamiento", False):
            raise ValueError("El modo local no aísla nada. Para usarlo pon \"permitir_sin_aislamiento\": true "
                             "(solo para pruebas con código ya revisado).")
        return LocalSandbox()
    raise ValueError("Modo de sandbox desconocido: %r" % modo)
