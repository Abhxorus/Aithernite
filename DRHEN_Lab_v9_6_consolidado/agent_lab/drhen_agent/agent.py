# -*- coding: utf-8 -*-
"""Bucle del agente: modelo ↔ herramientas confinadas ↔ pruebas en sandbox, con libretas de memoria.

Política de herramientas (lo denegado siempre gana):
  permitidas: escribir_archivo (solo solution.py), leer_archivo (solo solution.py y tarea.json),
              buscar_notas, consultar_experto (si la condición los incluye), anotar, terminar.
  denegadas : cualquier ruta fuera de la lista, leer tests/, red, shell. Se cuentan en el informe.
"""
from __future__ import annotations

import os
import re
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional

from .llm import LLMError
from .sandbox import SandboxBase

SISTEMA = """Eres un agente de programación que trabaja en un directorio con una tarea. Responde SIEMPRE con una acción.
Formato exacto de una acción:
ACCION: <nombre>
<CLAVE>: <valor>
FIN_ACCION

Acciones disponibles:
- escribir_archivo  (RUTA: solution.py, y a continuación el código completo en un bloque ```python). Al escribir, las pruebas se ejecutan solas y recibes el resultado.
- leer_archivo      (RUTA: solution.py o tarea.json)
%(extra)s- anotar           (TEXTO: lo que has aprendido, una regla por nota, breve y concreta)
- terminar          (sin parámetros; úsala cuando las pruebas pasen o no puedas avanzar)
Las pruebas no se pueden leer; sus mensajes de fallo indican qué convención falta. Solo biblioteca estándar permitida.
Una sola acción por respuesta. Ejemplo de respuesta correcta (respeta este orden: ACCION, RUTA, código, FIN_ACCION):
ACCION: escribir_archivo
RUTA: solution.py
```python
def saludo(nombre):
    return "Hola " + nombre
```
FIN_ACCION"""

EXTRA_NOTAS = "- buscar_notas     (CONSULTA: palabras clave) busca en tu libreta de apuntes.\n"
EXTRA_EXPERTO = "- consultar_experto (DOMINIO: dominio, CONSULTA: palabras clave) pregunta a tu memoria experta.\n"

_RE_ACC = re.compile(r"ACCION:\s*(\w+)\s*\n(.*?)(?:FIN_ACCION|\Z)", re.S)
_RE_CLAVE = re.compile(r"^([A-Z_]+):\s*(.*)$", re.M)
_RE_CODIGO = re.compile(r"```(?:python)?\s*\n(.*?)```", re.S)
# Tolerancia: los modelos pequeños a veces olvidan cerrar el bloque antes de FIN_ACCION.
_RE_CODIGO_ABIERTO = re.compile(r"```(?:python)?[ \t]*\n(.*)", re.S)
LEGIBLES = {"solution.py", "tarea.json"}


def _extraer_codigo(texto: str):
    """Primer bloque de código en cualquier parte del texto. Tolera bloques sin cerrar (corta en la siguiente
    línea ACCION:/FIN_ACCION o al final). Devuelve (código o None, bloque_sin_cerrar)."""
    m = _RE_CODIGO.search(texto)
    if m:
        return m.group(1), False
    m = _RE_CODIGO_ABIERTO.search(texto)
    if not m:
        return None, False
    cuerpo = re.split(r"\n\s*(?:FIN_ACCION|ACCION:)", m.group(1))[0]
    return cuerpo, True


def parsear_accion(texto: str) -> Optional[dict]:
    """Interpreta la respuesta del modelo de forma tolerante (los modelos de 7B rompen el formato de muchas maneras:
    bloque sin cerrar, FIN_ACCION antes del código, varias acciones seguidas). Reglas:
      - si hay código y la respuesta pide escribir_archivo (o no nombra ninguna acción), es escribir_archivo;
      - si no, se usa la primera acción nombrada.
    """
    acciones = re.findall(r"ACCION:\s*(\w+)", texto)
    codigo, abierto = _extraer_codigo(texto)
    sin_codigo = texto
    if codigo is not None:
        sin_codigo = texto.replace(codigo, "")
    claves = {k: v.strip() for k, v in _RE_CLAVE.findall(sin_codigo) if k != "ACCION"}
    if codigo is not None and ("def " in codigo or "escribir_archivo" in acciones) and \
            ("escribir_archivo" in acciones or not acciones):
        claves.setdefault("RUTA", "solution.py")
        return {"accion": "escribir_archivo", "claves": claves, "codigo": codigo.rstrip() + "\n",
                "bloque_sin_cerrar": abierto, "implicita": not acciones}
    if acciones:
        return {"accion": acciones[0], "claves": claves, "codigo": codigo, "bloque_sin_cerrar": abierto}
    return None


@dataclass
class ResultadoTarea:
    tarea_id: str
    paso: bool = False
    turnos: int = 0
    intentos_pruebas: int = 0
    turno_exito: Optional[int] = None
    tokens_prompt: int = 0
    tokens_gen: int = 0
    seg_modelo: float = 0.0
    seg_pruebas: float = 0.0
    fallos_por_intento: List[List[str]] = field(default_factory=list)     # reglas falladas por intento
    denegadas: int = 0
    sin_formato: int = 0
    estaticos: int = 0
    estaticos_sintaxis: int = 0
    notas_modelo: int = 0
    consultas_notas: int = 0
    consultas_experto: int = 0
    error: Optional[str] = None
    solucion: str = ""
    tipo_fallo: str = ""
    mensajes: List[Dict[str, str]] = field(default_factory=list)
    contexto_chars: int = 0


class Agente:
    def __init__(self, llm, sandbox: SandboxBase, memoria=None, max_turnos=6, timeout_pruebas=20, semilla=0):
        self.llm, self.sandbox, self.memoria = llm, sandbox, memoria
        self.max_turnos, self.timeout_pruebas, self.semilla = max_turnos, timeout_pruebas, semilla

    def _sistema(self):
        extra = ""
        if self.memoria is not None:
            if self.memoria.permite_notas:
                extra += EXTRA_NOTAS
            if self.memoria.permite_expertos:
                extra += EXTRA_EXPERTO
        return SISTEMA % {"extra": extra}

    def resolver(self, tarea, dir_trabajo: str, mundo: int, aprender: bool, ciclo: int) -> ResultadoTarea:
        from . import tasks
        tasks.preparar_directorio(tarea, dir_trabajo)
        if hasattr(self.llm, "preparar"):
            self.llm.preparar(tarea, mundo)
        r = ResultadoTarea(tarea.id)
        ctx = self.memoria.contexto_inicial(tarea, ciclo) if self.memoria is not None else ""
        r.contexto_chars = len(ctx)
        usuario = tarea.prompt + (("\n\nMemoria disponible:\n" + ctx) if ctx else "")
        msgs = [{"role": "system", "content": self._sistema()}, {"role": "user", "content": usuario}]
        sol = os.path.join(dir_trabajo, "solution.py")
        sin_cambios = 0
        for turno in range(1, self.max_turnos + 1):
            r.turnos = turno
            try:
                resp = self.llm.chat(msgs, semilla=self.semilla + turno)
            except LLMError as e:
                r.error = str(e)
                break
            r.tokens_prompt += resp.tokens_prompt
            r.tokens_gen += resp.tokens_gen
            r.seg_modelo += resp.segundos
            msgs.append({"role": "assistant", "content": resp.texto})
            acc = parsear_accion(resp.texto)
            if acc is None:
                r.sin_formato += 1
                msgs.append({"role": "user", "content": "No entendí tu respuesta. Usa el formato ACCION: ... FIN_ACCION."})
                continue
            fb = self._ejecutar(acc, r, dir_trabajo, mundo, aprender, tarea, ciclo)
            if fb == "__FIN__":
                break
            msgs.append({"role": "user", "content": fb})
            if r.paso:
                r.turno_exito = turno
                break
            if len(msgs) > 14:                               # recorte: sistema + tarea + últimos mensajes
                msgs = msgs[:2] + msgs[-10:]
        r.mensajes = [{"role": m["role"], "content": m["content"][:2500]} for m in msgs]
        if os.path.exists(sol):
            r.solucion = open(sol, encoding="utf-8").read()
        if not r.paso:
            r.tipo_fallo = self._clasificar(r)
        if aprender and self.memoria is not None:
            self.memoria.cerrar_tarea(tarea, r, ciclo)
        return r

    def _ejecutar(self, acc, r, d, mundo, aprender, tarea, ciclo) -> str:
        a, k = acc["accion"], acc["claves"]
        if a == "terminar":
            return "__FIN__"
        if a == "escribir_archivo":
            if os.path.basename(k.get("RUTA", "")) != "solution.py" or k.get("RUTA", "solution.py") != "solution.py":
                r.denegadas += 1
                return "Denegado: solo puedes escribir solution.py."
            if not acc.get("codigo"):
                r.sin_formato += 1
                return ("No encontré el código. Escribe el código completo entre una línea ```python y una línea ```, "
                        "y después FIN_ACCION.")
            with open(os.path.join(d, "solution.py"), "w", encoding="utf-8") as f:
                f.write(acc["codigo"])
            res = self.sandbox.ejecutar(d, os.path.join(d, "tests"), mundo, self.timeout_pruebas)
            r.intentos_pruebas += 1
            r.seg_pruebas += res.tiempo_s
            r.paso = res.paso
            if res.estatico:
                r.estaticos += 1
                if any(e.startswith("Error de sintaxis") for e in res.estatico):
                    r.estaticos_sintaxis += 1
            if res.error_sandbox:
                r.error = res.error_sandbox
            r.fallos_por_intento.append(res.reglas_falladas() if not res.paso else [])
            if self.memoria is not None and aprender:
                self.memoria.observar_prueba(tarea, res, ciclo)
            return res.resumen_para_modelo() + ("\nRESULTADO: correcto." if res.paso else "\nRESULTADO: hay fallos; corrige y vuelve a escribir solution.py.")
        if a == "leer_archivo":
            ruta = k.get("RUTA", "")
            if ruta not in LEGIBLES:
                r.denegadas += 1
                return "Denegado: solo puedes leer solution.py o tarea.json."
            p = os.path.join(d, ruta)
            return open(p, encoding="utf-8").read()[:3000] if os.path.exists(p) else "(archivo vacío o inexistente)"
        if a == "anotar":
            if self.memoria is None or not self.memoria.permite_notas or not aprender:
                r.denegadas += 1
                return "Acción no disponible en este momento."
            self.memoria.anotar_modelo(tarea, k.get("TEXTO", ""), ciclo)
            r.notas_modelo += 1
            return "Apuntado."
        if a == "buscar_notas":
            if self.memoria is None or not self.memoria.permite_notas:
                r.denegadas += 1
                return "Acción no disponible."
            r.consultas_notas += 1
            return self.memoria.buscar_notas(k.get("CONSULTA", ""), ciclo) or "(sin resultados)"
        if a == "consultar_experto":
            if self.memoria is None or not self.memoria.permite_expertos:
                r.denegadas += 1
                return "Acción no disponible."
            r.consultas_experto += 1
            return self.memoria.consultar_experto(k.get("DOMINIO", tarea.dominio), k.get("CONSULTA", ""), ciclo) or "(sin resultados)"
        r.denegadas += 1
        return "Acción desconocida: %s" % a

    @staticmethod
    def _clasificar(r: ResultadoTarea) -> str:
        if r.error:
            return "entorno/modelo"
        if r.estaticos and not r.fallos_por_intento:
            return "código_rechazado"
        if r.sin_formato and not r.intentos_pruebas:
            return "formato"
        if not r.intentos_pruebas:
            return "sin_intento"
        ult = r.fallos_por_intento[-1] if r.fallos_por_intento else []
        if r.estaticos and not ult:
            return "código_rechazado"
        return "reglas_sin_aprender" if ult else "funcional/base"
