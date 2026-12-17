# -*- coding: utf-8 -*-
"""Clientes de modelo: servidor local compatible con OpenAI (Ollama / llama.cpp) y MockLLM sin red."""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class Respuesta:
    texto: str
    tokens_prompt: int = 0
    tokens_gen: int = 0
    segundos: float = 0.0
    error: Optional[str] = None


class LLMError(Exception):
    pass


class ClienteOpenAI:
    """POST /v1/chat/completions con urllib (sin dependencias). Solo habla con la URL de la configuración."""

    def __init__(self, base_url="http://127.0.0.1:11434/v1", modelo="qwen2.5-coder:7b", temperatura=0.2,
                 max_tokens=1200, timeout_s=300, api_key="local", contexto=None, extra=None, no_think=False):
        if not re.match(r"^https?://(127\.0\.0\.1|localhost|\[::1\])(:\d+)?(/.*)?$", base_url):
            raise ValueError("Por seguridad el modelo debe ser local (127.0.0.1/localhost): %r" % base_url)
        self.base_url, self.modelo = base_url.rstrip("/"), modelo
        self.temperatura, self.max_tokens, self.timeout_s = temperatura, max_tokens, timeout_s
        self.api_key, self.extra = api_key, dict(extra or {})
        self.no_think = no_think
        self.nombre = "openai:%s" % modelo

    def _post(self, ruta, cuerpo):
        req = urllib.request.Request(self.base_url + ruta, data=json.dumps(cuerpo).encode("utf-8"),
                                     headers={"Content-Type": "application/json",
                                              "Authorization": "Bearer " + self.api_key})
        with urllib.request.urlopen(req, timeout=self.timeout_s) as r:
            return json.loads(r.read().decode("utf-8"))

    def chat(self, mensajes: List[Dict[str, str]], semilla: Optional[int] = None) -> Respuesta:
        if self.no_think and mensajes:                        # Qwen3: desactiva el razonamiento largo
            mensajes = [dict(m) for m in mensajes]
            mensajes[-1]["content"] += "\n/no_think"
        cuerpo = {"model": self.modelo, "messages": mensajes, "temperature": self.temperatura,
                  "max_tokens": self.max_tokens, "stream": False}
        if semilla is not None:
            cuerpo["seed"] = int(semilla)
        cuerpo.update(self.extra)
        t0 = time.time()
        try:
            d = self._post("/chat/completions", cuerpo)
            u = d.get("usage") or {}
            txt = re.sub(r"<think>.*?</think>", "", d["choices"][0]["message"].get("content") or "", flags=re.S).strip()
            return Respuesta(txt, u.get("prompt_tokens", 0),
                             u.get("completion_tokens", 0), time.time() - t0)
        except urllib.error.URLError as e:
            raise LLMError("No se pudo conectar con el servidor del modelo en %s (%s). ¿Está Ollama/llama-server "
                           "en marcha y el modelo descargado?" % (self.base_url, e))
        except (KeyError, ValueError, IndexError) as e:
            raise LLMError("Respuesta inesperada del servidor: %s" % e)
        except TimeoutError:
            raise LLMError("Tiempo de espera agotado (%ss). Prueba un modelo más pequeño." % self.timeout_s)

    def comprobar(self) -> str:
        try:
            req = urllib.request.Request(self.base_url + "/models", headers={"Authorization": "Bearer " + self.api_key})
            with urllib.request.urlopen(req, timeout=10) as r:
                d = json.loads(r.read().decode("utf-8"))
            ids = [m.get("id") for m in d.get("data", [])]
            if ids and self.modelo not in ids:
                return "El servidor responde pero no lista el modelo %r. Disponibles: %s" % (self.modelo, ", ".join(ids[:8]))
            return "OK"
        except Exception as e:
            return "FALLO: %s" % e


class MockLLM:
    """Modelo SIMULADO para probar el laboratorio sin GPU. No mide nada del mundo real.

    Escribe la solución de referencia con cada regla «activa» con cierta probabilidad. La probabilidad sube si
    la regla aparece en el último fallo (FALLA [zf-Rn]) o en un apunte/experto del contexto. NO puede simular
    memoria obsoleta ni confusa (siempre usa la versión correcta del mundo). Sirve para ejercitar tuberías,
    informes y estadística; NUNCA para sacar conclusiones sobre memoria.
    """

    def __init__(self, semilla=0, p_base=0.35, p_pista=0.97, p_contexto=0.9):
        import random
        from . import tasks
        self.tasks, self.rng = tasks, random.Random(semilla)
        self.p_base, self.p_pista, self.p_contexto = p_base, p_pista, p_contexto
        self.nombre = "mock"
        self.mundo = 1

    def preparar(self, tarea, mundo):
        self.mundo = mundo

    def chat(self, mensajes, semilla=None) -> Respuesta:
        texto = "\n".join(m["content"] for m in mensajes)
        ultimo = mensajes[-1]["content"]
        en_fallo = set(re.findall(r"\[zf-R(\d+)\]", ultimo))
        en_ctx = set()
        for linea in texto.splitlines():
            if linea.startswith("[apunte") or linea.startswith("[experto"):
                en_ctx |= set(re.findall(r"\bR(\d+)\b", linea))
        off = []
        for r in self.tasks.todas_las_reglas():
            n = r[1:]
            p = self.p_base
            if n in en_fallo:
                p = max(p, self.p_pista)
            if n in en_ctx:
                p = max(p, self.p_contexto)
            if self.rng.random() >= p:
                off.append(r)
        v = self.mundo
        fuente = self.tasks.referencia_fuente(tuple(off), v5=v, v7=v)
        t = "ACCION: escribir_archivo\nRUTA: solution.py\n```python\n%s\n```\nFIN_ACCION\n" % fuente
        return Respuesta(t, len(texto) // 4, len(t) // 4, 0.01)
