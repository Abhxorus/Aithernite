# -*- coding: utf-8 -*-
"""Libreta de apuntes (JSONL + BM25 en Python puro) y libreta de tareas.

Principios: los apuntes son la fuente de verdad y no se borran solos; cada apunte lleva procedencia
(quién lo escribió y de qué prueba salió) y un estado de verificación. Olvidar es una operación explícita,
con simulación previa (dry-run), como en la política de memoria de OpenClaw.
"""
from __future__ import annotations

import json
import math
import os
import re
import time
from collections import Counter
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

_TOK = re.compile(r"[a-záéíóúñü0-9_]+", re.I)


def tokenizar(t: str) -> List[str]:
    return [w.lower() for w in _TOK.findall(t)]


@dataclass
class Apunte:
    id: int
    texto: str
    dominio: str = "general"
    reglas: List[str] = field(default_factory=list)   # etiquetas Rn citadas (si las hay)
    tarea: str = ""
    ciclo: int = 0
    origen: str = "agente"            # agente | prueba | humano
    verificado: bool = False          # confirmado por una prueba que pasó después
    tiempo: float = 0.0


class LibretaApuntes:
    def __init__(self, ruta: Optional[str] = None):
        self.ruta = ruta
        self.apuntes: List[Apunte] = []
        self._df: Counter = Counter()
        self._cargar()

    def _cargar(self):
        if self.ruta and os.path.exists(self.ruta):
            with open(self.ruta, "r", encoding="utf-8") as f:
                for linea in f:
                    linea = linea.strip()
                    if linea:
                        d = json.loads(linea)
                        if d.get("_borrado"):
                            self.apuntes = [a for a in self.apuntes if a.id != d["id"]]
                        elif d.get("_verificar"):
                            for a in self.apuntes:
                                if a.id == d["id"]:
                                    a.verificado = True
                        else:
                            self.apuntes.append(Apunte(**d))
        self._reindexar()

    def _reindexar(self):
        self._df = Counter()
        for a in self.apuntes:
            for w in set(tokenizar(a.texto)):
                self._df[w] += 1

    def _escribir(self, d: dict):
        if self.ruta:
            os.makedirs(os.path.dirname(os.path.abspath(self.ruta)), exist_ok=True)
            with open(self.ruta, "a", encoding="utf-8") as f:
                f.write(json.dumps(d, ensure_ascii=False) + "\n")

    def anadir(self, texto: str, **kw) -> Apunte:
        texto = " ".join(texto.split())[:600]
        for a in self.apuntes:                      # evita duplicados exactos (bucle de eco)
            if a.texto == texto:
                return a
        a = Apunte(id=(self.apuntes[-1].id + 1 if self.apuntes else 1), texto=texto, tiempo=time.time(), **kw)
        a.reglas = sorted(set(re.findall(r"\bR\d+\b", texto))) if not a.reglas else a.reglas
        self.apuntes.append(a)
        self._escribir(asdict(a))
        for w in set(tokenizar(texto)):
            self._df[w] += 1
        return a

    def verificar(self, id_: int):
        for a in self.apuntes:
            if a.id == id_ and not a.verificado:
                a.verificado = True
                self._escribir({"_verificar": True, "id": id_})

    def buscar(self, consulta: str, k: int = 5, dominio: Optional[str] = None, max_ciclo: Optional[int] = None) -> List[Apunte]:
        q = tokenizar(consulta)
        n = max(1, len(self.apuntes))
        prom = sum(len(tokenizar(a.texto)) for a in self.apuntes) / n if self.apuntes else 1
        puntos = []
        for a in self.apuntes:
            if dominio and a.dominio != dominio:
                continue
            if max_ciclo is not None and a.ciclo > max_ciclo:
                continue
            tf = Counter(tokenizar(a.texto))
            L = sum(tf.values()) or 1
            s = 0.0
            for w in q:
                if w in tf:
                    idf = math.log(1 + (n - self._df[w] + 0.5) / (self._df[w] + 0.5))
                    s += idf * tf[w] * 2.2 / (tf[w] + 1.2 * (0.25 + 0.75 * L / prom))
            if s > 0:
                puntos.append((s + (0.05 if a.verificado else 0), a))
        puntos.sort(key=lambda x: (-x[0], x[1].id))
        return [a for _, a in puntos[:k]]

    def olvidar(self, ids: List[int], ejecutar: bool = False) -> dict:
        """Dry-run por defecto: devuelve qué se borraría sin tocar nada."""
        objetivo = [a for a in self.apuntes if a.id in set(ids)]
        if ejecutar:
            for a in objetivo:
                self._escribir({"_borrado": True, "id": a.id})
            self.apuntes = [a for a in self.apuntes if a.id not in set(ids)]
            self._reindexar()
        return {"ejecutado": ejecutar, "afectados": [a.id for a in objetivo]}

    def __len__(self):
        return len(self.apuntes)


@dataclass
class ItemTarea:
    id: str
    descripcion: str
    estado: str = "pendiente"     # pendiente | en_curso | hecha | fallida
    intentos: int = 0


class LibretaTareas:
    def __init__(self, ruta: Optional[str] = None):
        self.ruta, self.items = ruta, {}
        if ruta and os.path.exists(ruta):
            for d in json.load(open(ruta, encoding="utf-8")):
                self.items[d["id"]] = ItemTarea(**d)

    def guardar(self):
        if self.ruta:
            os.makedirs(os.path.dirname(os.path.abspath(self.ruta)), exist_ok=True)
            json.dump([asdict(i) for i in self.items.values()], open(self.ruta, "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)

    def anadir(self, id_, descripcion):
        self.items.setdefault(id_, ItemTarea(id_, descripcion))
        self.guardar()

    def marcar(self, id_, estado):
        if id_ in self.items:
            self.items[id_].estado = estado
            if estado in ("hecha", "fallida"):
                self.items[id_].intentos += 1
            self.guardar()

    def pendientes(self):
        return [i for i in self.items.values() if i.estado in ("pendiente", "en_curso")]
