# -*- coding: utf-8 -*-
"""Expertos de memoria: modelos diminutos que corren en CPU y NO tocan los pesos del modelo grande.

Un fragmento (Shard) es una memoria asociativa de n-gramas con hash: cada «pista» (hint) guardada es una
clase con un vector disperso de cubos hash. «Consolidar» = entrenar (acumular recuentos) con apuntes
verificados, en varias pasadas con barajado. «Recordar» = puntuar una consulta contra las pistas.
Capacidad finita a propósito: pocas pistas y pocos cubos hacen que, al saturarse, la fidelidad baje; entonces se
congela el fragmento y se crea uno nuevo (crecimiento). Sin red, sin dependencias, determinista con semilla.
"""
from __future__ import annotations

import hashlib
import json
import math
import random
import re
import time
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

from .notes import tokenizar


def _h(s: str, dim: int) -> int:
    return int.from_bytes(hashlib.blake2b(s.encode("utf-8"), digest_size=4).digest(), "little") % dim


def rasgos(texto: str, dim: int) -> Counter:
    t = tokenizar(texto)
    c = Counter()
    for w in t:
        c[_h("u:" + w, dim)] += 1
    for a, b in zip(t, t[1:]):
        c[_h("b:%s_%s" % (a, b), dim)] += 1
    return c


class Shard:
    def __init__(self, dim=1024, max_pistas=16, nombre="s0"):
        self.dim, self.max_pistas, self.nombre = dim, max_pistas, nombre
        self.pistas: List[str] = []                 # texto de cada pista (clase)
        self.pesos: List[Counter] = []
        self.df: Counter = Counter()
        self.congelado = False
        self.pasadas = 0

    def lleno(self) -> bool:
        return len(self.pistas) >= self.max_pistas

    def tiene(self, pista: str) -> bool:
        return pista in self.pistas

    def entrenar(self, ejemplos: List[Tuple[str, str]], pasadas: int, rng: random.Random):
        """ejemplos: (texto_consulta, texto_pista). Devuelve nº de ejemplos usados."""
        if self.congelado:
            return 0
        usados = 0
        for _ in range(pasadas):
            orden = list(ejemplos)
            rng.shuffle(orden)
            for q, p in orden:
                if p not in self.pistas:
                    if self.lleno():
                        continue
                    self.pistas.append(p)
                    self.pesos.append(Counter())
                i = self.pistas.index(p)
                for f, n in rasgos(q, self.dim).items():
                    if self.pesos[i][f] == 0:
                        self.df[f] += 1
                    self.pesos[i][f] += n
                usados += 1
        self.pasadas += pasadas
        return usados

    def puntuar(self, consulta: str) -> List[Tuple[float, str]]:
        q = rasgos(consulta, self.dim)
        n = max(1, len(self.pistas))
        out = []
        for i, w in enumerate(self.pesos):
            norma = math.sqrt(sum(v * v for v in w.values())) or 1.0
            s = 0.0
            for f, c in q.items():
                if f in w:
                    idf = math.log(1 + n / (self.df[f] or 1))
                    s += c * w[f] * idf
            out.append((s / norma, self.pistas[i]))
        out.sort(key=lambda x: (-x[0], x[1]))
        return out

    def a_dict(self):
        return {"dim": self.dim, "max": self.max_pistas, "nombre": self.nombre, "congelado": self.congelado,
                "pistas": self.pistas, "pesos": [dict(c) for c in self.pesos], "pasadas": self.pasadas}

    @classmethod
    def de_dict(cls, d):
        s = cls(d["dim"], d["max"], d["nombre"])
        s.pistas, s.congelado, s.pasadas = d["pistas"], d["congelado"], d["pasadas"]
        s.pesos = [Counter({int(k): v for k, v in w.items()}) for w in d["pesos"]]
        for w in s.pesos:
            for f in w:
                s.df[f] += 1
        return s


@dataclass
class Auditoria:
    dominio: str
    n: int
    aciertos: int
    fidelidad: float
    fallos: List[str]


class BancoExpertos:
    def __init__(self, dim=1024, max_pistas=16, pasadas=3, umbral_fidelidad=0.85, semilla=0, placebo=False):
        self.dim, self.max_pistas, self.pasadas = dim, max_pistas, pasadas
        self.umbral, self.placebo = umbral_fidelidad, placebo
        self.rng = random.Random(semilla)
        self.dominios: Dict[str, List[Shard]] = defaultdict(list)
        self.eventos: List[dict] = []          # crecimiento/congelación/auditoría (para el informe)
        self.cpu_seg = 0.0

    # ---- escritura (sueño) ----
    def _shard_activo(self, dom: str) -> Shard:
        lst = self.dominios[dom]
        if not lst or lst[-1].congelado:
            lst.append(Shard(self.dim, self.max_pistas, "%s#%d" % (dom, len(lst))))
        return lst[-1]

    def consolidar(self, dom: str, ejemplos: List[Tuple[str, str]], ciclo: int) -> dict:
        """Entrena el fragmento activo; si se llena crea otro (crecimiento). Aplica placebo si procede."""
        t0 = time.process_time()
        if self.placebo and ejemplos:
            # Control: mismas consultas, pistas barajadas entre sí (formato plausible, contenido equivocado).
            pistas = [p for _, p in ejemplos]
            self.rng.shuffle(pistas)
            ejemplos = [(q, p) for (q, _), p in zip(ejemplos, pistas)]
        pend = [e for e in ejemplos if not any(s.tiene(e[1]) for s in self.dominios[dom])]
        creados = 0
        while pend:
            s = self._shard_activo(dom)
            libres = s.max_pistas - len(s.pistas)
            if libres <= 0:
                s.congelado = True
                self.eventos.append({"ciclo": ciclo, "tipo": "congelar_por_lleno", "shard": s.nombre})
                continue
            nuevas = []
            vistos = set(s.pistas)
            for e in pend:
                if e[1] not in vistos and len(vistos) - len(s.pistas) < libres:
                    vistos.add(e[1])
                    nuevas.append(e)
            pa_entrenar = [e for e in pend if e[1] in vistos]
            s.entrenar(pa_entrenar, self.pasadas, self.rng)
            pend = [e for e in pend if e[1] not in vistos]
            if pend:
                s.congelado = True
                self.eventos.append({"ciclo": ciclo, "tipo": "congelar_por_lleno", "shard": s.nombre})
            creados += 1
        self.cpu_seg += time.process_time() - t0
        return {"dominio": dom, "fragmentos": len(self.dominios[dom])}

    def reforzar(self, dom: str, ejemplos: List[Tuple[str, str]], extra_pasadas: int):
        t0 = time.process_time()
        for s in self.dominios[dom]:
            if not s.congelado:
                s.entrenar([e for e in ejemplos if s.tiene(e[1])], extra_pasadas, self.rng)
        self.cpu_seg += time.process_time() - t0

    # ---- lectura ----
    def recordar(self, dominios: List[str], consulta: str, k: int = 3) -> List[Tuple[float, str]]:
        todo = {}
        for d in dominios:
            for s in self.dominios.get(d, []):
                for sc, p in s.puntuar(consulta):
                    if sc > 0 and sc > todo.get(p, 0):
                        todo[p] = sc
        return sorted(((v, p) for p, v in todo.items()), key=lambda x: (-x[0], x[1]))[:k]

    # ---- auditoría: ¿el experto devuelve lo que dicen los apuntes verificados? ----
    def auditar(self, dom: str, ejemplos: List[Tuple[str, str]], ciclo: int) -> Auditoria:
        t0 = time.process_time()
        fallos, ac = [], 0
        for q, p in ejemplos:
            top = self.recordar([dom], q, k=1)
            if top and top[0][1] == p:
                ac += 1
            else:
                fallos.append(p)
        n = len(ejemplos)
        fid = ac / n if n else 1.0
        self.cpu_seg += time.process_time() - t0
        a = Auditoria(dom, n, ac, fid, fallos)
        self.eventos.append({"ciclo": ciclo, "tipo": "auditoria", "dominio": dom, "n": n, "fidelidad": round(fid, 4)})
        return a

    def resumen(self) -> dict:
        return {d: {"fragmentos": len(l), "pistas": sum(len(s.pistas) for s in l),
                    "congelados": sum(1 for s in l if s.congelado)} for d, l in self.dominios.items()}

    def guardar(self, ruta: str):
        json.dump({"dominios": {d: [s.a_dict() for s in l] for d, l in self.dominios.items()},
                   "eventos": self.eventos, "cpu_seg": self.cpu_seg}, open(ruta, "w", encoding="utf-8"),
                  ensure_ascii=False)

    def cargar(self, ruta: str):
        d = json.load(open(ruta, encoding="utf-8"))
        self.dominios = defaultdict(list, {k: [Shard.de_dict(x) for x in v] for k, v in d["dominios"].items()})
        self.eventos, self.cpu_seg = d.get("eventos", []), d.get("cpu_seg", 0.0)
