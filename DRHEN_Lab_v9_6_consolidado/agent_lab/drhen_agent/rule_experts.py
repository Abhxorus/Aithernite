# -*- coding: utf-8 -*-
"""Expertos por regla (v2): memoria pequeña en CPU organizada por REGLA, no por componente.

Lecciones del laboratorio que aplica:
  - La unidad es la regla: texto vigente, versiones anteriores, componentes donde se confirmó y cuántas veces.
  - Devuelve TODAS las reglas relevantes (no un número fijo): las confirmadas en ese componente, las universales
    (confirmadas en ≥ 2 componentes) y las que un predictor aprendido considere probables.
  - Predictor: regresión logística por regla sobre rasgos de la tarea (palabras de su descripción y su firma). Aprende,
    por las consecuencias (qué reglas exigieron las pruebas en cada tarea), qué rasgos anuncian qué reglas. Es lo que
    puede ayudar en componentes nunca vistos.
  - Cambios con confirmación (v8.4): un texto nuevo para una regla solo reemplaza al vigente tras 2 confirmaciones;
    el anterior se archiva.
  - Auditoría honesta: cobertura = fracción de las reglas que cada tarea pasada necesitó que el experto devuelve; y
    cobertura dejando fuera el propio componente (mide transferencia).
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from collections import Counter
from typing import Dict, List, Optional, Set, Tuple

from .notes import tokenizar

DIM = 512


def _h(w: str) -> int:
    return int.from_bytes(hashlib.blake2b(w.encode("utf-8"), digest_size=4).digest(), "little") % DIM


def rasgos_de(texto: str) -> List[int]:
    t = tokenizar(texto)
    feats = {_h("u:" + w) for w in t}
    feats |= {_h("b:%s_%s" % (a, b)) for a, b in zip(t, t[1:])}
    return sorted(feats)


class ExpertoReglas:
    def __init__(self, confirmaciones_cambio: int = 2, umbral_pred: float = 0.3):
        self.reglas: Dict[str, dict] = {}      # rid -> {texto, archivo:[..], pendiente:{texto:n}, comp:{plantilla:n}}
        self.tareas: List[dict] = []           # {plantilla, rasgos, necesarias}
        self.modelo: dict = {}
        self.k_cambio, self.umbral = confirmaciones_cambio, umbral_pred
        self.cambios = 0

    # ---------- escritura ----------
    def registrar_tarea(self, plantilla: str, texto_rasgos: str, necesarias: Set[str]):
        """Hecho observado: las pruebas de esta tarea exigieron estas reglas (independiente de si se resolvió)."""
        if necesarias:
            self.tareas.append({"plantilla": plantilla, "texto": texto_rasgos, "necesarias": sorted(necesarias)})

    def confirmar(self, rid: str, texto: str, plantilla: str):
        """Un apunte verificado (la tarea pasó) confirma el texto de una regla en un componente."""
        r = self.reglas.setdefault(rid, {"texto": None, "archivo": [], "pendiente": {}, "comp": {}})
        r["comp"][plantilla] = r["comp"].get(plantilla, 0) + 1
        if r["texto"] is None:
            r["texto"] = texto
        elif texto != r["texto"]:
            r["pendiente"][texto] = r["pendiente"].get(texto, 0) + 1
            if r["pendiente"][texto] >= self.k_cambio:
                r["archivo"].append(r["texto"])
                r["texto"] = texto
                r["pendiente"] = {}
                self.cambios += 1
        else:
            r["pendiente"] = {}

    # ---------- predictor por analogía ----------
    # (v2b) La regresión logística memorizaba los rasgos que identifican a cada componente y no transfería (probado:
    # p≈0 para precio/fecha/enlace en «producto»). Ahora: similitud TF-IDF entre tareas; una regla se propone si alguna
    # tarea pasada que la necesitó se parece lo bastante a la nueva. Palabras presentes en todas las tareas pesan 0.
    def entrenar(self, excluir: Optional[str] = None, **_):
        datos = [t for t in self.tareas if t["plantilla"] != excluir]
        # una entrada por componente (unión de reglas necesarias), para que repetir tareas no infle nada
        por_comp: Dict[str, dict] = {}
        for t in datos:
            e = por_comp.setdefault(t["plantilla"], {"texto": t.get("texto", ""), "necesarias": set()})
            e["necesarias"] |= set(t["necesarias"])
        docs = {k: Counter(tokenizar(v["texto"])) for k, v in por_comp.items()}
        n = max(1, len(docs))
        df = Counter(w for d in docs.values() for w in d)
        idf = {w: math.log((1 + n) / (1 + c)) for w, c in df.items()}
        vec = {k: self._tfidf(d, idf) for k, d in docs.items()}
        modelo = {"idf": idf, "vec": vec, "nec": {k: v["necesarias"] for k, v in por_comp.items()}}
        if excluir is None:
            self.modelo = modelo
        return modelo

    @staticmethod
    def _tfidf(cnt: Counter, idf: Dict[str, float]) -> Dict[str, float]:
        v = {w: c * idf.get(w, 0.0) for w, c in cnt.items() if idf.get(w, 0.0) > 0}
        nrm = math.sqrt(sum(x * x for x in v.values())) or 1.0
        return {w: x / nrm for w, x in v.items()}

    def _analogia(self, modelo, texto: str) -> Dict[str, float]:
        """Para cada regla: máxima similitud con una tarea pasada que la necesitó."""
        if not modelo or not modelo.get("vec"):
            return {}
        q = self._tfidf(Counter(tokenizar(texto)), modelo["idf"])
        best: Dict[str, float] = {}
        for k, v in modelo["vec"].items():
            sim = sum(q.get(w, 0.0) * x for w, x in v.items())
            for r in modelo["nec"][k]:
                best[r] = max(best.get(r, 0.0), sim)
        return best

    # ---------- lectura ----------
    def recordar(self, plantilla: str, texto_rasgos: str, excluir: Optional[str] = None, modelo=None) -> List[Tuple[float, str, str]]:
        """Devuelve [(puntuación, rid, texto)] de todas las reglas relevantes, de más a menos confianza."""
        modelo = modelo if modelo is not None else self.modelo
        analog = self._analogia(modelo, texto_rasgos)
        comps_vistos = {t["plantilla"] for t in self.tareas if t["plantilla"] != excluir}
        n_comp = max(1, len(comps_vistos))
        out = []
        for rid, r in self.reglas.items():
            if not r["texto"]:
                continue
            comp = {k: v for k, v in r["comp"].items() if k != excluir}
            score = 0.0
            if comp.get(plantilla):
                score = 2.0 + comp[plantilla]                       # confirmada en este mismo componente
            elif len(comp) >= max(2, 0.5 * n_comp):
                score = 1.0 + len(comp) / n_comp                    # universal: en al menos la mitad de los componentes
            a = analog.get(rid, 0.0)
            if a >= self.umbral:
                score = max(score, a)                               # por analogía con una tarea parecida
            if score > 0:
                out.append((score, rid, r["texto"]))
        out.sort(key=lambda x: (-x[0], x[1]))
        return out

    # ---------- auditoría ----------
    def auditar(self) -> dict:
        """Cobertura de reglas necesarias en tareas pasadas: con todo lo aprendido y dejando fuera el propio componente."""
        if not self.tareas:
            return {"cobertura": None, "cobertura_transferencia": None, "tareas": 0}
        from . import tasks as _tasks
        cob, cob_t = [], []
        modelos = {}
        for t in self.tareas:
            texto = texto_tarea(t["plantilla"])
            nec = set(t["necesarias"])
            got = {rid for _, rid, _ in self.recordar(t["plantilla"], texto)}
            cob.append(len(nec & got) / len(nec))
            if t["plantilla"] not in modelos:
                modelos[t["plantilla"]] = self.entrenar(excluir=t["plantilla"])
            got_t = {rid for _, rid, _ in self.recordar(t["plantilla"], texto, excluir=t["plantilla"], modelo=modelos[t["plantilla"]])}
            cob_t.append(len(nec & got_t) / len(nec))
        return {"cobertura": sum(cob) / len(cob), "cobertura_transferencia": sum(cob_t) / len(cob_t), "tareas": len(self.tareas)}

    def resumen(self) -> dict:
        return {"reglas": len(self.reglas), "tareas_registradas": len(self.tareas), "cambios_de_version": self.cambios,
                "universales": sorted(r for r, v in self.reglas.items() if len(v["comp"]) >= 2)}

    def guardar(self, ruta: str):
        json.dump({"reglas": self.reglas, "tareas": self.tareas, "cambios": self.cambios}, open(ruta, "w", encoding="utf-8"),
                  ensure_ascii=False)

    def cargar(self, ruta: str):
        d = json.load(open(ruta, encoding="utf-8"))
        self.reglas, self.tareas, self.cambios = d["reglas"], d["tareas"], d.get("cambios", 0)
        self.entrenar()


def texto_tarea(plantilla: str) -> str:
    """Rasgos observables de una tarea: dominio, descripción y firma (sin las reglas, que son lo que hay que predecir)."""
    from . import tasks as _tasks
    dom, fn, firma, descr, _ = _tasks.PLANTILLAS[plantilla]
    return "%s %s %s" % (dom, descr, firma)
