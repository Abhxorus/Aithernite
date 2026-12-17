# -*- coding: utf-8 -*-
"""Memoria del agente según la condición experimental, con ciclo trabajo → sueño (consolidación).

Condiciones (brazos del experimento factorial):
  C0  sin memoria            : el modelo grande solo.
  C1  solo apuntes           : libreta con búsqueda BM25 (sin contraste: puede traer apuntes viejos y nuevos).
  C2  solo expertos          : memoria pequeña en CPU, consolidada en el sueño desde los apuntes verificados.
  C3  ambos con contraste    : apuntes + expertos; si chocan en una regla, ganan los apuntes verificados más recientes.
  C4  expertos placebo       : como C2, pero las pistas se barajan entre sí (control de «parece memoria»).
  C5  apuntes + expertos v2  : apuntes y expertos POR REGLA (rule_experts.py), con predictor de reglas por rasgos.
  C6  solo expertos v2       : solo los expertos por regla (para saber si aportan algo por sí mismos).
Los apuntes se guardan en todas las condiciones con memoria (son la fuente de verdad y alimentan el sueño),
pero solo se MUESTRAN al agente en C1 y C3. Los expertos solo se muestran en C2, C3 y C4.
"""
from __future__ import annotations

import os
import re
import time
from typing import Dict, List, Optional, Tuple

from . import tasks
from .experts import BancoExpertos
from .rule_experts import ExpertoReglas, texto_tarea
from .notes import LibretaApuntes

CONDICIONES = {
    "C0": {"nombre": "sin memoria", "notas": False, "expertos": False, "contraste": False, "placebo": False, "guarda": False},
    "C1": {"nombre": "solo apuntes", "notas": True, "expertos": False, "contraste": False, "placebo": False, "guarda": True},
    "C2": {"nombre": "solo expertos", "notas": False, "expertos": True, "contraste": False, "placebo": False, "guarda": True},
    "C3": {"nombre": "apuntes + expertos con contraste", "notas": True, "expertos": True, "contraste": True, "placebo": False, "guarda": True},
    "C4": {"nombre": "expertos placebo", "notas": False, "expertos": True, "contraste": False, "placebo": True, "guarda": True},
    "C5": {"nombre": "apuntes + expertos por regla", "notas": True, "expertos": True, "contraste": True, "placebo": False, "guarda": True, "v2": True},
    "C6": {"nombre": "solo expertos por regla", "notas": False, "expertos": True, "contraste": False, "placebo": False, "guarda": True, "v2": True},
}
_RE_PISTA = re.compile(r"^(R\d+):")


def consulta_de(tarea_id: str) -> Tuple[str, str]:
    plant = tarea_id.rsplit("_", 1)[0]
    dom, _, _, descr, _ = tasks.PLANTILLAS[plant]
    return dom, "zafiro componente %s %s %s" % (dom, plant, descr)


class Memoria:
    def __init__(self, condicion: str, directorio: str, cfg: dict, semilla: int = 0):
        if condicion not in CONDICIONES:
            raise ValueError("Condición desconocida: %s" % condicion)
        self.cond, self.c = condicion, CONDICIONES[condicion]
        self.cfg = cfg
        self.permite_notas, self.permite_expertos = self.c["notas"], self.c["expertos"]
        os.makedirs(directorio, exist_ok=True)
        self.dir = directorio
        self.libreta = LibretaApuntes(os.path.join(directorio, "apuntes.jsonl"))
        self.banco = BancoExpertos(cfg.get("dim", 1024), cfg.get("max_pistas", 16), cfg.get("pasadas", 3),
                                   cfg.get("umbral_fidelidad", 0.85), semilla, placebo=self.c["placebo"])
        self.v2 = bool(self.c.get("v2"))
        self.reglas = ExpertoReglas()
        self.necesarias: Dict[str, set] = {}
        ruta_r = os.path.join(directorio, "expertos_reglas.json")
        if self.v2 and os.path.exists(ruta_r):
            self.reglas.cargar(ruta_r)
        ruta_b = os.path.join(directorio, "expertos.json")
        if os.path.exists(ruta_b):
            self.banco.cargar(ruta_b)
        self.pend: Dict[str, List[str]] = {}      # tarea -> textos candidatos (fallos vistos)
        self.ids_tarea: Dict[str, List[int]] = {}
        self.consolidados: set = set()
        self.ultimo_uso: dict = {}
        self.contraste_descartes = 0
        self.k_notas, self.k_exp = cfg.get("k_notas", 4), cfg.get("k_expertos", 3)
        self.max_chars = cfg.get("contexto_max_chars", 1200)

    # ---------- lectura ----------
    def contexto_inicial(self, tarea, ciclo) -> str:
        dom, q = consulta_de(tarea.id)
        lineas, uso = [], {"notas": [], "hints": 0, "descartes": 0}
        notas = []
        if self.permite_notas:
            notas = self.libreta.buscar(q + " " + tarea.fn, self.k_notas * 5)
            if self.c["contraste"]:
                notas = self._dedupe_recientes(notas)
            notas = self._seleccionar(notas, tarea.plantilla)
            for a in notas:
                lineas.append("[apunte %d] %s" % (a.id, a.texto))
                uso["notas"].append(a.id)
        if self.permite_expertos and self.v2:
            reglas = self.reglas.recordar(tarea.plantilla, texto_tarea(tarea.plantilla))
            ya = set(re.findall(r"\b(R\d+):", "\n".join(lineas)))
            n = 0
            for _, rid, texto in reglas:
                if rid in ya:              # los apuntes ya la muestran: no repetir
                    continue
                lineas.append("[experto] %s: %s" % (rid, texto))
                n += 1
            uso["hints"] = n
        elif self.permite_expertos:
            hints = self.banco.recordar([dom, "general"], q, self.k_exp)
            if self.c["contraste"]:
                hints, desc = self._contrastar(hints)
                uso["descartes"] = desc
                self.contraste_descartes += desc
            for _, h in hints:
                lineas.append("[experto] %s" % h)
            uso["hints"] = len(hints)
        self.ultimo_uso = uso
        txt = "\n".join(lineas)
        return txt[: self.max_chars]

    def _seleccionar(self, notas, plantilla):
        """Quita reglas repetidas (la misma regla aprendida en varios componentes ocupaba varios huecos y dejaba fuera
        reglas necesarias; visto con qwen2.5:7b real) y da prioridad a los apuntes del mismo componente."""
        propias = [a for a in notas if a.texto.startswith("[%s]" % plantilla)]
        resto = [a for a in notas if not a.texto.startswith("[%s]" % plantilla)]
        out, vistas = [], set()
        for a in propias + resto:
            clave = _texto_regla(a.texto)
            if clave in vistas:
                continue
            vistas.add(clave)
            out.append(a)
            if len(out) >= self.k_notas:
                break
        return out

    def _dedupe_recientes(self, notas):
        mejor = {}
        sin = []
        for a in notas:
            if a.reglas and a.verificado:
                k = tuple(a.reglas)
                if k not in mejor or a.ciclo > mejor[k].ciclo or (a.ciclo == mejor[k].ciclo and a.id > mejor[k].id):
                    mejor[k] = a
            else:
                sin.append(a)
        res = list(mejor.values()) + sin
        res.sort(key=lambda a: a.id)
        return res

    def _contrastar(self, hints):
        """Los apuntes verificados mandan: si una pista del experto cita la misma regla que un apunte
        verificado MÁS RECIENTE con texto distinto, la pista se descarta."""
        out, desc = [], 0
        for sc, h in hints:
            m = _RE_PISTA.match(h)
            if m:
                rec = [a for a in self.libreta.apuntes if a.verificado and m.group(1) in a.reglas]
                if rec:
                    ult = max(rec, key=lambda a: (a.ciclo, a.id))
                    if _texto_regla(ult.texto) != h:
                        desc += 1
                        continue
            out.append((sc, h))
        return out, desc

    def buscar_notas(self, consulta, ciclo) -> str:
        r = self.libreta.buscar(consulta, self.k_notas * 5)
        if self.c["contraste"]:
            r = self._dedupe_recientes(r)
        r = self._seleccionar(r, "")
        return "\n".join("[apunte %d] %s" % (a.id, a.texto) for a in r)

    def consultar_experto(self, dominio, consulta, ciclo) -> str:
        if self.v2:
            return "\n".join("[experto] %s: %s" % (rid, t) for _, rid, t in self.reglas.recordar("", consulta))
        h = self.banco.recordar([dominio, "general"], consulta, self.k_exp)
        if self.c["contraste"]:
            h, d = self._contrastar(h)
            self.contraste_descartes += d
        return "\n".join("[experto] %s" % x for _, x in h)

    # ---------- escritura durante el trabajo ----------
    def observar_prueba(self, tarea, res, ciclo):
        if not self.c["guarda"]:
            return
        dom, _ = consulta_de(tarea.id)
        for regla, texto in res.violaciones:
            if regla.startswith("zf-"):
                m = re.search(r"Pista: (.*)$", texto)
                self.necesarias.setdefault(tarea.id, set()).add(regla[3:])
                if m:
                    n = regla[3:]
                    self.pend.setdefault(tarea.id, [])
                    cand = "%s: %s" % (n, m.group(1).strip())
                    if cand not in self.pend[tarea.id]:
                        self.pend[tarea.id].append(cand)

    def anotar_modelo(self, tarea, texto, ciclo):
        if not self.c["guarda"] or not texto.strip():
            return
        dom, _ = consulta_de(tarea.id)
        a = self.libreta.anadir(texto, dominio=dom, tarea=tarea.id, ciclo=ciclo, origen="agente")
        self.ids_tarea.setdefault(tarea.id, []).append(a.id)

    def cerrar_tarea(self, tarea, r, ciclo):
        if not self.c["guarda"]:
            return
        dom, _ = consulta_de(tarea.id)
        if self.v2:
            self.reglas.registrar_tarea(tarea.plantilla, texto_tarea(tarea.plantilla), self.necesarias.pop(tarea.id, set()))
        for cand in self.pend.pop(tarea.id, []):
            a = self.libreta.anadir("[%s] %s" % (tarea.id.rsplit("_", 1)[0], cand), dominio=dom, tarea=tarea.id,
                                    ciclo=ciclo, origen="prueba", verificado=r.paso)
            if r.paso:
                self.libreta.verificar(a.id)
        if r.paso:
            for i in self.ids_tarea.pop(tarea.id, []):
                self.libreta.verificar(i)
        else:
            self.ids_tarea.pop(tarea.id, None)

    # ---------- sueño ----------
    def dormir(self, ciclo: int) -> dict:
        """Consolida apuntes verificados nuevos en expertos, audita fidelidad contra los apuntes y crece si baja.
        Pensado para ejecutarse cuando el agente está ocioso (no en paralelo con el modelo grande)."""
        t0, w0 = time.process_time(), time.time()
        info = {"ciclo": ciclo, "nuevos": 0, "auditorias": [], "refuerzos": 0, "cpu_seg": 0.0, "pared_seg": 0.0}
        if not self.permite_expertos and not self.c["placebo"]:
            return info
        if self.v2:
            nuevos = [a for a in self.libreta.apuntes if a.verificado and a.id not in self.consolidados]
            for a in nuevos:
                for rid in a.reglas:
                    self.reglas.confirmar(rid, _texto_regla(a.texto), a.tarea.rsplit("_", 1)[0])
                self.consolidados.add(a.id)
            self.reglas.entrenar()
            au = self.reglas.auditar()
            info["nuevos"] = len(nuevos)
            if au["cobertura"] is not None:
                info["auditorias"].append({"dominio": "reglas", "n": au["tareas"], "fidelidad": round(au["cobertura"], 4),
                                           "cobertura_transferencia": round(au["cobertura_transferencia"], 4)})
            info["cpu_seg"] = round(time.process_time() - t0, 4)
            info["pared_seg"] = round(time.time() - w0, 4)
            self.reglas.guardar(os.path.join(self.dir, "expertos_reglas.json"))
            return info
        nuevos = [a for a in self.libreta.apuntes if a.verificado and a.id not in self.consolidados]
        por_dom: Dict[str, List[Tuple[str, str]]] = {}
        doms_de_regla: Dict[str, set] = {}
        for a in nuevos:
            _, q = consulta_de(a.tarea)
            h = _texto_regla(a.texto)
            por_dom.setdefault(a.dominio, []).append((q, h))
            for r in a.reglas:
                doms_de_regla.setdefault(r, set()).add(a.dominio)
        # reglas vistas en >=2 dominios -> experto «general»
        generales = []
        for a in nuevos:
            if any(len(doms_de_regla.get(r, ())) >= 2 for r in a.reglas):
                _, q = consulta_de(a.tarea)
                generales.append((q, _texto_regla(a.texto)))
        for dom, ej in por_dom.items():
            self.banco.consolidar(dom, ej, ciclo)
        if generales:
            self.banco.consolidar("general", generales, ciclo)
        info["nuevos"] = len(nuevos)
        for a in nuevos:
            self.consolidados.add(a.id)
        # auditoría contra TODOS los apuntes verificados (la fuente de verdad no se borra)
        verif: Dict[str, List[Tuple[str, str]]] = {}
        for a in self.libreta.apuntes:
            if a.verificado and a.reglas:
                _, q = consulta_de(a.tarea)
                verif.setdefault(a.dominio, []).append((q, _texto_regla(a.texto)))
        for dom, ej in verif.items():
            if not self.banco.dominios.get(dom):
                continue
            au = self.banco.auditar(dom, ej, ciclo)
            info["auditorias"].append({"dominio": dom, "n": au.n, "fidelidad": round(au.fidelidad, 4)})
            if au.fidelidad < self.banco.umbral and not self.c["placebo"]:
                self.banco.reforzar(dom, ej, self.cfg.get("pasadas_refuerzo", 3))
                info["refuerzos"] += 1
                self.banco.eventos.append({"ciclo": ciclo, "tipo": "refuerzo", "dominio": dom})
        info["cpu_seg"] = round(time.process_time() - t0, 4)
        info["pared_seg"] = round(time.time() - w0, 4)
        self.banco.guardar(os.path.join(self.dir, "expertos.json"))
        return info

    def estado(self) -> dict:
        return {"apuntes": len(self.libreta), "verificados": sum(1 for a in self.libreta.apuntes if a.verificado),
                "expertos": self.reglas.resumen() if self.v2 else self.banco.resumen(), "descartes_contraste": self.contraste_descartes}


def _texto_regla(texto: str) -> str:
    """Quita el prefijo «[plantilla] » de un apunte automático para obtener la pista a nivel de regla."""
    return re.sub(r"^\[[^\]]*\]\s*", "", texto)
