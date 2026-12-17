# -*- coding: utf-8 -*-
"""Ejecución del experimento: flujo de tareas por ciclos, sueño entre ciclos y sondeos sin aprendizaje.

Para cada semilla y condición: se repite EL MISMO flujo de tareas (diseño pareado). Tras cada ciclo el agente
«duerme» (consolida en expertos, en CPU, sin usar el modelo grande). En ciclos de sondeo se miden tareas ya vistas
y tareas de transferencia (plantillas nunca vistas) con el aprendizaje desactivado. En el ciclo `deriva_ciclo`
el mundo cambia (reglas R5/R7 distintas) para medir memoria obsoleta.
"""
from __future__ import annotations

import json
import os
import shutil
import tempfile
import time
import traceback
import zlib
from typing import Callable, Dict, List, Optional

from . import tasks
from .agent import Agente
from .memory import Memoria, CONDICIONES

DEFECTO = {
    "semillas": [1],
    "condiciones": ["C0", "C1", "C2", "C3", "C4"],
    "tareas_por_ciclo": 5,
    "sondeo_en_ciclos": [2, 4, 6],
    "sondeo_visto_n": 10,
    "sondeo_transf_n": 4,
    "deriva_ciclo": 5,            # a partir de este ciclo el mundo es el 2; null = sin deriva
    "max_turnos": 5,
    "timeout_pruebas_s": 20,
    "guardar_transcripciones": True,
    "flujo_n": 30,                # nº de tareas del flujo (máx. 30)
}


def _semilla_tarea(seed: int, tid: str) -> int:
    return (seed * 100003 + zlib.crc32(tid.encode())) % (2 ** 31)


class Ejecutor:
    def __init__(self, cfg: dict, salida: str, fabrica_llm: Callable[[int, str], object], sandbox, log=print):
        self.cfg = {**DEFECTO, **cfg.get("experimento", {})}
        self.mem_cfg = cfg.get("memoria", {})
        self.salida, self.fabrica, self.sandbox, self.log = salida, fabrica_llm, sandbox, log
        os.makedirs(salida, exist_ok=True)
        self.f_filas = os.path.join(salida, "filas.jsonl")
        self.f_suenos = os.path.join(salida, "suenos.jsonl")
        self.f_ckpt = os.path.join(salida, "puntos_control.json")
        self.ckpt = json.load(open(self.f_ckpt, encoding="utf-8")) if os.path.exists(self.f_ckpt) else {}

    def _anadir(self, ruta, d):
        with open(ruta, "a", encoding="utf-8") as f:
            f.write(json.dumps(d, ensure_ascii=False) + "\n")

    def _guardar_ckpt(self, clave, ciclo):
        self.ckpt[clave] = ciclo
        json.dump(self.ckpt, open(self.f_ckpt, "w", encoding="utf-8"), indent=1)

    def total_tareas_estimado(self) -> int:
        c = self.cfg
        n_stream = min(30, c["flujo_n"])
        ciclos = -(-n_stream // c["tareas_por_ciclo"])
        sond = len(c["sondeo_en_ciclos"]) * (c["sondeo_visto_n"] + c["sondeo_transf_n"])
        return len(c["semillas"]) * len(c["condiciones"]) * (n_stream + sond)

    def correr(self):
        c = self.cfg
        for seed in c["semillas"]:
            suite = tasks.generar_suite(seed)
            flujo = suite["flujo"][: c["flujo_n"]]
            tpc = c["tareas_por_ciclo"]
            ciclos = [flujo[i:i + tpc] for i in range(0, len(flujo), tpc)]
            primera_vez: Dict[str, int] = {}
            vistas_por_ciclo: List[Dict[str, int]] = []
            acum: Dict[str, int] = {}
            for ci, lote in enumerate(ciclos, 1):
                for t in lote:
                    for r in t.reglas:
                        acum.setdefault(r, ci)
                vistas_por_ciclo.append(dict(acum))
            for cond in c["condiciones"]:
                if cond not in CONDICIONES:
                    raise ValueError("Condición desconocida: %s" % cond)
                self._correr_condicion(seed, cond, suite, ciclos, vistas_por_ciclo)

    def _mundo(self, ciclo):
        d = self.cfg["deriva_ciclo"]
        return 2 if (d is not None and ciclo >= d) else 1

    def _correr_condicion(self, seed, cond, suite, ciclos, vistas):
        c = self.cfg
        clave = "%s_%s" % (seed, cond)
        hecho = self.ckpt.get(clave, 0)
        dmem = os.path.join(self.salida, "memoria", "semilla%s_%s" % (seed, cond))
        if hecho == 0 and os.path.exists(dmem):
            shutil.rmtree(dmem)               # sin punto de control: empezar limpio
        mem = None if cond == "C0" else Memoria(cond, dmem, self.mem_cfg, seed)
        if mem is not None and hecho:
            mem.consolidados = {a.id for a in mem.libreta.apuntes if a.verificado and a.ciclo <= hecho}
        llm = self.fabrica(seed, cond)
        agente = Agente(llm, self.sandbox, mem, c["max_turnos"], c["timeout_pruebas_s"], seed)
        tmp = tempfile.mkdtemp(prefix="drhen_agent_")
        try:
            for ci, lote in enumerate(ciclos, 1):
                if ci <= hecho:
                    continue
                mundo = self._mundo(ci)
                self.log("[semilla %s | %s | ciclo %d/%d | mundo %d] %d tareas" % (seed, cond, ci, len(ciclos), mundo, len(lote)))
                for t in lote:
                    self._tarea(agente, mem, t, tmp, seed, cond, ci, mundo, "flujo", True, vistas[ci - 1], ci)
                if mem is not None:
                    w0 = time.time()
                    info = mem.dormir(ci)
                    info.update({"semilla": seed, "cond": cond, "modelo_ocioso": True, "estado": mem.estado()})
                    self._anadir(self.f_suenos, info)
                if ci in c["sondeo_en_ciclos"]:
                    self._sondeos(agente, mem, suite, tmp, seed, cond, ci, mundo, vistas[ci - 1])
                self._guardar_ckpt(clave, ci)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    def _sondeos(self, agente, mem, suite, tmp, seed, cond, ci, mundo, vistas_ci):
        c = self.cfg
        for t in suite["sondeo_visto"][: c["sondeo_visto_n"]]:
            self._tarea(agente, mem, t, tmp, seed, cond, ci, mundo, "sondeo_visto", False, vistas_ci, ci)
        for t in suite["sondeo_transferencia"][: c["sondeo_transf_n"]]:
            self._tarea(agente, mem, t, tmp, seed, cond, ci, mundo, "sondeo_transf", False, vistas_ci, ci)

    def _tarea(self, agente, mem, t, tmp, seed, cond, ci, mundo, kind, aprender, vistas_ci, ciclo):
        d = os.path.join(tmp, "%s_%s_%s_%s" % (seed, cond, kind, t.id))
        agente.semilla = _semilla_tarea(seed, t.id)
        try:
            r = agente.resolver(t, d, mundo, aprender, ciclo)
        except Exception as e:                                   # un fallo de una tarea no mata el experimento
            self._anadir(os.path.join(self.salida, "errores.log.jsonl"),
                         {"semilla": seed, "cond": cond, "tarea": t.id, "error": repr(e), "traza": traceback.format_exc()[-1500:]})
            self.log("  ERROR en %s: %r" % (t.id, e))
            return
        sin_ver = [x for x in t.reglas if x not in vistas_ci]
        edades = [ci - vistas_ci[x] for x in t.reglas if x in vistas_ci]
        uso = (mem.ultimo_uso if mem is not None else {}) or {}
        fila = {
            "semilla": seed, "cond": cond, "tipo": kind, "ciclo": ci, "mundo": mundo, "tarea": t.id,
            "plantilla": t.plantilla, "dominio": t.dominio, "paso": r.paso, "turnos": r.turnos,
            "intentos": r.intentos_pruebas,
            "primer_intento": bool(r.paso and r.intentos_pruebas == 1), "turno_exito": r.turno_exito,
            "tokens_prompt": r.tokens_prompt, "tokens_gen": r.tokens_gen, "seg_modelo": round(r.seg_modelo, 3),
            "seg_pruebas": round(r.seg_pruebas, 3), "denegadas": r.denegadas, "sin_formato": r.sin_formato,
            "estaticos": r.estaticos, "estaticos_sintaxis": r.estaticos_sintaxis, "notas_modelo": r.notas_modelo, "consultas_notas": r.consultas_notas,
            "consultas_experto": r.consultas_experto, "tipo_fallo": r.tipo_fallo, "error": r.error,
            "reglas_fallo_final": (r.fallos_por_intento[-1] if r.fallos_por_intento else []),
            "reglas_requeridas": t.reglas, "reglas_sin_ver": sin_ver,
            "edad_max": (max(edades) if edades else None), "edad_min": (min(edades) if edades else None),
            "uso_notas": len(uso.get("notas", [])), "uso_hints": uso.get("hints", 0), "contexto_chars": r.contexto_chars,
        }
        self._anadir(self.f_filas, fila)
        if self.cfg["guardar_transcripciones"] and (not r.paso or kind == "flujo" and ci <= 1):
            carpeta = os.path.join(self.salida, "transcripciones")
            os.makedirs(carpeta, exist_ok=True)
            json.dump({"fila": fila, "mensajes": r.mensajes, "solucion": r.solucion},
                      open(os.path.join(carpeta, "s%s_%s_c%d_%s_%s.json" % (seed, cond, ci, kind, t.id)), "w", encoding="utf-8"),
                      ensure_ascii=False, indent=1)
        self.log("  %-14s %-13s %s  turnos=%d%s" % (t.id, kind, "OK " if r.paso else "FALLA", r.turnos,
                                                    ("  [%s]" % r.tipo_fallo) if not r.paso else ""))
