# -*- coding: utf-8 -*-
"""Línea de órdenes del laboratorio: doctor · selftest · tareas · plan · run · informe · empaquetar."""
from __future__ import annotations

import argparse
import copy
import json
import os
import platform
import shutil
import sys
import tempfile
import time
import zipfile

from . import tasks, report, runner
from .llm import ClienteOpenAI, MockLLM, LLMError
from .sandbox import crear_sandbox, LocalSandbox, DockerSandbox

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRESETS = {
    "humo": {"condiciones": ["C3"], "flujo_n": 3, "tareas_por_ciclo": 3, "sondeo_en_ciclos": [1], "sondeo_visto_n": 2,
             "sondeo_transf_n": 1, "deriva_ciclo": None},
    "rapido": {"condiciones": ["C0", "C1", "C5", "C6"], "flujo_n": 10, "tareas_por_ciclo": 5, "sondeo_en_ciclos": [2],
               "sondeo_visto_n": 4, "sondeo_transf_n": 4, "deriva_ciclo": None},
    "medio": {"flujo_n": 30, "tareas_por_ciclo": 5, "sondeo_en_ciclos": [2, 4, 6], "sondeo_visto_n": 5, "sondeo_transf_n": 4, "deriva_ciclo": 5},
    "completo": {},
}


def cargar_cfg(ruta: str) -> dict:
    if not os.path.exists(ruta):
        alt = os.path.join(RAIZ, "config", ruta if ruta.endswith(".json") else ruta + ".json")
        ruta = alt if os.path.exists(alt) else ruta
    return json.load(open(ruta, encoding="utf-8"))


def ram_gb():
    try:
        if os.name == "nt":
            import ctypes

            class MS(ctypes.Structure):
                _fields_ = [("l", ctypes.c_ulong), ("m", ctypes.c_ulong), ("tf", ctypes.c_ulonglong), ("af", ctypes.c_ulonglong),
                            ("tp", ctypes.c_ulonglong), ("ap", ctypes.c_ulonglong), ("tv", ctypes.c_ulonglong), ("av", ctypes.c_ulonglong),
                            ("ae", ctypes.c_ulonglong)]
            m = MS()
            m.l = ctypes.sizeof(MS)
            ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
            return m.tf / 2 ** 30
        for l in open("/proc/meminfo", encoding="utf-8"):
            if l.startswith("MemTotal"):
                return int(l.split()[1]) / 2 ** 20
    except Exception:
        return None


def fabrica(cfg: dict, simulado: bool):
    if simulado or cfg["modelo"].get("base_url") == "mock":
        return lambda seed, cond: MockLLM(seed * 7 + sum(map(ord, cond)))
    m = cfg["modelo"]
    cli = ClienteOpenAI(m["base_url"], m["nombre"], m.get("temperatura", 0.2), m.get("max_tokens", 1200), m.get("timeout_s", 600),
                        extra=m.get("extra"), no_think=m.get("no_think", False))
    return lambda seed, cond: cli


def cmd_tareas(a):
    suite = tasks.generar_suite(a.semilla)
    sb = LocalSandbox()
    tmp = tempfile.mkdtemp()
    malos = 0
    try:
        for t in tasks.todas(suite):
            d = os.path.join(tmp, t.id)
            tasks.preparar_directorio(t, d)
            for mundo in (1, 2):
                open(os.path.join(d, "solution.py"), "w", encoding="utf-8").write(tasks.referencia_fuente((), v5=mundo, v7=mundo))
                if not sb.ejecutar(d, os.path.join(d, "tests"), mundo, 20).paso:
                    malos += 1
                    print("  la referencia FALLA:", t.id, "mundo", mundo)
            for regla in t.reglas:
                open(os.path.join(d, "solution.py"), "w", encoding="utf-8").write(tasks.referencia_fuente((regla,)))
                if regla not in sb.ejecutar(d, os.path.join(d, "tests"), 1, 20).reglas_falladas():
                    malos += 1
                    print("  no se detecta la regla", regla, "en", t.id)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
    print("Tareas: %d · problemas: %d" % (len(tasks.todas(suite)), malos))
    return 1 if malos else 0


def cmd_selftest(a):
    print("== Autoprueba del laboratorio (sin modelo, sin GPU) ==")
    r = cmd_tareas(argparse.Namespace(semilla=3))
    if r:
        return r
    cfg = cargar_cfg("simulado")
    cfg["experimento"].update(PRESETS["rapido"])
    cfg["experimento"]["condiciones"] = ["C0", "C1", "C2", "C3", "C4"]
    out = tempfile.mkdtemp(prefix="drhen_selftest_")
    try:
        ej = runner.Ejecutor(cfg, out, fabrica(cfg, True), LocalSandbox(), log=lambda *x: None)
        ej.correr()
        txt = report.generar_informe(out, cfg, True)
        ok = os.path.exists(os.path.join(out, "informe.md")) and "EJECUCIÓN SIMULADA" in txt
        n = sum(1 for _ in open(os.path.join(out, "filas.jsonl"), encoding="utf-8"))
        print("Ejecución simulada: %d filas, informe generado: %s" % (n, "sí" if ok else "NO"))
        return 0 if ok and n > 20 else 1
    finally:
        shutil.rmtree(out, ignore_errors=True)


def cmd_doctor(a):
    cfg = cargar_cfg(a.config)
    res = {"ok": True, "avisos": []}
    print("== Diagnóstico ==  perfil:", a.config)
    print("Sistema :", platform.platform(), "· Python", sys.version.split()[0])
    if sys.version_info < (3, 9):
        print("  ✗ Se necesita Python 3.9 o superior."); res["ok"] = False
    r = ram_gb()
    print("RAM     :", ("%.1f GB" % r) if r else "desconocida")
    e = report.entorno(cfg, False)
    print("GPU     :", e["gpu"])
    sbcfg = cfg["sandbox"]
    try:
        sb = crear_sandbox(sbcfg)
        okd, msg = sb.disponible()
        print("Sandbox : %s — %s" % (sb.nombre, msg))
        if not okd:
            print("  ✗ La caja de pruebas no está lista. Opciones: (1) instalar/arrancar Docker Desktop y ejecutar `docker pull %s`; "
                  "(2) --sin-docker (sin aislamiento; ver INSTRUCCIONES)." % sbcfg.get("imagen"))
            res["ok"] = False
    except ValueError as ex:
        print("  ✗", ex); res["ok"] = False
    if cfg["modelo"].get("base_url") == "mock":
        print("Modelo  : simulado (mock)")
    else:
        cli = fabrica(cfg, False)(0, "C0")
        print("Modelo  : %s en %s" % (cli.modelo, cli.base_url))
        c = cli.comprobar()
        print("  conexión:", c)
        if c != "OK":
            print("  ✗ Arranca Ollama (o llama-server) y descarga el modelo: `ollama pull %s`" % cli.modelo)
            res["ok"] = False
        else:
            try:
                # Calentamiento: la primera petición incluye la carga del modelo en la GPU y no mide la velocidad real.
                print("  cargando el modelo (la primera vez puede tardar hasta un minuto)...")
                t0 = time.time()
                cli.chat([{"role": "user", "content": "Responde solo: ok"}])
                print("  modelo cargado en %.1f s" % (time.time() - t0))
                t0 = time.time()
                rp = cli.chat([{"role": "user", "content": "Escribe una función Python suma(a, b) en un bloque ```python."}])
                dt = time.time() - t0
                tps = rp.tokens_gen / rp.segundos if rp.segundos and rp.tokens_gen else None
                print("  respuesta de prueba: %d tokens en %.1f s%s" % (rp.tokens_gen, dt, (" (%.1f tok/s)" % tps) if tps else ""))
                res["tok_s"] = tps
                if tps and tps < 8:
                    print("  ⚠ Velocidad baja: probablemente el modelo no cabe entero en VRAM. Prueba un modelo más pequeño.")
                    res["avisos"].append("velocidad baja")
                if "```" not in rp.texto:
                    print("  ⚠ El modelo no devolvió un bloque de código; revisa que sea un modelo «instruct/coder».")
            except LLMError as ex:
                print("  ✗", ex); res["ok"] = False
    print("\nResultado:", "TODO LISTO" if res["ok"] else "HAY PROBLEMAS (ver ✗ arriba)")
    return 0 if res["ok"] else 1


def aplicar_preset(cfg, nombre):
    cfg = copy.deepcopy(cfg)
    cfg["experimento"].update(PRESETS[nombre])
    return cfg


def cmd_plan(a):
    cfg = aplicar_preset(cargar_cfg(a.config), a.preset)
    ej = runner.Ejecutor(cfg, tempfile.mkdtemp(), fabrica(cfg, True), LocalSandbox(), log=lambda *x: None)
    n = ej.total_tareas_estimado()
    tps = a.tok_s
    llamadas = n * 2.8
    seg = llamadas * (a.tokens_por_llamada / tps + 3)
    print("Preset %s: %d tareas · ≈%d llamadas al modelo · estimado %.1f h a %.0f tok/s (≈%d tokens por llamada)" % (a.preset, n, llamadas, seg / 3600, tps, a.tokens_por_llamada))
    print("Es una estimación gruesa; el informe incluye los tiempos reales.")
    return 0


def cmd_run(a):
    cfg = aplicar_preset(cargar_cfg(a.config), a.preset)
    if a.semillas:
        cfg["experimento"]["semillas"] = [int(x) for x in a.semillas.split(",")]
    if a.condiciones:
        cfg["experimento"]["condiciones"] = a.condiciones.split(",")
    if a.sin_docker:
        cfg["sandbox"] = {"modo": "local", "permitir_sin_aislamiento": True}
        print("⚠ Modo SIN aislamiento: el código del modelo se ejecuta como subproceso en tu equipo (solo biblioteca estándar, revisión estática previa).")
    simulado = a.simulado or cfg["modelo"].get("base_url") == "mock"
    salida = a.salida or os.path.join(RAIZ, "resultados", time.strftime("%Y%m%d_%H%M%S") + ("_simulado" if simulado else ""))
    if not a.reanudar and os.path.exists(os.path.join(salida, "puntos_control.json")):
        print("Ya existe una ejecución en %s. Usa --reanudar para continuar o elige otra --salida." % salida)
        return 2
    sb = crear_sandbox(cfg["sandbox"])
    okd, msg = sb.disponible()
    if not okd:
        print("✗ Sandbox no disponible:", msg)
        return 1
    ej = runner.Ejecutor(cfg, salida, fabrica(cfg, simulado), sb)
    os.makedirs(salida, exist_ok=True)
    json.dump({**cfg, "_preset": a.preset}, open(os.path.join(salida, "config_usada.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("Preset %s · %d tareas estimadas · salida: %s" % (a.preset, ej.total_tareas_estimado(), salida))
    t0 = time.time()
    try:
        ej.correr()
    except KeyboardInterrupt:
        print("\nInterrumpido. Puedes continuar con --reanudar --salida %s (se retoma al último ciclo completo)." % salida)
    report.generar_informe(salida, cfg, simulado)
    print("\nListo en %.1f min. Informe: %s" % ((time.time() - t0) / 60, os.path.join(salida, "informe.md")))
    print("Para enviármelo: python -m drhen_agent empaquetar --salida \"%s\"" % salida)
    return 0


def cmd_informe(a):
    cfgf = os.path.join(a.salida, "config_usada.json")
    cfg = json.load(open(cfgf, encoding="utf-8")) if os.path.exists(cfgf) else cargar_cfg(a.config)
    simulado = cfg["modelo"].get("base_url") == "mock"
    report.generar_informe(a.salida, cfg, simulado)
    print("Informe regenerado en", os.path.join(a.salida, "informe.md"))
    return 0


def _ultima_salida():
    base = os.path.join(RAIZ, "resultados")
    if not os.path.isdir(base):
        return None
    ds = sorted(d for d in os.listdir(base) if os.path.isdir(os.path.join(base, d)) and not d.endswith("_simulado"))
    return os.path.join(base, ds[-1]) if ds else None


def cmd_empaquetar(a):
    s = a.salida or _ultima_salida()
    if not s or not os.path.isdir(s):
        print("No encuentro ninguna ejecución real en resultados/. Indica --salida.")
        return 1
    destino = os.path.join(s, "paquete_para_claude.zip")
    with zipfile.ZipFile(destino, "w", zipfile.ZIP_DEFLATED) as z:
        for n in ("informe.md", "informe.json", "entorno.json", "revision.md", "filas.csv", "suenos.jsonl", "errores.log.jsonl",
                  "config_usada.json", "puntos_control.json"):
            if os.path.exists(os.path.join(s, n)):
                z.write(os.path.join(s, n), n)
        tr = os.path.join(s, "transcripciones")
        if os.path.isdir(tr):
            for f in sorted(os.listdir(tr))[: a.max_transcripciones]:
                z.write(os.path.join(tr, f), "transcripciones/" + f)
    print("Paquete creado:", destino, "(%.1f KB)" % (os.path.getsize(destino) / 1024))
    return 0


def main(argv=None):
    p = argparse.ArgumentParser(prog="drhen_agent", description="Laboratorio de agente con memoria (D.R.H.E.N.)")
    sp = p.add_subparsers(dest="cmd", required=True)
    for n in ("doctor", "plan", "run"):
        q = sp.add_parser(n)
        q.add_argument("--config", default="laptop_4060_seguro")
        if n == "plan":
            q.add_argument("--preset", default="rapido", choices=list(PRESETS))
            q.add_argument("--tok-s", type=float, default=30.0)
            q.add_argument("--tokens-por-llamada", type=int, default=450)
        if n == "run":
            q.add_argument("--preset", default="humo", choices=list(PRESETS))
            q.add_argument("--salida")
            q.add_argument("--semillas")
            q.add_argument("--condiciones")
            q.add_argument("--reanudar", action="store_true")
            q.add_argument("--simulado", action="store_true")
            q.add_argument("--sin-docker", action="store_true")
    q = sp.add_parser("selftest")
    q = sp.add_parser("tareas")
    q.add_argument("--semilla", type=int, default=1)
    q = sp.add_parser("informe")
    q.add_argument("--salida", required=True)
    q.add_argument("--config", default="simulado")
    q = sp.add_parser("empaquetar")
    q.add_argument("--salida")
    q.add_argument("--max-transcripciones", type=int, default=12)
    a = p.parse_args(argv)
    return {"doctor": cmd_doctor, "selftest": cmd_selftest, "tareas": cmd_tareas, "plan": cmd_plan, "run": cmd_run,
            "informe": cmd_informe, "empaquetar": cmd_empaquetar}[a.cmd](a)
