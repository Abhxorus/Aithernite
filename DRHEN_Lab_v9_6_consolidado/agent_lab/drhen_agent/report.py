# -*- coding: utf-8 -*-
"""Informe del laboratorio: Markdown + JSON + CSV, con estadística pareada y diagnóstico de problemas."""
from __future__ import annotations

import csv
import json
import os
import platform
import random
import shutil
import statistics as st
import subprocess
import sys
import time
from collections import Counter, defaultdict
from typing import Dict, List, Optional, Tuple

from .memory import CONDICIONES

ORDEN = ["C0", "C1", "C2", "C3", "C4", "C5", "C6"]


def leer_jsonl(ruta):
    if not os.path.exists(ruta):
        return []
    return [json.loads(l) for l in open(ruta, encoding="utf-8") if l.strip()]


def media(x):
    x = list(x)
    return sum(x) / len(x) if x else float("nan")


def fmt(x, d=3):
    return "—" if x is None or (isinstance(x, float) and x != x) else ("%.*f" % (d, x) if isinstance(x, float) else str(x))


def pct(x):
    return "—" if x is None or x != x else "%.0f%%" % (100 * x)


def bootstrap_ic(difs: List[float], n=2000, semilla=12345) -> Tuple[float, float, float]:
    if not difs:
        return float("nan"), float("nan"), float("nan")
    rng = random.Random(semilla)
    m = media(difs)
    bs = sorted(media(rng.choices(difs, k=len(difs))) for _ in range(n))
    return m, bs[int(0.025 * n)], bs[int(0.975 * n) - 1]


def pareadas(filas, a, b, tipo, metrica) -> List[float]:
    """Diferencias (a − b) por pareja (semilla, tarea, ciclo) para la métrica indicada."""
    da = {(f["semilla"], f["tarea"], f["ciclo"]): f for f in filas if f["cond"] == a and f["tipo"] == tipo}
    db = {(f["semilla"], f["tarea"], f["ciclo"]): f for f in filas if f["cond"] == b and f["tipo"] == tipo}
    out = []
    for k in da.keys() & db.keys():
        x, y = da[k][metrica], db[k][metrica]
        if x is None or y is None:
            continue
        out.append(float(x) - float(y))
    return out


def entorno(cfg: dict, simulado: bool) -> dict:
    e = {"fecha": time.strftime("%Y-%m-%d %H:%M:%S"), "sistema": platform.platform(), "python": sys.version.split()[0],
         "cpu": platform.processor() or platform.machine(), "simulado": simulado, "modelo": cfg.get("modelo", {}),
         "sandbox": cfg.get("sandbox", {})}
    try:
        import os as _os
        e["cpu_logicas"] = _os.cpu_count()
    except Exception:
        pass
    smi = shutil.which("nvidia-smi")
    if smi:
        try:
            q = subprocess.run([smi, "--query-gpu=name,memory.total,memory.used,driver_version", "--format=csv,noheader"],
                               capture_output=True, timeout=10)
            e["gpu"] = q.stdout.decode("utf-8", "replace").strip()
        except Exception as ex:
            e["gpu"] = "error: %s" % ex
    else:
        e["gpu"] = "nvidia-smi no encontrado"
    return e


def resumen_cond(filas, tipo):
    out = {}
    for cond in ORDEN:
        fs = [f for f in filas if f["cond"] == cond and f["tipo"] == tipo]
        if not fs:
            continue
        ok = [f for f in fs if f["paso"]]
        out[cond] = {
            "n": len(fs), "exito": media(f["paso"] for f in fs), "primer_intento": media(f["primer_intento"] for f in fs),
            "turnos_medios": media(f["turnos"] for f in fs),
            "turnos_en_exito": media(f["turnos"] for f in ok) if ok else None,
            "tokens_gen": media(f["tokens_gen"] for f in fs), "tokens_prompt": media(f["tokens_prompt"] for f in fs),
            "seg_modelo": media(f["seg_modelo"] for f in fs), "contexto_chars": media(f["contexto_chars"] for f in fs),
            "denegadas": sum(f["denegadas"] for f in fs), "sin_formato": sum(f["sin_formato"] for f in fs),
        }
    return out


def comparaciones(filas, tipo, metrica):
    pares = [("C1", "C0"), ("C2", "C0"), ("C3", "C0"), ("C3", "C1"), ("C3", "C2"), ("C2", "C4"),
             ("C5", "C0"), ("C6", "C0"), ("C5", "C1"), ("C6", "C1"), ("C5", "C3")]
    out = []
    for a, b in pares:
        d = pareadas(filas, a, b, tipo, metrica)
        if not d:
            continue
        m, lo, hi = bootstrap_ic(d)
        n_pos, n_neg = sum(1 for x in d if x > 0), sum(1 for x in d if x < 0)
        out.append({"a": a, "b": b, "n": len(d), "dif": m, "lo": lo, "hi": hi, "mejor": n_pos, "peor": n_neg,
                    "veredicto": ("a mejor que b" if lo > 0 else "a peor que b" if hi < 0 else "sin diferencia demostrable")})
    return out


def por_horizonte(filas, tipo):
    """Éxito de los sondeos según cuándo se midieron (ciclo) — corto/medio/largo plazo del experimento."""
    ciclos = sorted({f["ciclo"] for f in filas if f["tipo"] == tipo})
    out = {}
    for cond in ORDEN:
        for ci in ciclos:
            fs = [f for f in filas if f["cond"] == cond and f["tipo"] == tipo and f["ciclo"] == ci]
            if fs:
                out[(cond, ci)] = (media(f["primer_intento"] for f in fs), media(f["paso"] for f in fs), len(fs))
    return ciclos, out


def por_edad(filas, tipo="sondeo_visto"):
    def cubo(f):
        if f["reglas_sin_ver"]:
            return "regla nunca vista"
        e = f["edad_max"]
        return "edad 0-1 ciclos" if e is not None and e <= 1 else "edad 2-3 ciclos" if e is not None and e <= 3 else "edad 4+ ciclos"
    res = defaultdict(list)
    for f in filas:
        if f["tipo"] == tipo:
            res[(f["cond"], cubo(f))].append(f["primer_intento"])
    return res


def diagnostico(filas, suenos, errores, cfg, simulado) -> List[str]:
    p: List[str] = []
    if not filas:
        return ["No hay filas de resultados: el experimento no llegó a ejecutar tareas."]
    n = len(filas)
    sf = sum(f["sin_formato"] for f in filas)
    if sf / n > 0.5:
        p.append("**Formato:** el modelo incumple el formato de acciones en %.1f respuestas por tarea. Un modelo pequeño o con "
                 "cuantización muy agresiva suele fallar aquí. Prueba un modelo «coder» o «instruct» mayor, o baja la temperatura a 0.1." % (sf / n))
    err = [f for f in filas if f["error"]]
    if err:
        c = Counter(f["error"][:90] for f in err).most_common(3)
        p.append("**Entorno/modelo:** %d tareas con error (%s). Revisa «doctor» y el servidor del modelo." % (len(err), "; ".join("%s ×%d" % x for x in c)))
    if errores:
        p.append("**Excepciones del laboratorio:** %d (ver errores.log.jsonl). Envíamelo: son fallos del código, no del modelo." % len(errores))
    est = sum(f["estaticos"] for f in filas)
    if est:
        sx = sum(f.get("estaticos_sintaxis", 0) for f in filas)
        p.append("**Revisión estática:** %d intentos de código rechazados antes de ejecutarse: %d por errores de sintaxis del modelo, "
                 "%d por imports o nombres no permitidos." % (est, sx, est - sx))
    den = sum(f["denegadas"] for f in filas)
    if den / n > 0.3:
        p.append("**Herramientas denegadas:** %.2f por tarea. El modelo intenta leer tests/ o escribir otros archivos; es esperable en modelos pequeños, pero mide ruido." % (den / n))
    tmo = [f for f in filas if f["tipo_fallo"] == "entorno/modelo"]
    if tmo:
        p.append("**Tiempos:** %d tareas fallaron por servidor/tiempo de espera. Reduce `max_tokens` o usa un modelo más pequeño." % len(tmo))
    base = [f for f in filas if f["cond"] == "C0" and f["tipo"] == "flujo"]
    if base:
        ex = media(f["paso"] for f in base)
        if ex > 0.97:
            p.append("**Techo:** sin memoria el modelo ya resuelve ~%s de las tareas; la memoria no puede mostrar mejora. Usa un modelo más pequeño o más reglas." % pct(ex))
        if ex < 0.03:
            p.append("**Suelo:** sin memoria el modelo no resuelve casi nada (%s); tampoco se medirá efecto. Usa un modelo mayor o sube `max_turnos`." % pct(ex))
    tps = [f["tokens_gen"] / f["seg_modelo"] for f in filas if f["seg_modelo"] > 0.5 and f["tokens_gen"] > 20]
    if tps and not simulado:
        p.append("**Velocidad medida:** ~%.1f tokens/s de generación (mediana). Si es < 8, el modelo probablemente se desborda a RAM del sistema: elige uno más pequeño." % st.median(tps))
    return p or ["Sin problemas técnicos detectados por las comprobaciones automáticas."]


def generar_informe(salida: str, cfg: dict, simulado: bool, etiqueta: str = "") -> str:
    filas = leer_jsonl(os.path.join(salida, "filas.jsonl"))
    suenos = leer_jsonl(os.path.join(salida, "suenos.jsonl"))
    errores = leer_jsonl(os.path.join(salida, "errores.log.jsonl"))
    env = entorno(cfg, simulado)
    json.dump(env, open(os.path.join(salida, "entorno.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    L: List[str] = []
    w = L.append
    w("# Informe del Laboratorio de Agente con Memoria — D.R.H.E.N.")
    w("")
    if simulado:
        w("> ⚠️ **EJECUCIÓN SIMULADA.** Se usó un modelo falso (MockLLM) para probar la tubería. Los números NO dicen nada sobre "
          "memoria ni sobre modelos reales; solo demuestran que el laboratorio funciona de extremo a extremo.")
        w("")
    w("Generado: %s  ·  filas: %d  ·  sueños: %d  ·  excepciones: %d" % (env["fecha"], len(filas), len(suenos), len(errores)))
    w("")
    w("## 1. Entorno")
    m = cfg.get("modelo", {})
    w("- Modelo: `%s` (%s) · temperatura %s · max_tokens %s" % (m.get("nombre", "?"), m.get("base_url", "?"), m.get("temperatura", "?"), m.get("max_tokens", "?")))
    w("- Sandbox: %s · Sistema: %s · Python %s · GPU: %s" % (cfg.get("sandbox", {}).get("modo", "?"), env["sistema"], env["python"], env["gpu"]))
    ex = cfg.get("experimento", {})
    w("- Diseño: semillas %s · condiciones %s · %s tareas/ciclo · sondeos en ciclos %s · deriva del mundo en ciclo %s · máx. %s turnos"
      % (ex.get("semillas"), ex.get("condiciones"), ex.get("tareas_por_ciclo"), ex.get("sondeo_en_ciclos"), ex.get("deriva_ciclo"), ex.get("max_turnos")))
    w("")
    w("## 2. Diagnóstico automático")
    for d in diagnostico(filas, suenos, errores, cfg, simulado):
        w("- " + d)
    w("")
    nn = max((len([f for f in filas if f["cond"] == c and f["tipo"] == "flujo"]) for c in ORDEN), default=0)
    w("## 3. Flujo de trabajo (aprendiendo)")
    w("| Condición | n | Éxito | 1.er intento | Turnos | Turnos (éxitos) | Tokens gen. | Tokens prompt | s modelo | Contexto (car.) |")
    w("|---|---|---|---|---|---|---|---|---|---|")
    for c, r in resumen_cond(filas, "flujo").items():
        w("| %s %s | %d | %s | %s | %s | %s | %s | %s | %s | %s |" % (c, CONDICIONES[c]["nombre"], r["n"], pct(r["exito"]), pct(r["primer_intento"]),
          fmt(r["turnos_medios"], 2), fmt(r["turnos_en_exito"], 2), fmt(r["tokens_gen"], 0), fmt(r["tokens_prompt"], 0), fmt(r["seg_modelo"], 1), fmt(r["contexto_chars"], 0)))
    w("")
    w("Diferencias pareadas en **acierto al primer intento** (a − b, IC 95 % por bootstrap sobre parejas semilla×tarea):")
    w("")
    w("| Comparación | parejas | diferencia | IC 95 % | a mejor / peor | Lectura |")
    w("|---|---|---|---|---|---|")
    for c in comparaciones(filas, "flujo", "primer_intento"):
        w("| %s − %s | %d | %+.3f | [%+.3f, %+.3f] | %d / %d | %s |" % (c["a"], c["b"], c["n"], c["dif"], c["lo"], c["hi"], c["mejor"], c["peor"], c["veredicto"]))
    w("")
    w("Con modelos pequeños el acierto al primer intento suele ser 0 en todas las condiciones; por eso también se comparan el "
      "**éxito final** y los **intentos** (negativo = menos intentos):")
    w("")
    w("| Métrica | Comparación | parejas | diferencia | IC 95 % | Lectura |")
    w("|---|---|---|---|---|---|")
    for met, nombre in (("paso", "éxito final"), ("intentos", "intentos")):
        for c in comparaciones(filas, "flujo", met):
            w("| %s | %s − %s | %d | %+.3f | [%+.3f, %+.3f] | %s |" % (nombre, c["a"], c["b"], c["n"], c["dif"], c["lo"], c["hi"], c["veredicto"]))
    w("")
    for tipo, titulo in (("sondeo_visto", "4. Memoria sobre tareas vistas (sin aprender)"), ("sondeo_transf", "5. Transferencia a plantillas nunca vistas (sin aprender)")):
        w("## " + titulo)
        ciclos, h = por_horizonte(filas, tipo)
        if not ciclos:
            w("_Sin datos._")
            w("")
            continue
        w("Acierto al primer intento (éxito final entre paréntesis) según el ciclo en que se midió. El primer sondeo = corto plazo, el último = largo plazo.")
        w("")
        w("| Condición | " + " | ".join("ciclo %d" % c for c in ciclos) + " |")
        w("|---|" + "---|" * len(ciclos))
        for cond in ORDEN:
            if any((cond, c) in h for c in ciclos):
                w("| %s | " % cond + " | ".join(("%s (%s)" % (pct(h[(cond, c)][0]), pct(h[(cond, c)][1]))) if (cond, c) in h else "—" for c in ciclos) + " |")
        w("")
        cmp_ = comparaciones(filas, tipo, "primer_intento")
        if cmp_:
            w("| Comparación | parejas | diferencia | IC 95 % | Lectura |")
            w("|---|---|---|---|---|")
            for c in cmp_:
                w("| %s − %s | %d | %+.3f | [%+.3f, %+.3f] | %s |" % (c["a"], c["b"], c["n"], c["dif"], c["lo"], c["hi"], c["veredicto"]))
            w("")
    edad = por_edad(filas)
    if edad:
        w("## 6. Acierto según la antigüedad de lo que se necesitaba recordar")
        cubos = ["edad 0-1 ciclos", "edad 2-3 ciclos", "edad 4+ ciclos", "regla nunca vista"]
        w("| Condición | " + " | ".join(cubos) + " |")
        w("|---|" + "---|" * len(cubos))
        for cond in ORDEN:
            if any((cond, c) in edad for c in cubos):
                w("| %s | " % cond + " | ".join(("%s (n=%d)" % (pct(media(edad[(cond, c)])), len(edad[(cond, c)]))) if (cond, c) in edad else "—" for c in cubos) + " |")
        w("")
    w("## 7. Sueño: coste y salud de los expertos")
    if suenos:
        por = defaultdict(list)
        for s in suenos:
            por[s["cond"]].append(s)
        w("| Condición | sueños | apuntes consolidados | CPU total (s) | pared total (s) | refuerzos | fidelidad (expertos v1) o cobertura de reglas (v2) en la última auditoría |")
        w("|---|---|---|---|---|---|---|")
        for cond in ORDEN:
            ss = por.get(cond)
            if not ss:
                continue
            ult = [a["fidelidad"] for a in ss[-1]["auditorias"]]
            tr = [a["cobertura_transferencia"] for a in ss[-1]["auditorias"] if "cobertura_transferencia" in a]
            w("| %s | %d | %d | %.2f | %.2f | %d | %s |" % (cond, len(ss), sum(s["nuevos"] for s in ss), sum(s["cpu_seg"] for s in ss),
              sum(s["pared_seg"] for s in ss), sum(s["refuerzos"] for s in ss),
              (pct(media(ult)) if ult else "—") + ((" (transferencia %s)" % pct(media(tr))) if tr else "")))
        sm = sum(f["seg_modelo"] for f in filas)
        sc = sum(s["cpu_seg"] for s in suenos)
        w("")
        w("El modelo grande estuvo ocioso durante los sueños (secuencial por diseño). Tiempo de modelo en tareas: %.0f s; CPU de consolidación: %.2f s "
          "(%.2f %% del tiempo de modelo)." % (sm, sc, 100 * sc / sm if sm else 0))
        ev = Counter()
        for s in suenos:
            for a in s["auditorias"]:
                if a["fidelidad"] < 0.85:
                    ev[s["cond"]] += 1
        if ev:
            w("Auditorías con fidelidad < 85 %%: %s." % dict(ev))
        ult = {}
        for s in suenos:
            ult[s["cond"]] = s["estado"]
        for cond, e in ult.items():
            w("- %s al final: %d apuntes (%d verificados); expertos: %s; pistas descartadas por contraste: %d" % (cond, e["apuntes"], e["verificados"], e["expertos"], e["descartes_contraste"]))
    else:
        w("_Sin sueños registrados._")
    w("")
    w("## 8. Tipos de fallo (tareas no resueltas)")
    tf = defaultdict(Counter)
    for f in filas:
        if not f["paso"]:
            tf[f["cond"]][f["tipo_fallo"] or "?"] += 1
    if tf:
        w("| Condición | " + " | ".join(sorted({k for c in tf.values() for k in c})) + " |")
        ks = sorted({k for c in tf.values() for k in c})
        w("|---|" + "---|" * len(ks))
        for cond in ORDEN:
            if cond in tf:
                w("| %s | " % cond + " | ".join(str(tf[cond][k]) for k in ks) + " |")
        rf = Counter(r for f in filas if not f["paso"] for r in f["reglas_fallo_final"])
        if rf:
            w("")
            w("Reglas que más quedan sin cumplirse: " + ", ".join("%s ×%d" % x for x in rf.most_common(6)))
    else:
        w("Todas las tareas se resolvieron.")
    w("")
    w("## 9. Lectura honesta")
    n_semillas = len({f["semilla"] for f in filas})
    w("- Semillas: %d. Con pocas semillas y pocas tareas los intervalos son anchos: una «diferencia demostrable» exige que el IC no cruce 0." % n_semillas)
    c4 = [c for c in comparaciones(filas, "flujo", "primer_intento") if (c["a"], c["b"]) == ("C2", "C4")]
    if c4 and c4[0]["veredicto"] == "sin diferencia demostrable":
        w("- C2 no se distingue del placebo C4: con estos datos NO se puede afirmar que el contenido de los expertos aporte algo.")
    if simulado:
        w("- Esta ejecución es simulada: ignora todas las conclusiones de memoria.")
    w("- El mundo «Zafiro» es sintético y las reglas son pocas: los resultados no se generalizan a programación real sin más experimentos.")
    w("- Un acierto no implica que el modelo «entendió» la regla: puede haberla copiado del mensaje de fallo. Por eso se mide el primer intento.")
    texto = "\n".join(L) + "\n"
    open(os.path.join(salida, "informe.md"), "w", encoding="utf-8").write(texto)
    # CSV de filas
    if filas:
        cols = list(filas[0].keys())
        with open(os.path.join(salida, "filas.csv"), "w", newline="", encoding="utf-8") as f:
            wr = csv.DictWriter(f, fieldnames=cols)
            wr.writeheader()
            for r in filas:
                wr.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v) for k, v in r.items()})
    json.dump({"flujo": resumen_cond(filas, "flujo"), "sondeo_visto": resumen_cond(filas, "sondeo_visto"),
               "sondeo_transf": resumen_cond(filas, "sondeo_transf"),
               "comparaciones": {t: comparaciones(filas, t, "primer_intento") for t in ("flujo", "sondeo_visto", "sondeo_transf")},
               "diagnostico": diagnostico(filas, suenos, errores, cfg, simulado), "simulado": simulado},
              open(os.path.join(salida, "informe.json"), "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    # revisión: qué enviarme
    R = ["# Qué enviarme si algo falla", "",
         "1. `informe.md` y `entorno.json` (siempre).",
         "2. `errores.log.jsonl` si existe (son fallos del laboratorio).",
         "3. Dos o tres archivos de `transcripciones/` de tareas fallidas (muestran lo que vio y respondió el modelo).",
         "4. La salida de `doctor` si el modelo no conecta.", "", "## Transcripciones sugeridas (tareas fallidas más frecuentes)"]
    fall = Counter((f["cond"], f["tarea"]) for f in filas if not f["paso"])
    for (c, t), n in fall.most_common(8):
        R.append("- %s · %s (×%d)" % (c, t, n))
    open(os.path.join(salida, "revision.md"), "w", encoding="utf-8").write("\n".join(R) + "\n")
    return texto
