# -*- coding: utf-8 -*-
import json, os, shutil, sys, tempfile, threading, unittest
from http.server import BaseHTTPRequestHandler, HTTPServer

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from drhen_agent import tasks, sandbox, agent, notes, experts, memory, runner, report, llm, cli


def preparar(t, mundo=1, off=()):
    d = tempfile.mkdtemp()
    tasks.preparar_directorio(t, d)
    open(os.path.join(d, "solution.py"), "w", encoding="utf-8").write(tasks.referencia_fuente(off, v5=mundo, v7=mundo))
    return d


class TestZafiro(unittest.TestCase):
    def test_suite_tamanos(self):
        s = tasks.generar_suite(5)
        self.assertEqual((len(s["flujo"]), len(s["sondeo_visto"]), len(s["sondeo_transferencia"])), (30, 10, 4))

    def test_suite_determinista(self):
        a = [t.id for t in tasks.generar_suite(9)["flujo"]]
        self.assertEqual(a, [t.id for t in tasks.generar_suite(9)["flujo"]])

    def test_referencia_pasa_y_cada_regla_se_detecta(self):
        sb = sandbox.LocalSandbox()
        for t in tasks.todas(tasks.generar_suite(2)):
            d = preparar(t)
            self.assertTrue(sb.ejecutar(d, os.path.join(d, "tests"), 1, 20).paso, t.id)
            for r in t.reglas:
                open(os.path.join(d, "solution.py"), "w", encoding="utf-8").write(tasks.referencia_fuente((r,)))
                self.assertIn(r, sb.ejecutar(d, os.path.join(d, "tests"), 1, 20).reglas_falladas(), (t.id, r))
            shutil.rmtree(d)

    def test_mundo2_cambia_reglas(self):
        sb = sandbox.LocalSandbox()
        t = [x for x in tasks.generar_suite(2)["flujo"] if "R7" in x.reglas][0]
        d = preparar(t, mundo=1)
        self.assertFalse(sb.ejecutar(d, os.path.join(d, "tests"), 2, 20).paso)


class TestSandbox(unittest.TestCase):
    def test_estatico_rechaza(self):
        for codigo in ("import os\n", "import subprocess\n", "x = open('a')\n", "eval('1')\n",
                       "x = ().__class__.__bases__\n", "from os import path\n", "def f(:\n"):
            self.assertTrue(sandbox.revisar_estatico(codigo), codigo)

    def test_estatico_acepta(self):
        self.assertEqual(sandbox.revisar_estatico("import html\nimport re\ndef f(x):\n    return html.escape(x)\n"), [])

    def test_bucle_infinito_con_timeout(self):
        t = tasks.generar_suite(1)["flujo"][0]
        d = preparar(t)
        open(os.path.join(d, "solution.py"), "w", encoding="utf-8").write("def %s(*a, **k):\n    while True:\n        pass\n" % t.fn)
        r = sandbox.LocalSandbox().ejecutar(d, os.path.join(d, "tests"), 1, 2)
        self.assertFalse(r.paso)
        self.assertTrue(r.timeout or r.codigo_salida not in (0, None))

    def test_docker_argumentos(self):
        s = sandbox.DockerSandbox()
        a = s._argumentos("x", "/w", "/t", 1)
        for esperado in ("--network", "none", "--read-only", "--cap-drop", "ALL", "no-new-privileges", "--pids-limit"):
            self.assertIn(esperado, a)
        self.assertNotIn("docker.sock", " ".join(a))
        self.assertIn("/w:/work:ro", " ".join(a).replace("\\", "/"))

    def test_docker_entradas_invalidas(self):
        with self.assertRaises(ValueError):
            sandbox.DockerSandbox(imagen="x; rm -rf /")
        with self.assertRaises(ValueError):
            sandbox.DockerSandbox(memoria="lots")

    def test_local_exige_permiso(self):
        with self.assertRaises(ValueError):
            sandbox.crear_sandbox({"modo": "local"})
        self.assertEqual(sandbox.crear_sandbox({"modo": "local", "permitir_sin_aislamiento": True}).nombre, "local")


class TestAgente(unittest.TestCase):
    def test_parser(self):
        a = agent.parsear_accion("ACCION: escribir_archivo\nRUTA: solution.py\n```python\ndef f(): pass\n```\nFIN_ACCION")
        self.assertEqual((a["accion"], a["claves"]["RUTA"]), ("escribir_archivo", "solution.py"))
        self.assertEqual(agent.parsear_accion("```python\ndef f(): pass\n```")["accion"], "escribir_archivo")
        self.assertIsNone(agent.parsear_accion("hola"))
        # bloque sin cerrar antes de FIN_ACCION (visto con qwen2.5:7b real)
        a = agent.parsear_accion("ACCION: escribir_archivo\nRUTA: solution.py\n```python\ndef f():\n    return 1\nFIN_ACCION\n\nACCION: terminar\nFIN_ACCION")
        self.assertEqual(a["accion"], "escribir_archivo")
        self.assertEqual(a["claves"]["RUTA"], "solution.py")
        self.assertIn("return 1", a["codigo"])
        self.assertNotIn("FIN_ACCION", a["codigo"])
        self.assertTrue(a["bloque_sin_cerrar"])

    def test_parser_respuestas_reales_qwen(self):
        # FIN_ACCION antes del código y una segunda acción (visto con qwen2.5:7b real)
        t = "ACCION: escribir_archivo\nRUTA: solution.py\nFIN_ACCION\n\n```python\ndef f():\n    return 2\n```\n\nACCION: terminar\nFIN_ACCION"
        a = agent.parsear_accion(t)
        self.assertEqual(a["accion"], "escribir_archivo")
        self.assertIn("return 2", a["codigo"])
        self.assertEqual(agent.parsear_accion("ACCION: terminar\nFIN_ACCION")["accion"], "terminar")
        self.assertEqual(agent.parsear_accion("ACCION: buscar_notas\nCONSULTA: escapar\nFIN_ACCION")["claves"]["CONSULTA"], "escapar")

    def test_enunciado_muestra_formato_de_entrada(self):
        t = [x for x in tasks.todas(tasks.generar_suite(1)) if x.plantilla == "menu"][0]
        self.assertIn("Ejemplo de llamada", t.prompt)
        self.assertIn("'texto'", t.prompt)

    def _agente(self, mem=None, llm_=None, turnos=5):
        return agent.Agente(llm_ or llm.MockLLM(3, p_base=0.5), sandbox.LocalSandbox(), mem, turnos, 20, 1)

    def test_resuelve_con_mock(self):
        ag = self._agente()
        res = [ag.resolver(t, tempfile.mkdtemp(), 1, False, 1) for t in tasks.generar_suite(1)["flujo"][:4]]
        self.assertGreaterEqual(sum(r.paso for r in res), 3)

    def test_politica_deniega_tests_y_otras_rutas(self):
        class Malo:
            nombre = "malo"
            def __init__(s): s.n = 0
            def chat(s, m, semilla=None):
                s.n += 1
                txt = ["ACCION: leer_archivo\nRUTA: tests/zafiro_checks.py\nFIN_ACCION",
                       "ACCION: escribir_archivo\nRUTA: ../evil.py\n```python\nx=1\n```\nFIN_ACCION", "ACCION: terminar\nFIN_ACCION"][min(s.n - 1, 2)]
                return llm.Respuesta(txt)
        r = self._agente(llm_=Malo()).resolver(tasks.generar_suite(1)["flujo"][0], tempfile.mkdtemp(), 1, False, 1)
        self.assertEqual(r.denegadas, 2)
        self.assertFalse(r.paso)

    def test_codigo_peligroso_no_se_ejecuta(self):
        class Evil:
            nombre = "evil"
            def chat(s, m, semilla=None):
                return llm.Respuesta("ACCION: escribir_archivo\nRUTA: solution.py\n```python\nimport os\nos.system('echo hola')\n```\nFIN_ACCION")
        r = self._agente(llm_=Evil(), turnos=2).resolver(tasks.generar_suite(1)["flujo"][0], tempfile.mkdtemp(), 1, False, 1)
        self.assertGreaterEqual(r.estaticos, 1)
        self.assertEqual(r.tipo_fallo, "código_rechazado")


class TestNotasYExpertos(unittest.TestCase):
    def test_bm25_y_olvidar_dry_run(self):
        n = notes.LibretaApuntes(os.path.join(tempfile.mkdtemp(), "a.jsonl"))
        n.anadir("R9 escapar html en tarjetas"); n.anadir("R2 prefijo zf en clases")
        self.assertEqual(n.buscar("escapar html")[0].reglas, ["R9"])
        self.assertEqual(n.olvidar([1])["ejecutado"], False)
        self.assertEqual(len(n), 2)
        n.olvidar([1], ejecutar=True)
        self.assertEqual(len(n), 1)
        n2 = notes.LibretaApuntes(n.ruta)                      # persistencia con borrado
        self.assertEqual(len(n2), 1)

    def test_duplicados(self):
        n = notes.LibretaApuntes()
        n.anadir("misma"); n.anadir("misma")
        self.assertEqual(len(n), 1)

    def test_expertos_consolidan_auditan_y_crecen(self):
        b = experts.BancoExpertos(max_pistas=3, semilla=1)
        ej = [("tarjetas tarjeta escapar", "R9 a"), ("botones boton prefijo", "R2 b"), ("listas lista vacia", "R10 c"),
              ("galeria imagen alt", "R4 d"), ("formulario campo tipo", "R6 e")]
        b.consolidar("t", ej, 1)
        self.assertGreaterEqual(len(b.dominios["t"]), 2)
        self.assertTrue(any(e["tipo"] == "congelar_por_lleno" for e in b.eventos))
        self.assertGreaterEqual(b.auditar("t", ej, 1).fidelidad, 0.8)
        ruta = os.path.join(tempfile.mkdtemp(), "e.json"); b.guardar(ruta)
        b2 = experts.BancoExpertos(); b2.cargar(ruta)
        self.assertEqual(b.recordar(["t"], "tarjetas escapar", 1), b2.recordar(["t"], "tarjetas escapar", 1))

    def test_placebo_baja_fidelidad(self):
        ej = [("q%d palabra%d" % (i, i), "R%d pista%d" % (i, i)) for i in range(10)]
        real = experts.BancoExpertos(semilla=1); real.consolidar("t", ej, 1)
        plac = experts.BancoExpertos(semilla=1, placebo=True); plac.consolidar("t", ej, 1)
        self.assertGreater(real.auditar("t", ej, 1).fidelidad, plac.auditar("t", ej, 1).fidelidad + 0.4)


class TestMemoria(unittest.TestCase):
    class RP:
        def __init__(s, p, v): s.paso, s.violaciones = p, v

    def test_contraste_descarta_pista_obsoleta(self):
        m = memory.Memoria("C3", tempfile.mkdtemp(), {}, 1)
        t = tasks.generar_suite(1)["flujo"][0]
        v_old = [("zf-R7", "x | Pista: fecha con formato A")]
        m.observar_prueba(t, self.RP(False, v_old), 1); m.cerrar_tarea(t, self.RP(True, []), 1); m.dormir(1)
        v_new = [("zf-R7", "x | Pista: fecha con formato B")]
        m.observar_prueba(t, self.RP(False, v_new), 5); m.cerrar_tarea(t, self.RP(True, []), 5)
        ctx = m.contexto_inicial(t, 6)
        self.assertIn("formato B", ctx)
        self.assertNotIn("[experto] R7: fecha con formato A", ctx)
        self.assertGreaterEqual(m.contraste_descartes, 1)

    def test_c1_muestra_apuntes_viejos_y_nuevos_sin_contraste(self):
        m = memory.Memoria("C1", tempfile.mkdtemp(), {}, 1)
        t = tasks.generar_suite(1)["flujo"][0]
        for ci, txt in ((1, "A"), (5, "B")):
            m.observar_prueba(t, self.RP(False, [("zf-R7", "x | Pista: fecha formato %s" % txt)]), ci); m.cerrar_tarea(t, self.RP(True, []), ci)
        ctx = m.contexto_inicial(t, 6)
        self.assertIn("formato A", ctx); self.assertIn("formato B", ctx)

    def test_solo_expertos_no_muestra_apuntes(self):
        m = memory.Memoria("C2", tempfile.mkdtemp(), {}, 1)
        t = tasks.generar_suite(1)["flujo"][0]
        m.observar_prueba(t, self.RP(False, [("zf-R9", "x | Pista: escapa")]), 1); m.cerrar_tarea(t, self.RP(True, []), 1); m.dormir(1)
        self.assertNotIn("[apunte", m.contexto_inicial(t, 2))
        self.assertIn("[experto", m.contexto_inicial(t, 2))

    def test_apuntes_no_verificados_no_se_consolidan(self):
        m = memory.Memoria("C3", tempfile.mkdtemp(), {}, 1)
        t = tasks.generar_suite(1)["flujo"][0]
        m.observar_prueba(t, self.RP(False, [("zf-R9", "x | Pista: escapa")]), 1); m.cerrar_tarea(t, self.RP(False, []), 1)
        self.assertEqual(m.dormir(1)["nuevos"], 0)


class _Falso(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_GET(self):
        self.send_response(200); self.end_headers(); self.wfile.write(json.dumps({"data": [{"id": "falso"}]}).encode())
    def do_POST(self):
        n = int(self.headers["Content-Length"]); cuerpo = json.loads(self.rfile.read(n))
        ult = cuerpo["messages"][-1]["content"]
        fn = tasks.PLANTILLAS["tarjeta"][1]
        txt = "<think>pensando...</think>ACCION: escribir_archivo\nRUTA: solution.py\n```python\n%s\n```\nFIN_ACCION" % tasks.referencia_fuente(())
        self.send_response(200); self.send_header("Content-Type", "application/json"); self.end_headers()
        self.wfile.write(json.dumps({"choices": [{"message": {"content": txt}}], "usage": {"prompt_tokens": 10, "completion_tokens": 20}}).encode())


class TestHTTP(unittest.TestCase):
    def test_cliente_openai_contra_servidor_falso(self):
        srv = HTTPServer(("127.0.0.1", 0), _Falso); threading.Thread(target=srv.serve_forever, daemon=True).start()
        try:
            c = llm.ClienteOpenAI("http://127.0.0.1:%d/v1" % srv.server_port, "falso", no_think=True, timeout_s=10)
            self.assertEqual(c.comprobar(), "OK")
            r = c.chat([{"role": "user", "content": "hola"}])
            self.assertNotIn("think", r.texto); self.assertEqual(r.tokens_gen, 20)
            ag = agent.Agente(c, sandbox.LocalSandbox(), None, 3, 20, 1)
            res = ag.resolver(tasks.generar_suite(1)["flujo"][0], tempfile.mkdtemp(), 1, False, 1)
            self.assertTrue(res.paso)
        finally:
            srv.shutdown()

    def test_rechaza_modelo_no_local(self):
        with self.assertRaises(ValueError):
            llm.ClienteOpenAI("https://api.ejemplo.com/v1")

    def test_servidor_caido_da_error_claro(self):
        c = llm.ClienteOpenAI("http://127.0.0.1:9/v1", "x", timeout_s=2)
        with self.assertRaises(llm.LLMError):
            c.chat([{"role": "user", "content": "x"}])


class TestRunnerInforme(unittest.TestCase):
    def _cfg(self):
        return {"modelo": {"nombre": "mock"}, "sandbox": {"modo": "local"}, "memoria": {},
                "experimento": {"semillas": [1], "condiciones": ["C0", "C3", "C4"], "flujo_n": 10, "tareas_por_ciclo": 5,
                                "sondeo_en_ciclos": [2], "sondeo_visto_n": 3, "sondeo_transf_n": 2, "deriva_ciclo": 2}}

    def test_ejecutar_reanudar_e_informe(self):
        cfg, out = self._cfg(), tempfile.mkdtemp()
        mk = lambda: runner.Ejecutor(cfg, out, lambda s, c: llm.MockLLM(s), sandbox.LocalSandbox(), log=lambda *a: None)
        mk().correr()
        n1 = sum(1 for _ in open(os.path.join(out, "filas.jsonl")))
        mk().correr()                                           # reanudar: no repite nada
        self.assertEqual(n1, sum(1 for _ in open(os.path.join(out, "filas.jsonl"))))
        self.assertEqual(n1, 3 * (10 + 5))
        txt = report.generar_informe(out, cfg, True)
        for sec in ("EJECUCIÓN SIMULADA", "Diagnóstico automático", "Sueño", "Lectura honesta", "Transferencia"):
            self.assertIn(sec, txt)
        for f in ("informe.json", "filas.csv", "revision.md", "entorno.json"):
            self.assertTrue(os.path.exists(os.path.join(out, f)), f)

    def test_pareado_mismas_tareas(self):
        cfg, out = self._cfg(), tempfile.mkdtemp()
        runner.Ejecutor(cfg, out, lambda s, c: llm.MockLLM(s), sandbox.LocalSandbox(), log=lambda *a: None).correr()
        filas = report.leer_jsonl(os.path.join(out, "filas.jsonl"))
        a = sorted(f["tarea"] for f in filas if f["cond"] == "C0" and f["tipo"] == "flujo")
        b = sorted(f["tarea"] for f in filas if f["cond"] == "C3" and f["tipo"] == "flujo")
        self.assertEqual(a, b)

    def test_bootstrap(self):
        m, lo, hi = report.bootstrap_ic([1.0] * 20)
        self.assertEqual((m, lo, hi), (1.0, 1.0, 1.0))
        m, lo, hi = report.bootstrap_ic([1, -1] * 20)
        self.assertLess(lo, 0); self.assertGreater(hi, 0)

    def test_empaquetar(self):
        cfg, out = self._cfg(), tempfile.mkdtemp()
        cfg["experimento"].update({"condiciones": ["C0"], "flujo_n": 5, "sondeo_en_ciclos": [1]})
        runner.Ejecutor(cfg, out, lambda s, c: llm.MockLLM(s), sandbox.LocalSandbox(), log=lambda *a: None).correr()
        report.generar_informe(out, cfg, True)
        cli.main(["empaquetar", "--salida", out])
        self.assertTrue(os.path.exists(os.path.join(out, "paquete_para_claude.zip")))


class TestExpertosPorRegla(unittest.TestCase):
    def test_confirmacion_versiones_y_transferencia(self):
        from drhen_agent.rule_experts import ExpertoReglas, texto_tarea
        E = ExpertoReglas()
        for p in tasks.BASE:
            for _ in range(2):
                E.registrar_tarea(p, texto_tarea(p), set(tasks.PLANTILLAS[p][4]))
            for r in tasks.PLANTILLAS[p][4]:
                E.confirmar(r, "texto " + r, p)
        E.entrenar()
        got = {rid for _, rid, _ in E.recordar("boton", texto_tarea("boton"))}
        self.assertTrue(set(tasks.PLANTILLAS["boton"][4]) <= got)          # componente visto: todas sus reglas
        menu = {rid for _, rid, _ in E.recordar("menu", texto_tarea("menu"))}
        self.assertTrue({"R1", "R2", "R9", "R5"} <= menu)                   # nunca visto: universales + analogía con «enlace»
        # un texto nuevo necesita 2 confirmaciones para reemplazar al vigente
        E.confirmar("R5", "nuevo", "enlace")
        self.assertEqual(E.reglas["R5"]["texto"], "texto R5")
        E.confirmar("R5", "nuevo", "enlace")
        self.assertEqual(E.reglas["R5"]["texto"], "nuevo")
        self.assertIn("texto R5", E.reglas["R5"]["archivo"])
        a = E.auditar()
        self.assertEqual(a["cobertura"], 1.0)
        self.assertGreater(a["cobertura_transferencia"], 0.6)

    def test_condiciones_v2_en_memoria(self):
        class RP:
            def __init__(s, p, v): s.paso, s.violaciones = p, v
        for cond in ("C5", "C6"):
            m = memory.Memoria(cond, tempfile.mkdtemp(), {}, 1)
            t = [x for x in tasks.generar_suite(1)["flujo"] if x.plantilla == "boton"][0]
            m.observar_prueba(t, RP(False, [("zf-R3", "x | Pista: button con type")]), 1)
            m.cerrar_tarea(t, RP(True, []), 1)
            info = m.dormir(1)
            self.assertEqual(info["nuevos"], 1)
            ctx = m.contexto_inicial(t, 2)
            self.assertIn("R3: button con type", ctx)
            self.assertEqual("[apunte" in ctx, cond == "C5")
            # en C5 el experto no repite lo que ya muestran los apuntes; en C6 lo muestra el experto
            self.assertEqual("[experto] R3" in ctx, cond == "C6")


if __name__ == "__main__":
    unittest.main(verbosity=1)
