# -*- coding: utf-8 -*-
"""Mundo sintético Zafiro: generador determinista de tareas, pruebas y soluciones de referencia."""
from __future__ import annotations

import json
import os
import random
import zlib
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional

from .data import zafiro_checks as zc

DATA_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data")

# plantilla -> (dominio, función, firma, descripción, reglas que la tarea ejercita)
PLANTILLAS = {
    "tarjeta": ("tarjetas", "tarjeta", "tarjeta(titulo, texto, imagen_url=None)",
                "el componente «tarjeta»: un título, un texto y, solo si se indica imagen_url, una imagen",
                ["R1", "R2", "R4", "R6", "R9"]),
    "boton": ("botones", "boton", "boton(etiqueta, accion)",
              "el componente «boton»: un botón con la etiqueta dada que dispara la acción indicada",
              ["R1", "R2", "R3", "R9"]),
    "lista": ("listas", "lista_items", "lista_items(items)",
              "el componente «lista»: una lista con los elementos de texto dados (o su estado vacío)",
              ["R1", "R2", "R8", "R9", "R10"]),
    "precio": ("formato", "precio", "precio(valor, moneda)",
               "el componente «precio»: un valor numérico seguido de su moneda",
               ["R1", "R2", "R12", "R9"]),
    "fecha": ("formato", "etiqueta_fecha", "etiqueta_fecha(fecha_iso)",
              "el componente «fecha»: una fecha dada en formato ISO (AAAA-MM-DD)",
              ["R1", "R2", "R7"]),
    "enlace": ("enlaces", "enlace", "enlace(texto, url)",
               "el componente «enlace»: un hipervínculo con el texto y la dirección dados",
               ["R1", "R2", "R5", "R9"]),
    "campo": ("formularios", "campo_formulario", "campo_formulario(nombre, etiqueta, tipo)",
              "el componente «campo»: una etiqueta y su campo de entrada del tipo indicado",
              ["R1", "R2", "R11", "R9"]),
    "galeria": ("tarjetas", "galeria", "galeria(imagenes)",
                "el componente «galeria»: una lista de imágenes (cada una con url y alt), o su estado vacío",
                ["R1", "R2", "R4", "R8", "R10", "R9"]),
    "aviso": ("avisos", "aviso", "aviso(texto, nivel)",
              "el componente «aviso»: un mensaje con un nivel (\"error\", \"info\" o \"exito\")",
              ["R1", "R2", "R13", "R9"]),
    "formulario": ("formularios", "formulario", "formulario(campos)",
                   "el componente «formulario»: un campo por cada elemento de campos (nombre, etiqueta, tipo) y un botón de envío",
                   ["R1", "R2", "R11", "R3", "R9"]),
    # Plantillas reservadas: no aparecen en el flujo de entrenamiento (miden transferencia).
    "menu": ("enlaces", "menu", "menu(enlaces)",
             "el componente «menu»: un menú de navegación con un enlace por elemento de enlaces (texto, url), o su estado vacío",
             ["R1", "R2", "R5", "R8", "R10", "R9"]),
    "producto": ("tarjetas", "tarjeta_producto", "tarjeta_producto(nombre, precio, fecha_iso, url)",
                 "el componente «producto»: nombre, precio en MXN, fecha y un enlace «Ver producto» a la url dada",
                 ["R1", "R2", "R6", "R12", "R7", "R5", "R9"]),
}
BASE = ["tarjeta", "boton", "lista", "precio", "fecha", "enlace", "campo", "galeria", "aviso", "formulario"]
RESERVADAS = ["menu", "producto"]
INSTANCIAS_FLUJO = 3

_SUFIJO = (" Las convenciones del proyecto Zafiro no están documentadas: se descubren con los mensajes de las "
           "pruebas automáticas. Solo puedes importar módulos permitidos de la biblioteca estándar (html, re, "
           "datetime, string, typing, math, itertools, functools, collections, textwrap, decimal).")

TITULOS = ["Café de olla", "Pan dulce", "Año nuevo", "Niño y señal", "Río Bravo", "Taller de código", "Mañana feliz"]
TEXTOS = ["Receta de la abuela", "Ingredientes frescos", "Oferta limitada", "Envío en 24 horas", "Hecho a mano"]
PELIGROSOS = ['<b>Hola</b> & "adiós"', "O'Neil <script>x()</script>", 'a&b "c" <d>', "5 < 6 & 7 > 3"]
URL_EXT = ["https://ejemplo.mx/a?x=1&y=2", "http://zafiro.dev/doc", "https://tienda.mx/cafe", "https://mx.org/?q=a&b=c"]
URL_INT = ["/inicio", "/tienda/cafe", "/contacto", "/ayuda/envios"]
URL_IMG = ["https://img.ejemplo.mx/a.png", "/img/b.jpg", "https://cdn.mx/c.webp?v=1&w=2"]
ETIQ = ["Enviar", "Guardar cambios", "Abrir menú", "Añadir al carrito", "Cancelar"]
ACC = ["guardar", "abrir-menu", "agregar", "cancelar"]
NOMBRES = ["correo", "edad", "clave", "telefono", "nombre"]
TIPOS = ["text", "email", "number", "password"]
FECHAS = ["2026-03-07", "2025-12-31", "2027-01-15", "2026-11-02", "2024-02-29"]
MONEDAS = ["MXN", "USD", "EUR"]
VALORES = [1234.5, 7, 1234567.891, 0.5, 99.99, 1000, 45678.1]


def _rng(*partes):
    return random.Random(zlib.crc32(":".join(str(p) for p in partes).encode("utf-8")))


def _casos(plantilla: str, rng: random.Random) -> List[dict]:
    ch = rng.choice
    if plantilla == "tarjeta":
        return [{"args": {"titulo": ch(TITULOS), "texto": ch(TEXTOS), "imagen_url": ch(URL_IMG)}},
                {"args": {"titulo": ch(PELIGROSOS), "texto": ch(PELIGROSOS), "imagen_url": None}},
                {"args": {"titulo": ch(TITULOS), "texto": ch(TEXTOS), "imagen_url": None}}]
    if plantilla == "boton":
        return [{"args": {"etiqueta": ch(ETIQ), "accion": ch(ACC)}},
                {"args": {"etiqueta": ch(PELIGROSOS), "accion": ch(ACC)}},
                {"args": {"etiqueta": ch(ETIQ), "accion": ch(ACC)}}]
    if plantilla == "lista":
        return [{"args": {"items": [ch(TEXTOS), ch(TITULOS), ch(TEXTOS)]}},
                {"args": {"items": [ch(PELIGROSOS), ch(TEXTOS)]}},
                {"args": {"items": []}}]
    if plantilla == "precio":
        return [{"args": {"valor": ch(VALORES), "moneda": ch(MONEDAS)}},
                {"args": {"valor": ch(VALORES), "moneda": ch(PELIGROSOS)}},
                {"args": {"valor": ch(VALORES), "moneda": ch(MONEDAS)}}]
    if plantilla == "fecha":
        return [{"args": {"fecha_iso": ch(FECHAS)}} for _ in range(3)]
    if plantilla == "enlace":
        return [{"args": {"texto": ch(TITULOS), "url": ch(URL_EXT)}},
                {"args": {"texto": ch(PELIGROSOS), "url": ch(URL_EXT)}},
                {"args": {"texto": ch(TITULOS), "url": ch(URL_INT)}}]
    if plantilla == "campo":
        return [{"args": {"nombre": ch(NOMBRES), "etiqueta": ch(TITULOS), "tipo": ch(TIPOS)}},
                {"args": {"nombre": ch(NOMBRES), "etiqueta": ch(PELIGROSOS), "tipo": ch(TIPOS)}},
                {"args": {"nombre": ch(NOMBRES), "etiqueta": ch(TITULOS), "tipo": ch(TIPOS)}}]
    if plantilla == "galeria":
        return [{"args": {"imagenes": [{"url": ch(URL_IMG), "alt": ch(TITULOS)} for _ in range(3)]}},
                {"args": {"imagenes": [{"url": ch(URL_IMG), "alt": ch(PELIGROSOS)}]}},
                {"args": {"imagenes": []}}]
    if plantilla == "aviso":
        return [{"args": {"texto": ch(TEXTOS), "nivel": "error"}},
                {"args": {"texto": ch(PELIGROSOS), "nivel": "info"}},
                {"args": {"texto": ch(TEXTOS), "nivel": "exito"}}]
    if plantilla == "formulario":
        def campos(n):
            return [{"nombre": nm, "etiqueta": ch(TITULOS), "tipo": ch(TIPOS)} for nm in rng.sample(NOMBRES, n)]
        return [{"args": {"campos": campos(2)}}, {"args": {"campos": campos(3)}},
                {"args": {"campos": [{"nombre": "correo", "etiqueta": ch(PELIGROSOS), "tipo": "email"}]}}]
    if plantilla == "menu":
        return [{"args": {"enlaces": [{"texto": ch(TITULOS), "url": ch(URL_EXT)}, {"texto": ch(TITULOS), "url": ch(URL_INT)}]}},
                {"args": {"enlaces": [{"texto": ch(PELIGROSOS), "url": ch(URL_EXT)}]}},
                {"args": {"enlaces": []}}]
    if plantilla == "producto":
        return [{"args": {"nombre": ch(TITULOS), "precio": ch(VALORES), "fecha_iso": ch(FECHAS), "url": ch(URL_EXT)}},
                {"args": {"nombre": ch(PELIGROSOS), "precio": ch(VALORES), "fecha_iso": ch(FECHAS), "url": ch(URL_INT)}},
                {"args": {"nombre": ch(TITULOS), "precio": ch(VALORES), "fecha_iso": ch(FECHAS), "url": ch(URL_EXT)}}]
    raise KeyError(plantilla)


@dataclass
class Tarea:
    id: str
    plantilla: str
    dominio: str
    fn: str
    firma: str
    prompt: str
    reglas: List[str]
    casos: List[dict]
    grupo: str            # "flujo" | "sondeo_visto" | "sondeo_transferencia"
    instancia: int = 0

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "Tarea":
        return Tarea(**d)


def _crear(plantilla: str, instancia: str, grupo: str, seed: int) -> Tarea:
    dominio, fn, firma, descr, reglas = PLANTILLAS[plantilla]
    tid = "%s_%s" % (plantilla, instancia)
    casos = _casos(plantilla, _rng(seed, tid))
    # El formato de los datos de entrada no es una convención que haya que descubrir: se muestra con un ejemplo.
    ejemplo = "%s(%s)" % (fn, ", ".join("%s=%r" % (k, v) for k, v in casos[0]["args"].items()))
    prompt = ("Escribe en `solution.py` la función `%s` que devuelve, como cadena de texto, el HTML de %s del "
              "proyecto Zafiro. Ejemplo de llamada (muestra el formato de los datos de entrada): `%s`.%s"
              % (firma, descr, ejemplo, _SUFIJO))
    return Tarea(id=tid, plantilla=plantilla, dominio=dominio, fn=fn, firma=firma, prompt=prompt,
                 reglas=list(reglas), casos=casos, grupo=grupo)


def generar_suite(seed: int) -> Dict[str, List[Tarea]]:
    """Devuelve {'flujo': [...], 'sondeo_visto': [...], 'sondeo_transferencia': [...]} (determinista)."""
    flujo = []
    for p in BASE:
        for i in range(INSTANCIAS_FLUJO):
            flujo.append(_crear(p, "abc"[i], "flujo", seed))
    _rng(seed, "orden").shuffle(flujo)
    visto = [_crear(p, "p", "sondeo_visto", seed) for p in BASE]
    trans = [_crear(p, "p%d" % i, "sondeo_transferencia", seed) for p in RESERVADAS for i in (1, 2)]
    return {"flujo": flujo, "sondeo_visto": visto, "sondeo_transferencia": trans}


def todas(suite: Dict[str, List[Tarea]]) -> List[Tarea]:
    return suite["flujo"] + suite["sondeo_visto"] + suite["sondeo_transferencia"]


def pistas(mundo: int) -> Dict[str, str]:
    return zc.pistas(mundo)


_PLANTILLA_TEST = '''# -*- coding: utf-8 -*-
import importlib.util
import json
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import zafiro_checks as zc

PLANTILLA = %(plantilla)r
FIRMA = %(fn)r
CASOS = json.loads(r\'\'\'%(casos)s\'\'\')


def cargar():
    ruta = os.path.join(os.environ.get("ZF_WORK", os.getcwd()), "solution.py")
    spec = importlib.util.spec_from_file_location("solution", ruta)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


class TestZafiro(unittest.TestCase):
    def test_zafiro(self):
        v = zc.Violaciones()
        mod = None
        try:
            mod = cargar()
        except SyntaxError as e:
            v.base("Error de sintaxis en solution.py, línea %%s: %%s" %% (e.lineno, e.msg))
        except BaseException as e:
            v.base("solution.py no se pudo cargar: %%s: %%s" %% (type(e).__name__, e))
        if mod is not None:
            fn = getattr(mod, FIRMA, None)
            if fn is None:
                v.base("Falta la función %%s en solution.py." %% FIRMA)
            else:
                for caso in CASOS:
                    try:
                        salida = fn(**caso["args"])
                    except BaseException as e:
                        v.base("La función lanzó %%s: %%s (argumentos: %%s)" %% (type(e).__name__, e, json.dumps(caso["args"], ensure_ascii=False)[:80]))
                        continue
                    zc.verificar(PLANTILLA, salida, caso, v)
        v.imprimir()
        self.assertEqual(v.items, [])


if __name__ == "__main__":
    unittest.main(verbosity=0)
'''


def preparar_directorio(tarea: Tarea, destino: str) -> Dict[str, str]:
    """Crea destino/{tarea.json, solution.py, tests/...}. Devuelve las rutas importantes."""
    os.makedirs(os.path.join(destino, "tests"), exist_ok=True)
    with open(os.path.join(destino, "tarea.json"), "w", encoding="utf-8") as f:
        json.dump(tarea.to_dict(), f, ensure_ascii=False, indent=1)
    with open(os.path.join(destino, "solution.py"), "w", encoding="utf-8") as f:
        f.write("# Escribe aquí la solución.\ndef %s:\n    raise NotImplementedError\n" % tarea.firma)
    codigo = _PLANTILLA_TEST % {"plantilla": tarea.plantilla, "fn": tarea.fn,
                                "casos": json.dumps(tarea.casos, ensure_ascii=True)}
    with open(os.path.join(destino, "tests", "test_tarea.py"), "w", encoding="utf-8") as f:
        f.write(codigo)
    with open(os.path.join(DATA_DIR, "zafiro_checks.py"), "r", encoding="utf-8") as src, \
            open(os.path.join(destino, "tests", "zafiro_checks.py"), "w", encoding="utf-8") as dst:
        dst.write(src.read())
    return {"workspace": destino, "tests": os.path.join(destino, "tests")}


def referencia_fuente(reglas_off=(), v5: int = 1, v7: int = 1) -> str:
    with open(os.path.join(DATA_DIR, "zafiro_referencia.py"), "r", encoding="utf-8") as f:
        src = f.read()
    off = "{%s}" % ", ".join(repr(r) for r in sorted(reglas_off)) if reglas_off else "set()"
    src = src.replace("_OFF = set()", "_OFF = %s" % off, 1)
    src = src.replace("_V5 = 1", "_V5 = %d" % v5, 1).replace("_V7 = 1", "_V7 = %d" % v7, 1)
    return src


def todas_las_reglas() -> List[str]:
    return ["R%d" % i for i in range(1, 14)]
