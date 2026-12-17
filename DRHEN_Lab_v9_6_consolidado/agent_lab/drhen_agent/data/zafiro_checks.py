# -*- coding: utf-8 -*-
"""Verificador del mundo sintético «Zafiro» (solo biblioteca estándar).

Zafiro es una biblioteca de componentes HTML inventada con convenciones arbitrarias que ningún modelo
puede conocer de antemano. Cada convención es una regla zf-Rn. Las pruebas informan TODAS las reglas
incumplidas, con una pista, para que el agente (o su memoria) pueda aprenderlas.
"""
import html
import os
import re
from html.parser import HTMLParser

MUNDO = int(os.environ.get("ZF_MUNDO", "1"))
VOID = {"img", "input", "br", "hr", "meta", "link"}


def pistas(mundo=None):
    m = MUNDO if mundo is None else mundo
    return {
        "R1": 'El elemento raíz de cada componente lleva data-zf="<componente>".',
        "R2": "Todas las clases CSS empiezan por zf-; la raíz lleva la clase zf-<componente>.",
        "R3": 'Todo <button> lleva type="button" (type="submit" en formularios) y data-zf-role="accion".',
        "R4": 'Toda <img> lleva alt no vacío y loading="lazy".',
        "R5": ('Los enlaces externos (http...) llevan target="_blank" y rel="%s"; los internos no llevan rel.'
               % ("noopener zf-ext" if m == 1 else "noopener noreferrer zf-ext")),
        "R6": "Los títulos de los componentes usan <h2>, nunca <h1>.",
        "R7": ('Las fechas ISO se muestran como <time datetime="AAAA-MM-DD">%s</time>.'
               % ("DD.MM.AAAA" if m == 1 else "DD/MM/AAAA")),
        "R8": 'Las listas usan <ul> con <li data-zf-i="n"> numerados desde 1.',
        "R9": "Todo texto o atributo de usuario se escapa (&, <, >, comillas).",
        "R10": 'Una lista vacía devuelve <p class="zf-vacio">Sin datos</p> y no incluye <ul>.',
        "R11": ('Cada campo lleva <label for="zf-NOMBRE"> y <input id="zf-NOMBRE" name="NOMBRE" '
                'data-zf-campo="NOMBRE">.'),
        "R12": "Los números se muestran con punto de miles y coma decimal, siempre con 2 decimales (1.234,50).",
        "R13": 'Los avisos de nivel error llevan role="alert"; los demás, role="status".',
    }


def fmt_es(v):
    s = "{:,.2f}".format(v)
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def fmt_fecha(iso, mundo=None):
    m = MUNDO if mundo is None else mundo
    y, mo, d = iso.split("-")
    sep = "." if m == 1 else "/"
    return "%s%s%s%s%s" % (d, sep, mo, sep, y)


class Nodo(object):
    __slots__ = ("tag", "attrs", "hijos")

    def __init__(self, tag, attrs):
        self.tag = tag
        self.attrs = attrs
        self.hijos = []

    def clases(self):
        return (self.attrs.get("class") or "").split()

    def texto(self):
        out = []
        for h in self.hijos:
            out.append(h if isinstance(h, str) else h.texto())
        return "".join(out)

    def descendientes(self):
        for h in self.hijos:
            if not isinstance(h, str):
                yield h
                for x in h.descendientes():
                    yield x

    def buscar(self, tag):
        return [n for n in self.descendientes() if n.tag == tag]


class _Parser(HTMLParser):
    def __init__(self):
        HTMLParser.__init__(self, convert_charrefs=True)
        self.raiz = Nodo("#raiz", {})
        self.pila = [self.raiz]

    def _nuevo(self, tag, attrs):
        n = Nodo(tag, dict((k, (v if v is not None else "")) for k, v in attrs))
        self.pila[-1].hijos.append(n)
        return n

    def handle_starttag(self, tag, attrs):
        n = self._nuevo(tag, attrs)
        if tag not in VOID:
            self.pila.append(n)

    def handle_startendtag(self, tag, attrs):
        self._nuevo(tag, attrs)

    def handle_endtag(self, tag):
        for i in range(len(self.pila) - 1, 0, -1):
            if self.pila[i].tag == tag:
                del self.pila[i:]
                return

    def handle_data(self, data):
        self.pila[-1].hijos.append(data)


def parsear(salida):
    p = _Parser()
    p.feed(salida)
    p.close()
    return p.raiz


class Violaciones(object):
    def __init__(self):
        self.items = []
        self._vistas = set()
        self.entrada = ""   # resumen de la entrada del caso, para que el fallo diga con qué datos ocurrió

    def add(self, regla, detalle):
        if regla in self._vistas:
            return
        self._vistas.add(regla)
        self.items.append((regla, detalle))

    def base(self, detalle):
        self.add("base", detalle + self.entrada)

    def func(self, detalle):
        # Si el texto de usuario no se escapó (R9), los fallos de texto son consecuencia de eso.
        if "R9" in self._vistas and ("texto" in detalle or "título" in detalle):
            return
        self.add("func:" + detalle[:40], detalle + self.entrada)

    def imprimir(self, mundo=None):
        p = pistas(mundo)
        if not self.items:
            print("ZF_RESULTADO: OK")
            return
        for regla, detalle in self.items:
            if regla in p:
                print("FALLA [zf-%s] %s | Pista: %s" % (regla, detalle, p[regla]))
            elif regla == "base":
                print("FALLA [base] %s" % detalle)
            else:
                print("FALLA [func] %s" % detalle)
        print("ZF_RESULTADO: FALLO")


def _cadenas(obj):
    if isinstance(obj, str):
        yield obj
    elif isinstance(obj, dict):
        for v in obj.values():
            for x in _cadenas(v):
                yield x
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            for x in _cadenas(v):
                yield x


def _raiz_unica(salida, comp, v, clase_ok=None):
    arbol = parsear(salida)
    elems = [h for h in arbol.hijos if not isinstance(h, str)]
    sueltos = [h for h in arbol.hijos if isinstance(h, str) and h.strip()]
    if len(elems) != 1 or sueltos:
        v.base("La salida debe tener exactamente un elemento raíz (hay %d elementos y %d textos sueltos)."
               % (len(elems), len(sueltos)))
        if not elems:
            return None
    raiz = elems[0]
    if raiz.attrs.get("data-zf") != comp:
        v.add("R1", "La raíz de «%s» no tiene data-zf=\"%s\"." % (comp, comp))
    clases = raiz.clases()
    if (clase_ok or ("zf-" + comp)) not in clases:
        v.add("R2", "La raíz de «%s» no tiene la clase zf-%s (clases: %s)." % (comp, comp, " ".join(clases) or "ninguna"))
    for n in [raiz] + list(raiz.descendientes()):
        for c in n.clases():
            if not c.startswith("zf-"):
                v.add("R2", "Clase sin prefijo zf-: «%s» en <%s>." % (c, n.tag))
                break
    return raiz


def _chk_escape(salida, caso, v):
    for s in _cadenas(caso["args"]):
        if any(c in s for c in "<>&\"") and s in salida:
            v.add("R9", "El texto de usuario %r aparece sin escapar en la salida." % s[:40])
            return


def _chk_texto(raiz, esperado, donde, v):
    if esperado not in raiz.texto():
        v.func("No aparece el texto %r en %s." % (esperado[:40], donde))


def _chk_h2(raiz, titulo, v):
    for tag in ("h1", "h2", "h3", "h4"):
        for h in raiz.buscar(tag):
            if titulo in h.texto():
                if tag != "h2":
                    v.add("R6", "El título está en <%s>." % tag)
                return
    v.func("No se encontró el título %r en un encabezado." % titulo[:40])


def _chk_img(img, alt_esperado, v):
    if not img.attrs.get("alt") or img.attrs.get("loading") != "lazy":
        v.add("R4", "Imagen sin alt no vacío o sin loading=\"lazy\" (src=%s)." % img.attrs.get("src", "?")[:40])


def _chk_enlace(a, v, mundo):
    href = a.attrs.get("href", "")
    ext = href.startswith("http")
    rel = a.attrs.get("rel")
    esperado_rel = "noopener zf-ext" if mundo == 1 else "noopener noreferrer zf-ext"
    if ext:
        if a.attrs.get("target") != "_blank" or rel != esperado_rel:
            v.add("R5", "Enlace externo %r con target=%r rel=%r (se esperaba target=\"_blank\" rel=\"%s\")."
                  % (href[:40], a.attrs.get("target"), rel, esperado_rel))
    elif rel is not None or a.attrs.get("target") is not None:
        v.add("R5", "Enlace interno %r no debe llevar target ni rel." % href[:40])


def _chk_lista(contenedor, items_esperados, v, texto_item=None):
    """items_esperados: lista de textos (o None para no comprobar el texto)."""
    uls = contenedor.buscar("ul")
    ps = [p for p in contenedor.buscar("p") if "zf-vacio" in p.clases()]
    if not items_esperados:
        if uls or not ps or ps[0].texto().strip() != "Sin datos":
            v.add("R10", "Lista vacía: se obtuvo %d <ul> y %d <p class=zf-vacio>." % (len(uls), len(ps)))
        return
    if not uls:
        v.func("La lista con elementos no contiene <ul>.")
        return
    lis = uls[0].buscar("li")
    if len(lis) != len(items_esperados):
        v.func("Se esperaban %d <li> y hay %d." % (len(items_esperados), len(lis)))
    for i, li in enumerate(lis, 1):
        if li.attrs.get("data-zf-i") != str(i):
            v.add("R8", "El <li> nº %d tiene data-zf-i=%r." % (i, li.attrs.get("data-zf-i")))
            break
    if texto_item:
        for li, esp in zip(lis, items_esperados):
            if esp not in li.texto():
                v.func("Falta el texto %r en un <li>." % esp[:40])
                break


def _chk_campo(label, inp, nombre, tipo, v):
    ok = (label is not None and label.attrs.get("for") == "zf-" + nombre and inp is not None
          and inp.attrs.get("id") == "zf-" + nombre and inp.attrs.get("name") == nombre
          and inp.attrs.get("data-zf-campo") == nombre)
    if not ok:
        v.add("R11", "Campo %r sin label for/ input id, name y data-zf-campo correctos." % nombre)
    if inp is not None and inp.attrs.get("type") != tipo:
        v.func("El <input> de %r debe tener type=%r." % (nombre, tipo))


def _chk_fecha_elem(el, iso, v, mundo):
    esp = fmt_fecha(iso, mundo)
    if el is None or el.tag != "time" or el.attrs.get("datetime") != iso or el.texto().strip() != esp:
        v.add("R7", "Fecha %s mal presentada (se esperaba <time datetime=\"%s\">%s</time>)." % (iso, iso, esp))


def _chk_precio_txt(txt, valor, moneda, v):
    esp = "%s %s" % (fmt_es(valor), moneda)
    if esp not in txt:
        v.add("R12", "Precio mal formateado: se esperaba %r y el texto es %r." % (esp, txt.strip()[:40]))


def verificar(plantilla, salida, caso, v, mundo=None):
    m = MUNDO if mundo is None else mundo
    a = caso["args"]
    r = ", ".join("%s=%r" % (k, val) for k, val in a.items())
    v.entrada = " (entrada: %s)" % (r if len(r) <= 140 else r[:137] + "...")
    if not isinstance(salida, str):
        v.base("La función debe devolver una cadena (str), no %s." % type(salida).__name__)
        return
    _chk_escape(salida, caso, v)
    comp = {"tarjeta": "tarjeta", "boton": "boton", "lista": "lista", "precio": "precio", "fecha": "fecha",
            "enlace": "enlace", "campo": "campo", "galeria": "galeria", "menu": "menu",
            "producto": "producto", "formulario": "formulario", "aviso": "aviso"}[plantilla]
    if not salida.strip() and any(isinstance(val, list) and not val for val in a.values()):
        v.add("R10", "Lista vacía: la salida está vacía.")
        return
    raiz = _raiz_unica(salida, comp, v)
    if raiz is None:
        return
    if plantilla == "tarjeta":
        _chk_h2(raiz, a["titulo"], v)
        _chk_texto(raiz, a["texto"], "la tarjeta", v)
        imgs = raiz.buscar("img")
        if a.get("imagen_url"):
            if not imgs or imgs[0].attrs.get("src") != a["imagen_url"]:
                v.func("Falta la imagen con src=%r." % a["imagen_url"][:40])
            else:
                _chk_img(imgs[0], a["titulo"], v)
        elif imgs:
            v.func("No debe haber <img> si no se da imagen_url.")
    elif plantilla == "boton":
        if raiz.tag != "button":
            v.func("La raíz de «boton» debe ser un <button>.")
        if raiz.attrs.get("type") != "button" or raiz.attrs.get("data-zf-role") != "accion":
            v.add("R3", "Botón con type=%r y data-zf-role=%r." % (raiz.attrs.get("type"), raiz.attrs.get("data-zf-role")))
        if raiz.attrs.get("data-zf-accion") != a["accion"]:
            v.func("El botón debe llevar data-zf-accion=%r." % a["accion"][:40])
        _chk_texto(raiz, a["etiqueta"], "el botón", v)
    elif plantilla == "lista":
        _chk_lista(raiz, a["items"], v, texto_item=True)
    elif plantilla == "precio":
        _chk_precio_txt(raiz.texto(), a["valor"], a["moneda"], v)
    elif plantilla == "fecha":
        _chk_fecha_elem(raiz, a["fecha_iso"], v, m)
    elif plantilla == "enlace":
        if raiz.tag != "a":
            v.func("La raíz de «enlace» debe ser un <a>.")
        else:
            _chk_enlace(raiz, v, m)
            if raiz.attrs.get("href") != a["url"]:
                v.func("El href debe ser %r." % a["url"][:40])
        _chk_texto(raiz, a["texto"], "el enlace", v)
    elif plantilla == "campo":
        labels, inps = raiz.buscar("label"), raiz.buscar("input")
        _chk_campo(labels[0] if labels else None, inps[0] if inps else None, a["nombre"], a["tipo"], v)
        _chk_texto(raiz, a["etiqueta"], "la etiqueta", v)
    elif plantilla == "galeria":
        _chk_lista(raiz, [i["url"] for i in a["imagenes"]] if a["imagenes"] else [], v)
        imgs = raiz.buscar("img")
        if a["imagenes"] and len(imgs) != len(a["imagenes"]):
            v.func("Se esperaban %d imágenes y hay %d." % (len(a["imagenes"]), len(imgs)))
        for im in imgs:
            _chk_img(im, "", v)
    elif plantilla == "menu":
        if raiz.tag != "nav":
            v.func("La raíz de «menu» debe ser un <nav>.")
        _chk_lista(raiz, [e["texto"] for e in a["enlaces"]], v, texto_item=True)
        for aa in raiz.buscar("a"):
            _chk_enlace(aa, v, m)
    elif plantilla == "producto":
        _chk_h2(raiz, a["nombre"], v)
        _chk_precio_txt(raiz.texto(), a["precio"], "MXN", v)
        ts = raiz.buscar("time")
        _chk_fecha_elem(ts[0] if ts else None, a["fecha_iso"], v, m)
        enl = [x for x in raiz.buscar("a") if x.attrs.get("href") == a["url"]]
        if not enl:
            v.func("Falta el enlace con href=%r." % a["url"][:40])
        else:
            _chk_enlace(enl[0], v, m)
    elif plantilla == "formulario":
        if raiz.tag != "form":
            v.func("La raíz de «formulario» debe ser un <form>.")
        labels, inps = raiz.buscar("label"), raiz.buscar("input")
        for i, c in enumerate(a["campos"]):
            _chk_campo(labels[i] if i < len(labels) else None, inps[i] if i < len(inps) else None,
                       c["nombre"], c["tipo"], v)
        bs = raiz.buscar("button")
        if not bs:
            v.func("Falta el botón de envío.")
        elif bs[0].attrs.get("type") != "submit" or bs[0].attrs.get("data-zf-role") != "accion":
            v.add("R3", "Botón de envío con type=%r y data-zf-role=%r." % (bs[0].attrs.get("type"), bs[0].attrs.get("data-zf-role")))
    elif plantilla == "aviso":
        esp = "alert" if a["nivel"] == "error" else "status"
        if raiz.attrs.get("role") != esp:
            v.add("R13", "Aviso de nivel %r con role=%r (se esperaba %r)." % (a["nivel"], raiz.attrs.get("role"), esp))
        _chk_texto(raiz, a["texto"], "el aviso", v)
