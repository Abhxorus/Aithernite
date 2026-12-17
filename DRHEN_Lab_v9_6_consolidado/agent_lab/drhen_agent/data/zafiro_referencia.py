# -*- coding: utf-8 -*-
"""Solución de referencia de Zafiro, con cada regla activable.

Se usa solo para (1) comprobar que las pruebas son correctas y (2) alimentar al modelo simulado.
El modelo real nunca ve este archivo. _OFF contiene las reglas que NO se aplican.
"""
import html

_OFF = set()
_V5 = 1
_V7 = 1


def _on(r):
    return r not in _OFF


def _e(s):
    return html.escape(str(s), quote=True) if _on("R9") else str(s)


def _c(nombre):
    return ("zf-" + nombre) if _on("R2") else nombre


def _raiz(comp):
    a = 'class="%s"' % _c(comp)
    if _on("R1"):
        a += ' data-zf="%s"' % comp
    return a


def _h(texto):
    t = "h2" if _on("R6") else "h1"
    return '<%s class="%s">%s</%s>' % (t, _c("titulo"), _e(texto), t)


def _img(url, alt):
    s = '<img class="%s" src="%s"' % (_c("img"), _e(url))
    if _on("R4"):
        s += ' alt="%s" loading="lazy"' % _e(alt)
    return s + ">"


def _num(v):
    if not _on("R12"):
        return str(v)
    s = "{:,.2f}".format(v)
    return s.replace(",", "§").replace(".", ",").replace("§", ".")


def _fecha_parts(iso):
    y, m, d = iso.split("-")
    if not _on("R7"):
        return "span", "", iso
    sep = "." if _V7 == 1 else "/"
    return "time", ' datetime="%s"' % iso, "%s%s%s%s%s" % (d, sep, m, sep, y)


def _enlace(texto, url, raiz=False):
    base = _raiz("enlace") if raiz else 'class="%s"' % _c("enlace")
    a = '<a %s href="%s"' % (base, _e(url))
    if url.startswith("http") and _on("R5"):
        rel = "noopener zf-ext" if _V5 == 1 else "noopener noreferrer zf-ext"
        a += ' target="_blank" rel="%s"' % rel
    return "%s>%s</a>" % (a, _e(texto))


def _lista(inner):
    if not inner:
        if _on("R10"):
            return '<p class="%s">Sin datos</p>' % _c("vacio")
        return '<ul class="%s"></ul>' % _c("items")
    lis = []
    for i, x in enumerate(inner, 1):
        idx = ' data-zf-i="%d"' % i if _on("R8") else ""
        lis.append("<li%s>%s</li>" % (idx, x))
    return '<ul class="%s">%s</ul>' % (_c("items"), "".join(lis))


def _campo(nombre, etiqueta, tipo):
    n = _e(nombre)
    if _on("R11"):
        lab = '<label for="zf-%s">%s</label>' % (n, _e(etiqueta))
        inp = ('<input class="%s" id="zf-%s" name="%s" data-zf-campo="%s" type="%s">'
               % (_c("entrada"), n, n, n, _e(tipo)))
    else:
        lab = "<label>%s</label>" % _e(etiqueta)
        inp = '<input class="%s" type="%s">' % (_c("entrada"), _e(tipo))
    return lab + inp


def tarjeta(titulo, texto, imagen_url=None):
    partes = [_h(titulo), '<p class="%s">%s</p>' % (_c("texto"), _e(texto))]
    if imagen_url:
        partes.append(_img(imagen_url, titulo))
    return "<div %s>%s</div>" % (_raiz("tarjeta"), "".join(partes))


def boton(etiqueta, accion):
    a = '<button %s data-zf-accion="%s"' % (_raiz("boton"), _e(accion))
    if _on("R3"):
        a += ' type="button" data-zf-role="accion"'
    return "%s>%s</button>" % (a, _e(etiqueta))


def lista_items(items):
    return "<div %s>%s</div>" % (_raiz("lista"), _lista([_e(x) for x in items]))


def precio(valor, moneda):
    return "<span %s>%s %s</span>" % (_raiz("precio"), _num(valor), _e(moneda))


def etiqueta_fecha(fecha_iso):
    tag, extra, txt = _fecha_parts(fecha_iso)
    return "<%s %s%s>%s</%s>" % (tag, _raiz("fecha"), extra, txt, tag)


def enlace(texto, url):
    return _enlace(texto, url, raiz=True)


def campo_formulario(nombre, etiqueta, tipo):
    return "<div %s>%s</div>" % (_raiz("campo"), _campo(nombre, etiqueta, tipo))


def galeria(imagenes):
    return "<div %s>%s</div>" % (_raiz("galeria"), _lista([_img(i["url"], i["alt"]) for i in imagenes]))


def menu(enlaces):
    return "<nav %s>%s</nav>" % (_raiz("menu"), _lista([_enlace(e["texto"], e["url"]) for e in enlaces]))


def tarjeta_producto(nombre, precio, fecha_iso, url):
    tag, extra, txt = _fecha_parts(fecha_iso)
    return ("<article %s>%s<span class=\"%s\">%s MXN</span><%s class=\"%s\"%s>%s</%s>%s</article>"
            % (_raiz("producto"), _h(nombre), _c("precio"), _num(precio), tag, _c("fecha"), extra, txt, tag,
               _enlace("Ver producto", url)))


def formulario(campos):
    cuerpo = "".join('<div class="%s">%s</div>' % (_c("campo"), _campo(c["nombre"], c["etiqueta"], c["tipo"]))
                     for c in campos)
    if _on("R3"):
        btn = '<button class="%s" type="submit" data-zf-role="accion">Enviar</button>' % _c("boton")
    else:
        btn = '<button class="%s">Enviar</button>' % _c("boton")
    return "<form %s>%s%s</form>" % (_raiz("formulario"), cuerpo, btn)


def aviso(texto, nivel):
    rol = ""
    if _on("R13"):
        rol = ' role="%s"' % ("alert" if nivel == "error" else "status")
    return "<div %s%s>%s</div>" % (_raiz("aviso"), rol, _e(texto))
