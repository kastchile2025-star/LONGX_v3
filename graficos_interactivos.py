"""
Gráficos interactivos (Apache ECharts) del panel de Streamlit (app.py).

Cada función devuelve (opción, alt): la opción de ECharts como dict, con los datos en un DataFrame dentro de
`dataset.source` (Streamlit lo envía como Arrow y el botón "Show data" lo muestra como tabla), y una descripción
corta para lectores de pantalla.

Colores: las series sin color propio toman la paleta del tema, en orden (.streamlit/config.toml). La primera
posición de esa paleta es el color del texto, así que la primera serie de cada gráfico (BTC hoy o el ciclo en
curso) sale en tinta en modo claro y en modo oscuro; los análogos siguen el orden fijo de la paleta. Los ciclos
anteriores de los relojes llevan color propio (verde y violeta), distinto del de los análogos. Las etiquetas
de las marcas y del final de las líneas usan el color de texto del tema.
"""
import numpy as np
import pandas as pd

import modelo_btc_macro as mb

# Ciclos anteriores en los relojes, con el tono de cada modo (posiciones 7 y 8 de la paleta de config.toml)
COLORES_CICLO = {"light": {"2016": "#008a17", "2020": "#6a4ce2"},
                 "dark": {"2016": "#0aac23", "2020": "#9887ef"}}

# Paleta por modo (misma que .streamlit/config.toml). Escenarios: azul, verde agua y naranja, validados juntos
# (con "macro real" en violeta) para daltonismo en los dos modos; el verde agua y el naranja quedan bajo 3:1 sobre
# blanco, así que cada línea lleva su etiqueta al final y el botón "Show data" da la tabla.
PALETA = {
    "light": {"tinta": "#191919", "secundaria": "#666666", "eje": "#c2c2c2", "superficie": "#ffffff",
              "base": "#257de0", "alcista": "#00b894", "bajista": "#f47230", "macro": "#6a4ce2",
              "verde": "#008a17", "violeta": "#6a4ce2", "rojo": "#ec4647", "amarillo": "#f2a600"},
    "dark": {"tinta": "#efefef", "secundaria": "#9c9c9c", "eje": "#474747", "superficie": "#191919",
             "base": "#338ced", "alcista": "#00a888", "bajista": "#e76624", "macro": "#9887ef",
             "verde": "#0aac23", "violeta": "#9887ef", "rojo": "#eb6263", "amarillo": "#d28e05"},
}

ALTO = 440  # px de cada gráfico

_LINEA = {"type": "line", "showSymbol": False, "triggerLineEvent": True, "emphasis": {"focus": "series"}}
_ZOOM = [{"type": "inside"}, {"type": "slider", "height": 18, "bottom": 8}]
_REJILLA = {"top": 64, "bottom": 44, "right": 64}


def _eje_x(nombre, minimo, formato, maximo=None):
    eje = {"type": "value", "min": minimo, "name": nombre, "nameLocation": "middle", "nameGap": 28,
           "axisPointer": {"label": {"formatter": formato}}}
    if maximo is not None:
        eje["max"] = maximo
    return eje


def abanico(an, metodo):
    """Trayectorias de los análogos (por estado del mercado o por forma reciente), reescaladas para que su día 0
    coincida con el precio de hoy, junto a BTC en la ventana reciente."""
    cam = an["caminos_estado"] if metodo == "estado" else an["caminos"]
    hoy_p, piso = float(an["hoy_p"]), float(an["minimo_actual"])
    nombre_hoy = f"BTC, últimos {an['ventana']} días"
    df = pd.concat([an["camino_hoy"].rename(nombre_hoy), cam], axis=1).round(0).rename_axis("Día").reset_index()
    dia_fin = int(df["Día"].max())

    hoy = {**_LINEA, "name": nombre_hoy, "encode": {"x": "Día", "y": nombre_hoy}, "lineStyle": {"width": 3}, "z": 3,
           "markLine": {"symbol": "none", "silent": True, "data": [
               {"xAxis": 0, "label": {"formatter": f"Hoy · ${hoy_p:,.0f}", "position": "end"}},
               {"yAxis": round(piso), "label": {"formatter": f"Mínimo del ciclo ${piso:,.0f}",
                                                 "position": "insideStartTop"}},
           ]}}
    # Resumen en un solo punto: la mediana de los análogos al final (una mediana punto a punto salta entre líneas)
    finales = cam.iloc[-1].dropna() if len(cam.columns) else pd.Series(dtype=float)
    med = float(np.exp(np.log(finales).median())) if len(finales) else None
    if med is not None:
        hoy["markPoint"] = {"symbol": "circle", "symbolSize": 10, "data": [{
            "name": f"Mediana de los análogos a {dia_fin} días", "coord": [dia_fin, round(med)],
            "label": {"formatter": f"Mediana a {dia_fin} días\n${med:,.0f} ({med / hoy_p - 1:+.0%})",
                      "position": "top"}}]}
    series = [hoy] + [{**_LINEA, "name": c, "encode": {"x": "Día", "y": c}, "lineStyle": {"width": 1.5}}
                      for c in cam.columns]

    opcion = {
        "dataset": {"source": df},
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}, "valueFormatter": "dollar"},
        "grid": _REJILLA,
        "xAxis": _eje_x("Días desde la fecha análoga (0 = hoy)", int(df["Día"].min()), "Día %d", dia_fin),
        # El eje sigue a los datos visibles: al acercar un tramo con el zoom, se reajusta
        "yAxis": {"type": "value", "min": "dataMin", "max": "dataMax",
                  "axisLabel": {"formatter": "dollar", "showMinLabel": False, "showMaxLabel": False},
                  "axisPointer": {"label": {"formatter": "$%,d"}}},
        "dataZoom": _ZOOM,
        "series": series,
    }
    que = "estado del mercado" if metodo == "estado" else f"forma de los últimos {an['ventana']} días"
    alt = f"Trayectorias de los {len(cam.columns)} análogos por {que}, reescaladas al precio de hoy"
    if med is not None:
        alt += f"; su mediana a {dia_fin} días es {med / hoy_p - 1:+.0%}"
    return opcion, alt


def reloj(an, cual, tema=None):
    """Reloj del ciclo: cada ciclo desde su ATH (caída desde el máximo) o desde su halving (múltiplo del precio de
    ese día), con el mínimo de cada ciclo y el punto de hoy. `tema` ("light"/"dark") elige el tono de los ciclos."""
    ath = cual == "ATH"
    escala = 1 if ath else 30.44
    eje = "Días desde el ATH" if ath else "Meses desde el halving"
    curvas, marcas, dias = an["curvas"][cual], an["marcas"][cual], an["dias"][cual]
    claves = sorted(curvas, key=lambda k: ("actual" not in k, k))  # el ciclo en curso primero: va en tinta
    nombre = {k: f"Ciclo {k[:4]}" + (" (en curso)" if "actual" in k else "") for k in claves}
    df = pd.DataFrame({nombre[k]: np.exp(curvas[k]) - (1 if ath else 0) for k in claves}).round(4)
    df.insert(0, eje, df.index if ath else (df.index / escala).round(2))
    colores = COLORES_CICLO["dark" if tema == "dark" else "light"]
    formato = "percent" if ath else "×%.2f"
    x_hoy = dias / escala

    series = []
    for k in claves:
        actual = "actual" in k
        xm, ym, confirmado = marcas[k]
        y_min = ym - 1 if ath else ym
        valor = f"{y_min:+.0%}" if ath else f"×{y_min:.2f}"
        s = {**_LINEA, "name": nombre[k], "encode": {"x": eje, "y": nombre[k]},
             "lineStyle": {"width": 3 if actual else 1.5}, "z": 3 if actual else 2,
             "endLabel": {"show": True, "formatter": k[:4] + (" (en curso)" if actual else "")},
             # Mínimo del ciclo: la etiqueta del ciclo en curso queda fija; las de los anteriores (que caen cerca
             # unas de otras) aparecen al pasar el cursor por el triángulo
             "markPoint": {"symbol": "triangle", "symbolSize": 12, "label": {"show": actual, "position": "bottom"},
                           "emphasis": {"label": {"show": True}}, "data": [{
                               "name": "Mínimo del ciclo", "coord": [round(xm / escala, 2), round(float(y_min), 4)],
                               "label": {"formatter": f"Mín. {valor}" + ("" if confirmado else " (sin confirmar)")}}]}}
        if actual:
            s["markLine"] = {"symbol": "none", "silent": True, "data": [{"xAxis": round(x_hoy, 2), "label": {
                "formatter": f"Hoy: día {dias}" if ath else f"Hoy: mes {x_hoy:.1f}", "position": "end"}}]}
        elif k[:4] in colores:
            s["itemStyle"] = {"color": colores[k[:4]]}
        series.append(s)

    opcion = {
        "dataset": {"source": df},
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}, "valueFormatter": formato},
        "grid": _REJILLA,
        "xAxis": _eje_x("Días desde el máximo del ciclo (ATH)" if ath else "Meses desde el halving", 0,
                        "Día %d" if ath else "Mes %.1f"),
        "yAxis": ({"type": "value", "axisLabel": {"formatter": "percent"}} if ath else
                  {"type": "log", "logBase": 2, "axisLabel": {"formatter": "×{value}"}})
                 | {"axisPointer": {"label": {"formatter": formato}}},
        "dataZoom": _ZOOM,
        "series": series,
    }
    y_hoy = float(np.exp(curvas[claves[0]].iloc[-1]))
    rel = an["relojes"][an["relojes"]["Reloj"] == f"Días desde el {cual}"]
    pasados = int((rel["Meses desde el mínimo"] > 0).sum())
    hoy = (f"Caída desde el ATH en cada ciclo: hoy {y_hoy - 1:+.0%} a {dias} días del máximo" if ath else
           f"Precio como múltiplo del día del halving en cada ciclo: hoy ×{y_hoy:.2f} en el mes {x_hoy:.1f}")
    alt = f"{hoy}; en ese punto, el mínimo ya había pasado en {pasados} de {len(rel)} ciclos anteriores"
    return opcion, alt


# ------------------------------------------------------------------------------
# Gráfico principal y gráficos de cada módulo (antes en matplotlib)
# ------------------------------------------------------------------------------
def _pal(tema):
    return PALETA["dark" if tema == "dark" else "light"]


def color_escenario(nombre, tema):
    """Color de un escenario por su primera palabra (Base, Alcista, Bajista); cualquier otro va en violeta."""
    p = _pal(tema)
    return p[{"Base": "base", "Alcista": "alcista", "Bajista": "bajista"}.get(nombre.split(" ")[0], "macro")]


def _iso(f):
    return f"{pd.Timestamp(f):%Y-%m-%d}"


def _vertical(x, texto, p, posicion="end"):
    return {"xAxis": _iso(x), "label": {"formatter": texto, "position": posicion, "color": p["secundaria"]},
            "lineStyle": {"color": p["eje"], "type": "solid", "width": 1}}


def _zoom_desde(inicio):
    """dataZoom que arranca mostrando desde `inicio` (el resto de la historia queda a un arrastre)."""
    return [{"type": "inside", "startValue": _iso(inicio)},
            {"type": "slider", "height": 18, "bottom": 8, "startValue": _iso(inicio)}]


def _marcas_cruce(estado, serie, color, p):
    """Triángulos en los meses en que la trayectoria cambia de régimen técnico (▲ cruce dorado, ▼ de la muerte)."""
    cambios = estado.diff().fillna(0)
    datos = []
    for f, c in cambios[cambios != 0].items():
        tipo = "Cruce dorado" if c < 0 else "Cruce de la muerte"
        datos.append({"name": tipo, "coord": [_iso(f), round(float(serie[f]))], "symbolRotate": 0 if c < 0 else 180,
                      "label": {"formatter": f"{tipo} proyectado · {f:%m-%Y}"}})
    return {"symbol": "triangle", "symbolSize": 12,
            "itemStyle": {"color": color, "borderColor": p["superficie"], "borderWidth": 2},
            "label": {"show": False, "position": "top", "color": p["tinta"]}, "emphasis": {"label": {"show": True}},
            "data": datos}


def proyeccion(btc, proy, sigma, ultimo_dia, tema, estados=None, macro_real=None, meses_hist=24):
    """Gráfico principal: BTC real (diario) y las trayectorias proyectadas desde el ancla, con la banda ±1σ del
    escenario base. Con un ancla pasada se ve si la proyección se fue cumpliendo."""
    p = _pal(tema)
    kb = mb.clave_base(proy)
    base = proy[kb]
    ancla, fin_proy = base.index[0], base.index[-1]
    inicio = ancla - pd.DateOffset(months=meses_hist)
    idx = pd.date_range(inicio, max(fin_proy, ultimo_dia), freq="D")
    df = pd.DataFrame(index=idx)
    df["BTC real"] = btc.loc[inicio:ultimo_dia].reindex(idx)
    for k, s in proy.items():
        df[k] = mb.a_diario(s).reindex(idx)
    bd, sd = mb.a_diario(base), mb.sigma_diaria(sigma.reindex(base.index))
    df["Banda inferior"] = (bd * np.exp(-sd)).reindex(idx)
    df["Banda superior"] = (bd * np.exp(sd)).reindex(idx)
    df["Ancho de banda"] = df["Banda superior"] - df["Banda inferior"]
    if macro_real is not None:
        df["Con la macro real"] = mb.a_diario(macro_real).reindex(idx)
    df = df.round(0).rename_axis("Fecha").reset_index()

    verticales = [_vertical(ancla, f"Ancla {ancla:%m-%Y}", p)]
    if (ultimo_dia - ancla).days > 45 and ultimo_dia < idx[-1]:
        verticales.append(_vertical(ultimo_dia, "Hoy", p))
    series = [{**_LINEA, "name": "BTC real", "encode": {"x": "Fecha", "y": "BTC real"}, "z": 5,
               "lineStyle": {"width": 2, "color": p["tinta"]}, "itemStyle": {"color": p["tinta"]},
               "markLine": {"symbol": "none", "silent": True, "data": verticales}},
              # Banda: límite inferior invisible + ancho apilado encima (el tooltip muestra ambos límites)
              {"type": "line", "name": "Banda inferior", "stack": "banda", "showSymbol": False, "silent": True,
               "encode": {"x": "Fecha", "y": "Banda inferior"}, "lineStyle": {"opacity": 0},
               "tooltip": {"show": False}, "emphasis": {"disabled": True}},
              {"type": "line", "name": "Banda ±1σ", "stack": "banda", "showSymbol": False, "silent": True,
               "encode": {"x": "Fecha", "y": "Ancho de banda", "tooltip": ["Banda inferior", "Banda superior"]},
               "lineStyle": {"opacity": 0}, "itemStyle": {"color": p["base"]},
               "areaStyle": {"color": p["base"], "opacity": 0.13}, "emphasis": {"disabled": True}}]
    for k, s in proy.items():
        color = color_escenario(k, tema)
        serie = {**_LINEA, "name": k, "encode": {"x": "Fecha", "y": k}, "z": 4,
                 "lineStyle": {"width": 2, "type": "dashed", "color": color}, "itemStyle": {"color": color},
                 "endLabel": {"show": True, "formatter": f"{k.split(' ')[0]} ${s.iloc[-1]:,.0f}", "color": p["tinta"]},
                 "labelLayout": {"moveOverlap": "shiftY"}}
        if estados is not None and k in estados:
            serie["markPoint"] = _marcas_cruce(estados[k], s, color, p)
        series.append(serie)
    leyenda = ["BTC real", *proy, "Banda ±1σ"]
    if macro_real is not None:
        series.append({**_LINEA, "name": "Con la macro real", "encode": {"x": "Fecha", "y": "Con la macro real"}, "z": 4,
                       "lineStyle": {"width": 2, "type": "dotted", "color": p["macro"]}, "itemStyle": {"color": p["macro"]},
                       "endLabel": {"show": True, "formatter": f"Macro real ${macro_real.iloc[-1]:,.0f}",
                                    "color": p["tinta"]},
                       "labelLayout": {"moveOverlap": "shiftY"}})
        leyenda.append("Con la macro real")

    opcion = {
        "dataset": {"source": df},
        "legend": {"top": 0, "data": leyenda},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}, "valueFormatter": "dollar"},
        "grid": {"top": 56, "bottom": 56, "left": 72, "right": 140},
        "xAxis": {"type": "time"},
        "yAxis": {"type": "value", "scale": True, "axisLabel": {"formatter": "dollar"},
                  "axisPointer": {"label": {"formatter": "$%,d"}}},
        "dataZoom": _ZOOM,
        "series": series,
    }
    alt = (f"BTC real y proyección a 12 meses desde el cierre de {ancla:%m-%Y}: "
           + ", ".join(f"{k} ${s.iloc[-1]:,.0f}" for k, s in proy.items())
           + f"; banda ±1σ del escenario base entre ${bd.iloc[-1] * np.exp(-sd.iloc[-1]):,.0f} y "
             f"${bd.iloc[-1] * np.exp(sd.iloc[-1]):,.0f}")
    return opcion, alt


def _iso_hora(f):
    return f"{pd.Timestamp(f):%Y-%m-%dT%H:%M:%S}"


# Líneas diarias en un gráfico con BTC en velas intradía: en las filas intermedias no tienen dato, así que se unen
_DIARIA = {**_LINEA, "connectNulls": True}


def _btc_actual(precio_diario, intradia, inicio, intervalo="4h"):
    """Nombre y serie de BTC para los gráficos de comparación: velas intradía si las hay, si no, cierres diarios."""
    if intradia is not None and len(intradia):
        return f"BTC actual · {intervalo}", intradia.loc[inicio:]
    return "BTC actual · diario", precio_diario.loc[inicio:]


def comparacion_ciclo(comp, tema, dias_previos=60, intradia=None):
    """BTC del ciclo en curso (con el precio en vivo) frente a un ciclo anterior: ese ciclo alineado por su ATH y
    reescalado al ATH actual, y los caminos que seguiría BTC desde hoy si lo repitiera (misma caída y forma más
    parecida), con sus mínimos y las fechas de cada caída sombreadas. Escala logarítmica: un mismo % mide lo mismo.
    BTC va en velas de 4 h si se entrega `intradia` (con el precio en vivo al final); el ciclo anterior y los caminos,
    en cierres diarios."""
    p = _pal(tema)
    et, hoy, ahora = comp["etiqueta"], comp["hoy"], comp["precio_hoy"]
    inicio = comp["ath"] - pd.Timedelta(days=dias_previos)
    n_btc, btc = _btc_actual(comp["precio"], intradia, inicio)
    nombre_al = f"{et} alineado por ATH · diario"
    cols = {n_btc: btc, nombre_al: comp["alineado"]}
    for lec in comp["lecturas"].values():
        cols[lec["nombre"]] = lec["camino"]
    df = pd.DataFrame(cols).loc[inicio:].round(0).rename_axis("Fecha").reset_index()

    min_al = comp["minimos"].iloc[1]
    series = [
        {**_LINEA, "name": n_btc, "encode": {"x": "Fecha", "y": n_btc}, "z": 5,
         "lineStyle": {"width": 1.5, "color": p["tinta"]}, "itemStyle": {"color": p["tinta"]},
         "markPoint": {"symbol": "circle", "symbolSize": 11, "data": [{
             "name": "Ahora", "coord": [_iso_hora(comp["momento"]), round(ahora)],
             "itemStyle": {"color": p["tinta"], "borderColor": p["superficie"], "borderWidth": 2},
             "label": {"formatter": f"Ahora ${ahora:,.0f}\n{comp['momento']:%H:%M} UTC", "position": "left",
                       "color": p["tinta"], "fontWeight": "bold"}}]},
         "markLine": {"symbol": "none", "silent": True, "data": [
             _vertical(hoy, "Hoy", p),
             {"yAxis": round(comp["min_actual"]), "lineStyle": {"color": p["eje"], "type": "dashed", "width": 1},
              "label": {"formatter": f"Mínimo del ciclo ${comp['min_actual']:,.0f} ({comp['f_min_actual']:%d-%m-%Y})",
                        "position": "insideStartTop", "color": p["secundaria"]}}]}},
        {**_DIARIA, "name": nombre_al, "encode": {"x": "Fecha", "y": nombre_al},
         "lineStyle": {"width": 1.5, "type": "dotted", "color": p["secundaria"]}, "itemStyle": {"color": p["secundaria"]},
         "markPoint": {"symbol": "triangle", "symbolSize": 11, "symbolRotate": 180,
                       "itemStyle": {"color": p["secundaria"]},
                       "label": {"show": False, "position": "bottom", "color": p["tinta"]},
                       "emphasis": {"label": {"show": True}},
                       "data": [{"name": f"Mínimo de {et}", "coord": [_iso(min_al["Fecha"]), round(min_al["Precio mínimo"])],
                                 "label": {"formatter": f"Mínimo de {et} en este reloj: ${min_al['Precio mínimo']:,.0f}"}}]}},
    ]
    colores = {"caida": p["bajista"], "forma": p["violeta"]}
    cortos = {"caida": "Misma caída", "forma": "Forma"}
    for clave, lec in comp["lecturas"].items():
        color = colores[clave]
        caidas = [[{"name": f"{cortos[clave]}: caída {v1 / v0 - 1:+.0%} · {a:%d-%m-%Y} → {b:%d-%m-%Y}", "xAxis": _iso(a)},
                   {"xAxis": _iso(b)}] for a, b, v0, v1 in lec["caidas"]]
        series.append({
            **_DIARIA, "name": lec["nombre"], "encode": {"x": "Fecha", "y": lec["nombre"]}, "z": 4,
            "lineStyle": {"width": 2, "type": "dashed", "color": color}, "itemStyle": {"color": color},
            "endLabel": {"show": True, "formatter": cortos[clave], "color": p["tinta"]},
            "labelLayout": {"moveOverlap": "shiftY"},
            "markPoint": {"symbol": "triangle", "symbolSize": 13, "symbolRotate": 180,
                          "itemStyle": {"color": color, "borderColor": p["superficie"], "borderWidth": 2},
                          "label": {"position": "bottom", "color": p["tinta"]},
                          "data": [{"name": "Mínimo", "coord": [_iso(lec["f_minimo"]), round(lec["minimo"])],
                                    "label": {"formatter": f"Mín. ${lec['minimo']:,.0f}\n{lec['f_minimo']:%d-%m-%Y}"}}]},
            # Fechas de cada caída: franja vertical; su rótulo aparece al pasar el cursor
            "markArea": {"itemStyle": {"color": color, "opacity": 0.09},
                         "label": {"show": False, "position": "insideTop", "color": p["tinta"]},
                         "emphasis": {"label": {"show": True}}, "data": caidas}})

    opcion = {
        "dataset": {"source": df},
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}, "valueFormatter": "dollar"},
        "grid": {"top": 56, "bottom": 56, "left": 72, "right": 110},
        "xAxis": {"type": "time"},
        "yAxis": {"type": "log", "logBase": 10, "min": "dataMin", "max": "dataMax",
                  "axisLabel": {"formatter": "dollar"}, "axisPointer": {"label": {"formatter": "$%,d"}}},
        "dataZoom": _ZOOM,
        "series": series,
    }
    lc, lf = comp["lecturas"]["caida"], comp["lecturas"]["forma"]
    alt = (f"BTC del ciclo en curso, ahora ${ahora:,.0f}, frente a {et} alineado por su ATH; si repitiera {et} desde "
           f"hoy, el mínimo sería ${lc['minimo']:,.0f} ({lc['f_minimo']:%m-%Y}) por la misma caída y "
           f"${lf['minimo']:,.0f} ({lf['f_minimo']:%m-%Y}) por la forma más parecida")
    return opcion, alt


def capitulacion_ciclo(v2, tema, dias_vista=200, intradia=None):
    """v2: el ciclo de referencia desplazado para que su capitulación quede justo antes de hoy. Antes de hoy, su
    camino sobre el de BTC (¿calza la caída previa?); desde hoy, lo que seguiría si se repitiera, con las fechas de
    cada caída y el mínimo. Escala logarítmica. Arranca mostrando los últimos `dias_vista` días (zoom para ver más).
    BTC va en velas de 4 h si se entrega `intradia`; el ciclo de referencia, en cierres diarios."""
    p = _pal(tema)
    et, hoy, ahora = v2["etiqueta"], v2["hoy"], v2["precio_hoy"]
    n_pasado, n_futuro = f"{et} desplazado (antes de hoy) · diario", f"Si sigue como {et} (desde hoy) · diario"
    inicio = v2["ath"] - pd.Timedelta(days=60)
    n_btc, btc = _btc_actual(v2["precio"], intradia, inicio)
    df = (pd.DataFrame({n_btc: btc, n_pasado: v2["pasado"], n_futuro: v2["futuro"]})
          .loc[inicio:].round(0).rename_axis("Fecha").reset_index())

    marcas = []
    for f_mapa, precio, f_cap, r in v2["marcas"]:
        if f_mapa < inicio or f_mapa > hoy:
            continue
        elegida = f_cap == v2["capitulacion"]
        marcas.append({"name": "Capitulación", "coord": [_iso(f_mapa), round(float(precio))], "symbolRotate": 180,
                       "itemStyle": {"color": p["violeta"] if elegida else p["secundaria"]},
                       "label": {"show": elegida, "formatter": f"Capitulación {et}\n{f_cap:%d-%m-%Y} ({r:+.0%})"}})
    caidas = [[{"name": f"Caída {v1 / v0 - 1:+.0%} · {a:%d-%m-%Y} → {b:%d-%m-%Y}", "xAxis": _iso(a)}, {"xAxis": _iso(b)}]
              for a, b, v0, v1 in v2["caidas"]]
    series = [
        {**_LINEA, "name": n_btc, "encode": {"x": "Fecha", "y": n_btc}, "z": 5,
         "lineStyle": {"width": 1.5, "color": p["tinta"]}, "itemStyle": {"color": p["tinta"]},
         "markPoint": {"symbol": "circle", "symbolSize": 11, "data": [{
             "name": "Ahora", "coord": [_iso_hora(v2["momento"]), round(ahora)],
             "itemStyle": {"color": p["tinta"], "borderColor": p["superficie"], "borderWidth": 2},
             "label": {"formatter": f"Ahora ${ahora:,.0f}\n{v2['momento']:%H:%M} UTC", "position": "left",
                       "color": p["tinta"], "fontWeight": "bold"}}]},
         "markLine": {"symbol": "none", "silent": True, "data": [
             _vertical(hoy, "Hoy", p),
             {"yAxis": round(v2["min_actual"]), "lineStyle": {"color": p["eje"], "type": "dashed", "width": 1},
              "label": {"formatter": f"Mínimo del ciclo ${v2['min_actual']:,.0f} ({v2['f_min_actual']:%d-%m-%Y})",
                        "position": "insideStartTop", "color": p["secundaria"]}}]}},
        {**_DIARIA, "name": n_pasado, "encode": {"x": "Fecha", "y": n_pasado}, "z": 4,
         "lineStyle": {"width": 2, "type": "dotted", "color": p["violeta"]}, "itemStyle": {"color": p["violeta"]},
         "markPoint": {"symbol": "triangle", "symbolSize": 13, "data": marcas,
                       "label": {"position": "top", "color": p["tinta"]}, "emphasis": {"label": {"show": True}}}},
        {**_DIARIA, "name": n_futuro, "encode": {"x": "Fecha", "y": n_futuro}, "z": 4,
         "lineStyle": {"width": 2, "type": "dashed", "color": p["bajista"]}, "itemStyle": {"color": p["bajista"]},
         "endLabel": {"show": True, "formatter": f"Como {et}", "color": p["tinta"]},
         "markPoint": {"symbol": "triangle", "symbolSize": 13, "symbolRotate": 180,
                       "itemStyle": {"color": p["bajista"], "borderColor": p["superficie"], "borderWidth": 2},
                       "label": {"position": "bottom", "color": p["tinta"]},
                       "data": [{"name": "Mínimo", "coord": [_iso(v2["f_minimo"]), round(v2["minimo"])],
                                 "label": {"formatter": f"Mín. ${v2['minimo']:,.0f}\n{v2['f_minimo']:%d-%m-%Y}"}}]},
         "markArea": {"itemStyle": {"color": p["bajista"], "opacity": 0.09},
                      "label": {"show": False, "position": "insideTop", "color": p["tinta"]},
                      "emphasis": {"label": {"show": True}}, "data": caidas}},
    ]
    opcion = {
        "dataset": {"source": df},
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}, "valueFormatter": "dollar"},
        "grid": {"top": 56, "bottom": 56, "left": 72, "right": 110},
        "xAxis": {"type": "time"},
        "yAxis": {"type": "log", "logBase": 10, "min": "dataMin", "max": "dataMax",
                  "axisLabel": {"formatter": "dollar"}, "axisPointer": {"label": {"formatter": "$%,d"}}},
        "dataZoom": _zoom_desde(hoy - pd.Timedelta(days=dias_vista)),
        "series": series,
    }
    alt = (f"BTC frente a {et} desplazado para que su capitulación del {v2['capitulacion']:%d-%m-%Y} quede "
           f"{v2['desfase']} días antes de hoy (correlación {v2['correlacion']:.2f} en los últimos {v2['ventana']} "
           f"días); si siguiera igual, el mínimo sería ${v2['minimo']:,.0f} el {v2['f_minimo']:%d-%m-%Y}")
    return opcion, alt


def rebote_ciclo(v3, tema, dias_antes=60, dias_despues=150, intradia=None):
    """v3: BTC ya tocó su piso y rebota. El fondo de una capitulación del ciclo de referencia queda sobre el piso de
    BTC, con sus variaciones escaladas para que el primer rebote llegue al objetivo; desde ahí, lo que seguiría si se
    repitiera. Escala logarítmica. Arranca mostrando de `dias_antes` días antes de hoy a `dias_despues` después.
    BTC va en velas de 4 h si se entrega `intradia`; el ciclo de referencia, en cierres diarios."""
    p = _pal(tema)
    et, hoy, ahora = v3["etiqueta"], v3["hoy"], v3["precio_hoy"]
    piso, objetivo = v3["piso"], v3["objetivo"]
    n_pasado, n_futuro = f"{et} hasta su fondo (desplazado) · diario", f"Si rebota como {et} · diario"
    inicio = v3["ath"] - pd.Timedelta(days=60)
    n_btc, btc = _btc_actual(v3["precio"], intradia, inicio)
    df = (pd.DataFrame({n_btc: btc, n_pasado: v3["pasado"], n_futuro: v3["futuro"]})
          .loc[inicio:].round(0).rename_axis("Fecha").reset_index())
    color = p["alcista"]

    def triangulo(nombre, f, v, texto, arriba):
        return {"name": nombre, "coord": [_iso_hora(f), round(float(v))], "symbolRotate": 0 if arriba else 180,
                "label": {"formatter": texto, "position": "top" if arriba else "bottom"}}

    puntos = [triangulo("Rebote", v3["f_rebote"], objetivo, f"Rebote ${objetivo:,.0f}\n{v3['f_rebote']:%d-%m-%Y}", True)]
    if v3["f_vuelta"] is not None:
        puntos.append(triangulo("Vuelta abajo", v3["f_vuelta"], v3["vuelta"],
                                f"${v3['vuelta']:,.0f}\n{v3['f_vuelta']:%d-%m-%Y}", False))
    if v3["f_minimo"] not in (v3["f_vuelta"], v3["dia0"]):
        puntos.append(triangulo("Mínimo", v3["f_minimo"], v3["minimo"],
                                f"Mín. ${v3['minimo']:,.0f}\n{v3['f_minimo']:%d-%m-%Y}", False))
    caidas = [[{"name": f"Caída {v1 / v0 - 1:+.0%} · {a:%d-%m-%Y} → {b:%d-%m-%Y}", "xAxis": _iso_hora(a)},
               {"xAxis": _iso_hora(b)}] for a, b, v0, v1 in v3["caidas"]]
    f_cap, p_cap = v3["marca_cap"]
    horizontal = {"lineStyle": {"type": "dashed", "width": 1}, "label": {"position": "insideEndTop"}}
    series = [
        {**_LINEA, "name": n_btc, "encode": {"x": "Fecha", "y": n_btc}, "z": 5,
         "lineStyle": {"width": 1.5, "color": p["tinta"]}, "itemStyle": {"color": p["tinta"]},
         "markPoint": {"symbol": "circle", "symbolSize": 11, "data": [{
             "name": "Ahora", "coord": [_iso_hora(v3["momento"]), round(ahora)],
             "itemStyle": {"color": p["tinta"], "borderColor": p["superficie"], "borderWidth": 2},
             "label": {"formatter": f"Ahora ${ahora:,.0f}\n{v3['momento']:%H:%M} UTC", "position": "left",
                       "color": p["tinta"], "fontWeight": "bold"}}]},
         "markLine": {"symbol": "none", "silent": True, "data": [
             _vertical(hoy, "Hoy", p),
             {"yAxis": round(piso), **horizontal, "lineStyle": {**horizontal["lineStyle"], "color": p["rojo"]},
              "label": {**horizontal["label"], "color": p["secundaria"],
                        "formatter": f"Piso ${piso:,.0f} ({v3['f_piso']:%d-%m %H:%M} UTC)"}},
             {"yAxis": round(objetivo), **horizontal, "lineStyle": {**horizontal["lineStyle"], "color": color},
              "label": {**horizontal["label"], "color": p["secundaria"], "formatter": f"Rebote ${objetivo:,.0f}"}}]}},
        {**_DIARIA, "name": n_pasado, "encode": {"x": "Fecha", "y": n_pasado}, "z": 4,
         "lineStyle": {"width": 2, "type": "dotted", "color": p["violeta"]}, "itemStyle": {"color": p["violeta"]},
         "markPoint": {"symbol": "triangle", "symbolSize": 13, "symbolRotate": 180,
                       "itemStyle": {"color": p["violeta"], "borderColor": p["superficie"], "borderWidth": 2},
                       "label": {"position": "top", "color": p["tinta"]},
                       "data": [{"name": "Capitulación", "coord": [_iso_hora(f_cap), round(float(p_cap))],
                                 "label": {"formatter": f"Capitulación {et}\n{v3['capitulacion']:%d-%m-%Y} "
                                                        f"({v3['caida_capitulacion']:+.0%})"}}]}},
        {**_DIARIA, "name": n_futuro, "encode": {"x": "Fecha", "y": n_futuro}, "z": 4,
         "lineStyle": {"width": 2, "type": "dashed", "color": color}, "itemStyle": {"color": color},
         "endLabel": {"show": True, "formatter": f"Rebota como {et}", "color": p["tinta"]},
         "markPoint": {"symbol": "triangle", "symbolSize": 13,
                       "itemStyle": {"color": color, "borderColor": p["superficie"], "borderWidth": 2},
                       "label": {"color": p["tinta"]}, "data": puntos},
         "markArea": {"itemStyle": {"color": color, "opacity": 0.09},
                      "label": {"show": False, "position": "insideTop", "color": p["tinta"]},
                      "emphasis": {"label": {"show": True}}, "data": caidas}},
    ]
    desde, hasta = _iso(hoy - pd.Timedelta(days=dias_antes)), _iso(hoy + pd.Timedelta(days=dias_despues))
    opcion = {
        "dataset": {"source": df},
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}, "valueFormatter": "dollar"},
        "grid": {"top": 56, "bottom": 56, "left": 72, "right": 110},
        "xAxis": {"type": "time"},
        "yAxis": {"type": "log", "logBase": 10, "min": "dataMin", "max": "dataMax",
                  "axisLabel": {"formatter": "dollar"}, "axisPointer": {"label": {"formatter": "$%,d"}}},
        "dataZoom": [{"type": "inside", "startValue": desde, "endValue": hasta},
                     {"type": "slider", "height": 18, "bottom": 8, "startValue": desde, "endValue": hasta}],
        "series": series,
    }
    rompe = (f"rompe el piso el {v3['rompe']:%d-%m-%Y}" if v3["rompe"] is not None
             else "no rompe el piso en 12 meses")
    alt = (f"BTC con piso en ${piso:,.0f} y rebote a ${objetivo:,.0f} hacia el {v3['f_rebote']:%d-%m-%Y}, como tras el "
           f"fondo de {et} del {v3['fondo']:%d-%m-%Y}; después {rompe}, y su mínimo en 12 meses sería "
           f"${v3['minimo']:,.0f} el {v3['f_minimo']:%d-%m-%Y}")
    return opcion, alt


def medias_moviles(historia, tema, dias=730):
    """BTC diario con SMA corta y larga, el régimen de cruce de la muerte sombreado y cada cruce marcado. Muestra
    los últimos `dias`; con el zoom se recorre toda la historia desde 2014."""
    p = _pal(tema)
    h = historia[["BTC", "SMA_C", "SMA_L", "cruce_muerte"]].dropna()
    corta, larga = f"SMA{mb.SMA_CORTA}", f"SMA{mb.SMA_LARGA}"
    df = (h[["BTC", "SMA_C", "SMA_L"]].rename(columns={"BTC": "BTC diario", "SMA_C": corta, "SMA_L": larga})
          .round(0).rename_axis("Fecha").reset_index())
    est = h["cruce_muerte"]
    muerte = est == 1
    tramos = [[{"xAxis": _iso(g.index[0])}, {"xAxis": _iso(g.index[-1])}]
              for _, g in est[muerte].groupby((muerte != muerte.shift()).cumsum()[muerte])]
    cambios = est.diff()
    marcas = []
    for f, c in cambios[cambios.abs() > 0].items():
        tipo = "Cruce de la muerte" if c > 0 else "Cruce dorado"
        marcas.append({"name": tipo, "coord": [_iso(f), round(float(h.at[f, "SMA_L"]))],
                       "symbolRotate": 180 if c > 0 else 0,
                       "itemStyle": {"color": p["rojo"] if c > 0 else p["verde"], "borderColor": p["superficie"],
                                     "borderWidth": 2},
                       "label": {"formatter": f"{tipo} · {f:%d-%m-%Y}"}})
    series = [
        {**_LINEA, "name": "BTC diario", "encode": {"x": "Fecha", "y": "BTC diario"},
         "lineStyle": {"width": 1, "color": p["tinta"]}, "itemStyle": {"color": p["tinta"]},
         "markArea": {"silent": True, "itemStyle": {"color": p["rojo"], "opacity": 0.08}, "data": tramos}},
        {**_LINEA, "name": corta, "encode": {"x": "Fecha", "y": corta},
         "lineStyle": {"width": 2, "color": p["bajista"]}, "itemStyle": {"color": p["bajista"]}},
        {**_LINEA, "name": larga, "encode": {"x": "Fecha", "y": larga}, "z": 3,
         "lineStyle": {"width": 2, "color": p["base"]}, "itemStyle": {"color": p["base"]},
         "markPoint": {"symbol": "triangle", "symbolSize": 13, "data": marcas,
                       "label": {"show": False, "position": "top", "color": p["tinta"]},
                       "emphasis": {"label": {"show": True}}}},
    ]
    opcion = {
        "dataset": {"source": df},
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}, "valueFormatter": "dollar"},
        "grid": _REJILLA,
        "xAxis": {"type": "time"},
        "yAxis": {"type": "value", "scale": True, "axisLabel": {"formatter": "dollar"},
                  "axisPointer": {"label": {"formatter": "$%,d"}}},
        "dataZoom": _zoom_desde(h.index[-1] - pd.Timedelta(days=dias)),
        "series": series,
    }
    u = h.iloc[-1]
    alt = (f"BTC con sus medias de {mb.SMA_CORTA} y {mb.SMA_LARGA} días; hoy la {corta} está "
           f"{u['SMA_C'] / u['SMA_L'] - 1:+.1%} frente a la {larga}; {len(marcas)} cruces desde 2015")
    return opcion, alt


def ciclo_halving(historia, ciclos, fz, tema):
    """Ciclo de 4 años en escala log: BTC, ATH acumulado, SMA de 200 semanas, halvings, máximo y mínimo de cada
    ciclo y la zona central de fondo del ciclo en curso."""
    p = _pal(tema)
    sma = f"SMA {mb.SMA_SEMANAS} semanas"
    h = historia[["BTC", "ATH", "SMA_200S"]].dropna(subset=["BTC"])
    df = (h.rename(columns={"BTC": "BTC diario", "ATH": "Máximo histórico (ATH)", "SMA_200S": sma})
          .round(0).rename_axis("Fecha").reset_index())
    halvings = [_vertical(f, f"Halving {f:%Y}", p) for f in mb.HALVINGS if f >= h.index[0]]
    marcas = []
    for _, c in ciclos.iterrows():
        if pd.notna(c["BTC máximo"]) and c["Máximo"] >= h.index[0]:
            marcas.append({"name": "Máximo del ciclo", "coord": [_iso(c["Máximo"]), round(float(c["BTC máximo"]))],
                           "symbolRotate": 180, "itemStyle": {"color": p["verde"]},
                           "label": {"formatter": f"Máx. ${c['BTC máximo']:,.0f}", "position": "top"}})
        ok = bool(c["Mínimo confirmado"])
        marcas.append({"name": "Mínimo del ciclo", "coord": [_iso(c["Mínimo"]), round(float(c["BTC mínimo"]))],
                       "itemStyle": {"color": p["rojo"] if ok else p["superficie"], "borderColor": p["rojo"],
                                     "borderWidth": 2},
                       "label": {"formatter": f"Mín. ${c['BTC mínimo']:,.0f}" + ("" if ok else " (sin confirmar)"),
                                 "position": "bottom"}})
    q1, _, q3 = fz["zona"]
    series = [
        {**_LINEA, "name": "BTC diario", "encode": {"x": "Fecha", "y": "BTC diario"}, "z": 3,
         "lineStyle": {"width": 1, "color": p["tinta"]}, "itemStyle": {"color": p["tinta"]},
         "markLine": {"symbol": "none", "silent": True, "data": halvings},
         "markPoint": {"symbol": "triangle", "symbolSize": 12, "data": marcas,
                       "label": {"color": p["tinta"], "fontSize": 11}},
         # Zona de fondo: franja angosta al final de 12 años de historia; su rótulo aparece al pasar el cursor
         "markArea": {"itemStyle": {"color": p["rojo"], "opacity": 0.14},
                      "label": {"show": False, "position": "insideTopRight", "color": p["tinta"]},
                      "emphasis": {"label": {"show": True}},
                      "data": [[{"name": f"Zona central de fondo ${q1:,.0f}–${q3:,.0f}", "xAxis": _iso(fz["f_ath"]),
                                 "yAxis": round(q1)}, {"xAxis": _iso(h.index[-1]), "yAxis": round(q3)}]]}},
        {**_LINEA, "name": "Máximo histórico (ATH)", "encode": {"x": "Fecha", "y": "Máximo histórico (ATH)"},
         "lineStyle": {"width": 1.5, "color": p["verde"]}, "itemStyle": {"color": p["verde"]}},
        {**_LINEA, "name": sma, "encode": {"x": "Fecha", "y": sma},
         "lineStyle": {"width": 2, "color": p["violeta"]}, "itemStyle": {"color": p["violeta"]}},
    ]
    opcion = {
        "dataset": {"source": df},
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "axisPointer": {"type": "cross"}, "valueFormatter": "dollar"},
        "grid": _REJILLA,
        "xAxis": {"type": "time"},
        "yAxis": {"type": "log", "logBase": 10, "min": "dataMin", "max": "dataMax",
                  "axisLabel": {"formatter": "dollar"}, "axisPointer": {"label": {"formatter": "$%,d"}}},
        "dataZoom": _ZOOM,
        "series": series,
    }
    alt = (f"BTC en escala logarítmica desde 2014 con los halvings, el máximo y el mínimo de cada ciclo y la SMA de "
           f"{mb.SMA_SEMANAS} semanas; zona central de fondo del ciclo en curso entre ${q1:,.0f} y ${q3:,.0f}")
    return opcion, alt


def correlacion_movil(m, tema):
    """Correlación móvil de 12 meses entre el retorno de BTC y el cambio del bono 10Y, coloreada por signo."""
    p = _pal(tema)
    nombre, pos, neg = "Correlación 12 meses", "Cobertura fiscal (correlación +)", "Tasa libre de riesgo (correlación −)"
    corr = m["ret_btc"].rolling(12).corr(m["d10y"]).dropna()
    # Se agregan los cruces por cero (interpolados) para que las dos áreas cambien de color justo donde cruza la línea
    pares = list(corr.items())
    ceros = {f0 + (f1 - f0) * (v0 / (v0 - v1)): 0.0 for (f0, v0), (f1, v1) in zip(pares, pares[1:]) if v0 * v1 < 0}
    s = pd.concat([corr, pd.Series(ceros, dtype=float)]).sort_index()
    df = pd.DataFrame({nombre: s, pos: s.clip(lower=0), neg: s.clip(upper=0)}).round(3).rename_axis("Fecha").reset_index()
    area = {"type": "line", "showSymbol": False, "silent": True, "lineStyle": {"opacity": 0}, "tooltip": {"show": False},
            "emphasis": {"disabled": True}}
    opcion = {
        "dataset": {"source": df},
        "legend": {"top": 0, "data": [{"name": pos, "icon": "rect"}, {"name": neg, "icon": "rect"}]},
        "tooltip": {"trigger": "axis", "valueFormatter": "%+.2f"},
        "grid": _REJILLA,
        "xAxis": {"type": "time"},
        "yAxis": {"type": "value", "min": -1, "max": 1, "axisLabel": {"formatter": "%+.1f"}},
        "series": [
            {**area, "name": pos, "encode": {"x": "Fecha", "y": pos}, "itemStyle": {"color": p["base"]},
             "areaStyle": {"color": p["base"], "opacity": 0.3}},
            {**area, "name": neg, "encode": {"x": "Fecha", "y": neg}, "itemStyle": {"color": p["rojo"]},
             "areaStyle": {"color": p["rojo"], "opacity": 0.3}},
            {**_LINEA, "name": nombre, "encode": {"x": "Fecha", "y": nombre}, "z": 3,
             "lineStyle": {"width": 2, "color": p["tinta"]}, "itemStyle": {"color": p["tinta"]},
             "markLine": {"symbol": "none", "silent": True, "label": {"show": False},
                          "lineStyle": {"color": p["eje"], "type": "solid", "width": 1}, "data": [{"yAxis": 0}]}}],
    }
    alt = (f"Correlación móvil de 12 meses entre el retorno de BTC y el cambio del bono 10Y; hoy {corr.iloc[-1]:+.2f} "
           f"({'cobertura fiscal' if corr.iloc[-1] >= 0 else 'tasa libre de riesgo'})")
    return opcion, alt


def prob_markov(mk, tema):
    """Probabilidad suavizada del régimen 'Cobertura fiscal' del Markov-Switching."""
    p = _pal(tema)
    nombre = "Prob. régimen 'Cobertura fiscal'"
    df = mk["prob_pos"].rename(nombre).round(3).rename_axis("Fecha").reset_index()
    opcion = {
        "dataset": {"source": df},
        "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
        "grid": {**_REJILLA, "top": 24},
        "xAxis": {"type": "time"},
        "yAxis": {"type": "value", "min": 0, "max": 1, "axisLabel": {"formatter": "percent"}},
        "series": [{**_LINEA, "name": nombre, "encode": {"x": "Fecha", "y": nombre},
                    "lineStyle": {"width": 2, "color": p["base"]}, "itemStyle": {"color": p["base"]},
                    "areaStyle": {"color": p["base"], "opacity": 0.15},
                    "markLine": {"symbol": "none", "silent": True,
                                 "lineStyle": {"color": p["eje"], "type": "solid", "width": 1},
                                 "label": {"formatter": "50 %", "position": "end", "color": p["secundaria"]},
                                 "data": [{"yAxis": 0.5}]}}],
    }
    alt = f"Probabilidad del régimen 'Cobertura fiscal' en el tiempo; hoy {mk['prob_pos'].iloc[-1]:.0%}"
    return opcion, alt


def flujos_etf(etf, tema):
    """Flujos netos mensuales de los ETF de BTC al contado, coloreados por signo."""
    p = _pal(tema)
    fm = etf["mensual"]
    df = pd.DataFrame({"Mes": fm.index.strftime("%m-%Y"), "Flujo neto (USD miles de millones)": fm.round(2).values})
    opcion = {
        "dataset": {"source": df},
        "visualMap": {"type": "piecewise", "dimension": 1, "seriesIndex": 0, "orient": "horizontal", "top": 0,
                      "left": "center", "pieces": [{"lt": 0, "label": "Salidas netas", "color": p["bajista"]},
                                                   {"gte": 0, "label": "Entradas netas", "color": p["base"]}]},
        "tooltip": {"trigger": "axis", "valueFormatter": "%+.1f mil millones USD"},
        "grid": _REJILLA,
        "xAxis": {"type": "category"},
        "yAxis": {"type": "value", "name": "USD miles de millones", "axisLabel": {"formatter": "%+.0f"}},
        "series": [{"type": "bar", "name": "Flujo neto", "encode": {"x": "Mes", "y": "Flujo neto (USD miles de millones)"},
                    "barMaxWidth": 18}],
    }
    alt = (f"Flujos netos mensuales de los ETF de BTC al contado desde enero de 2024; último mes "
           f"{fm.iloc[-1]:+.1f} mil millones de dólares")
    return opcion, alt


def equilibrio_ecm(m, ecm, tema):
    """Precio real de BTC frente a su nivel de equilibrio macro del ECM."""
    p = _pal(tema)
    df = (pd.DataFrame({"BTC real": m["BTC"], "Equilibrio ECM": np.exp(ecm["equilibrio"])})
          .round(0).rename_axis("Fecha").reset_index())
    opcion = {
        "dataset": {"source": df},
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "dollar"},
        "grid": _REJILLA,
        "xAxis": {"type": "time"},
        "yAxis": {"type": "value", "axisLabel": {"formatter": "dollar"}},
        "dataZoom": _ZOOM,
        "series": [{**_LINEA, "name": "BTC real", "encode": {"x": "Fecha", "y": "BTC real"}, "z": 3,
                    "lineStyle": {"width": 2, "color": p["tinta"]}, "itemStyle": {"color": p["tinta"]}},
                   {**_LINEA, "name": "Equilibrio ECM", "encode": {"x": "Fecha", "y": "Equilibrio ECM"},
                    "lineStyle": {"width": 2, "color": p["base"]}, "itemStyle": {"color": p["base"]}}],
    }
    alt = f"Precio de BTC frente a su equilibrio macro; brecha actual {np.exp(ecm['brecha'].iloc[-1]) - 1:+.0%}"
    return opcion, alt


def precision_por_horizonte(prec, tema):
    """Backtest: qué tan seguido el cierre real cayó dentro de la banda ±1σ y acertó la dirección, por horizonte."""
    p = _pal(tema)
    g = prec.groupby("Horizonte").agg(dentro=("Dentro ±1σ", "mean"), direccion=("Dirección", "mean"),
                                      casos=("Error", "size"))
    df = pd.DataFrame({"Horizonte": [f"{h} m" for h in g.index], "Dentro de la banda ±1σ": g["dentro"].round(3).values,
                       "Dirección acertada": g["direccion"].round(3).values, "Casos": g["casos"].values})
    referencia = {"symbol": "none", "silent": True, "lineStyle": {"type": "solid", "width": 1}}
    opcion = {
        "dataset": {"source": df},
        "legend": {"top": 0},
        "tooltip": {"trigger": "axis", "valueFormatter": "percent"},
        "grid": {**_REJILLA, "right": 150},
        "xAxis": {"type": "category", "name": "Meses después del ancla", "nameLocation": "middle", "nameGap": 28},
        "yAxis": {"type": "value", "min": 0, "max": 1, "axisLabel": {"formatter": "percent"}},
        "series": [{"type": "bar", "name": "Dentro de la banda ±1σ", "barGap": "10%",
                    "encode": {"x": "Horizonte", "y": "Dentro de la banda ±1σ"}, "itemStyle": {"color": p["base"]},
                    "markLine": {**referencia, "lineStyle": {**referencia["lineStyle"], "color": p["base"]},
                                 "label": {"formatter": "68 %: banda bien calibrada", "position": "end",
                                           "color": p["tinta"]},
                                 "data": [{"yAxis": 0.68}]}},
                   {"type": "bar", "name": "Dirección acertada",
                    "encode": {"x": "Horizonte", "y": "Dirección acertada"}, "itemStyle": {"color": p["bajista"]},
                    "markLine": {**referencia, "lineStyle": {**referencia["lineStyle"], "color": p["bajista"]},
                                 "label": {"formatter": "50 %: azar", "position": "end", "color": p["tinta"]},
                                 "data": [{"yAxis": 0.5}]}}],
    }
    alt = (f"Backtest de {prec['Ancla'].nunique()} meses: a 12 meses el cierre real cayó dentro de la banda ±1σ en "
           f"{g['dentro'].iloc[-1]:.0%} de los casos y la dirección acertó en {g['direccion'].iloc[-1]:.0%}")
    return opcion, alt
