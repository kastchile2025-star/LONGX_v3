"""
Panel web local del modelo BTC vs. Fed (LongX).

    .venv\\Scripts\\streamlit.exe run app.py --server.port 8501

Los datos, los modelos y el backtest de seguimiento se calculan una vez por día (o al pulsar "Recargar datos").
Mover los controles de FedWatch solo recalcula la tasa esperada, los escenarios y la proyección.
Cada día se guarda la proyección en datos/seguimiento/proyecciones.csv para ver después si se cumplió.
"""
import io
from contextlib import redirect_stdout
from types import SimpleNamespace

import matplotlib
matplotlib.use("Agg")
import numpy as np
import pandas as pd
import streamlit as st

import graficos_interactivos as gi
import modelo_btc_macro as mb

st.set_page_config(page_title="LongX · BTC vs. Fed", page_icon=":material/currency_bitcoin:", layout="wide")


# ------------------------------------------------------------------------------
# Datos, modelos y backtest (caché por día)
# ------------------------------------------------------------------------------
@st.cache_resource(show_spinner="Descargando datos, estimando los modelos y el backtest de 24 meses "
                                "(alrededor de 1 minuto)…")
def cargar(dia: str):
    hoy = pd.Timestamp(dia)
    buf = io.StringIO()
    with redirect_stdout(buf):
        d, m, fechas_ipc, flujos, ultimo_dia, historia = mb.construir_datos(hoy)
        ecm = mb.estimar_ecm(m)
        ecm_alt = mb.estimar_ecm(m, mb.CONTROLES_ECM_ALT)
        etf = mb.modelo_etf(flujos, ecm, ultimo_dia)
        mk = mb.modelo_markov(m)
        fechas_futuras = pd.date_range(start=m.index[-1], periods=mb.HORIZONTE_MESES + 1, freq="ME")
        gm = mb.modelo_garch(d, fechas_ipc)
        es = mb.estudio_eventos(d, ultimo_dia)
        cz = mb.estudio_cruces(historia, m, ultimo_dia)
        corr = mb.tabla_correlaciones(d, m)
        ciclos = mb.tabla_ciclos_fed(d, ultimo_dia)
        # Análogos y backtest: no dependen de FedWatch, así que se calculan una vez por día
        an = mb.estudio_analogos(historia, cz["ciclos"], ultimo_dia)
        bt = mb.backtest(m, d, flujos, fechas_ipc)
        prec = mb.precision_backtest(bt, m)
    return dict(hoy=hoy, d=d, m=m, fechas_ipc=fechas_ipc, ultimo_dia=ultimo_dia, ecm=ecm, ecm_alt=ecm_alt, etf=etf, mk=mk,
                historia=historia, an=an, bt=bt, prec=prec,
                fechas_futuras=fechas_futuras, gm=gm, es=es, cz=cz, corr=corr, ciclos=ciclos, log=buf.getvalue())


# ------------------------------------------------------------------------------
# Formato
# ------------------------------------------------------------------------------
TEMA = st.context.theme.type or "light"
# Texto con signo (verde/rojo de "sube/baja"): el signo +/− también va en el número, así que no depende del color
TEXTO_SIGNO = {"light": ("#006c10", "#dc3c3d"), "dark": ("#53c556", "#eb6263")}[TEMA]


def fmt_pct(x, dec=1):
    return "n/d" if pd.isna(x) else f"{x:+.{dec}%}"


def usd(x):
    """Dólares para texto con markdown (dos $ sueltos se leen como una fórmula)."""
    return f"\\${x:,.0f}"


def color_signo(x):
    if not isinstance(x, (int, float, np.integer, np.floating)) or pd.isna(x) or x == 0:
        return ""
    return f"color: {TEXTO_SIGNO[0] if x > 0 else TEXTO_SIGNO[1]}"


def fondo_divergente(x, tope):
    """Fondo azul (positivo) o rojo (negativo), más intenso cuanto mayor el valor absoluto, hasta `tope`."""
    if not isinstance(x, (int, float, np.integer, np.floating)) or pd.isna(x):
        return ""
    a = min(abs(x) / tope, 1) * 0.5
    r, g, b = (37, 125, 224) if x > 0 else (236, 70, 71)
    return f"background-color: rgba({r}, {g}, {b}, {a:.2f})"


def tabla(df, pct=(), pct0=(), usd_cols=(), dec=None, fechas=(), signo=(), divergente=(), tope=0.6, vacio="n/d",
          **kw):
    """st.dataframe con los números como números (se ordenan bien y se alinean a la derecha) y formato legible."""
    fmt = {c: "{:+.1%}" for c in pct} | {c: "{:+.0%}" for c in pct0} | {c: "${:,.0f}" for c in usd_cols}
    fmt |= {c: (lambda f: f"{pd.Timestamp(f):%d-%m-%Y}") for c in fechas}
    fmt |= dec or {}
    # st.dataframe muestra "None" en las celdas vacías aunque el Styler tenga na_rep: se reemplazan por texto
    df = df.copy()
    config = dict(kw.pop("column_config", None) or {})
    for c in df.columns:
        if df[c].isna().any():
            numerica = pd.api.types.is_numeric_dtype(df[c])
            df[c] = df[c].astype(object).where(df[c].notna(), vacio)
            if numerica:   # al pasar a texto se alinearía a la izquierda
                config.setdefault(c, st.column_config.Column(alignment="right"))
    kw["column_config"] = config or None
    fmt = {c: (lambda x, f=f: x if isinstance(x, str) else (f.format(x) if isinstance(f, str) else f(x)))
           for c, f in fmt.items()}
    sty = df.style.format(fmt)
    if len(signo):
        sty = sty.map(color_signo, subset=list(signo))
    if len(divergente):
        sty = sty.map(lambda x: fondo_divergente(x, tope), subset=list(divergente))
    st.dataframe(sty, **kw)


def fmt_fedwatch(texto):
    """'-25:0.0000,0:2.0000,...' -> '-25 pb 0 % · +0 pb 2 % · ...'"""
    try:
        return " · ".join(f"{int(a):+d} pb {float(b):.0f} %" for a, b in (x.split(":") for x in str(texto).split(",")))
    except ValueError:
        return str(texto)


def fila():
    """Fila de indicadores: todas las tarjetas con el mismo ancho y la misma altura."""
    return st.container(horizontal=True, vertical_alignment="distribute")


COLS_RETORNO =["Desde máx. 12m", "Retorno 180d previos", "Desde ATH", "Vs. mínimo del ciclo"] + \
               [f"{h} días" for h in mb.HORIZONTES_CRUCE] + ["Caída máx. 180d", "Subida máx. 180d"]


def tabla_eventos(df, **kw):
    """Tablas de cruces y análogos: fechas, precios, retornos con color por signo y el resto con sus unidades."""
    df = df.copy()
    ret = [c for c in COLS_RETORNO if c in df.columns]
    dec = {"Distancia": "{:.2f}", "Correlación": "{:.2f}", "Correlación del ciclo": "{:.2f}",
           "RMSE del ciclo": "{:.3f}", "Mes del ciclo": "{:.0f}", "Meses desde el mínimo": "{:+.1f}",
           "Fed 6m después": "{:+.2f} pp", "Ajuste vs. camino plano": "{:.0%}"}
    tabla(df, pct0=ret, usd_cols=[c for c in ("BTC",) if c in df.columns],
          dec={k: v for k, v in dec.items() if k in df.columns},
          fechas=[c for c in ("Fecha", "Fecha equivalente") if c in df.columns], signo=ret, **kw)


# ------------------------------------------------------------------------------
# Barra lateral: FedWatch
# ------------------------------------------------------------------------------
PBS = list(mb.FEDWATCH_PCT)
for _pb, _v in mb.FEDWATCH_PCT.items():
    st.session_state.setdefault(f"fwp{_pb}", int(round(_v)))


def normalizar():
    """Reescala las probabilidades a enteros que suman 100 (método del mayor resto)."""
    vals = {pb: st.session_state[f"fwp{pb}"] for pb in PBS}
    tot = sum(vals.values())
    if tot <= 0:
        return
    exactos = {pb: v * 100 / tot for pb, v in vals.items()}
    enteros = {pb: int(np.floor(x)) for pb, x in exactos.items()}
    for pb in sorted(exactos, key=lambda k: exactos[k] - enteros[k], reverse=True)[:100 - sum(enteros.values())]:
        enteros[pb] += 1
    for pb, v in enteros.items():
        st.session_state[f"fwp{pb}"] = v


with st.sidebar:
    st.header("CME FedWatch")
    st.caption("Probabilidad (%) de cada resultado en la próxima reunión del FOMC, copiada de CME FedWatch.")
    valores = {pb: st.number_input(f"{pb:+d} pb", min_value=0, max_value=100, step=1, key=f"fwp{pb}") for pb in PBS}
    total = sum(valores.values())
    st.progress(min(total, 100) / 100, text=f"Suma: {total} %")
    if total != 100:
        st.warning(f"Suman {total} %, no 100 %. "
                   + ("El modelo usa los valores reescalados a 100 %." if total else "Ingresa al menos una."),
                   icon=":material/warning:")
        st.button("Normalizar a 100 %", on_click=normalizar, disabled=total == 0, width="stretch")
    fecha_fw = st.date_input("Fecha de las probabilidades", value=pd.Timestamp(mb.FEDWATCH_FECHA).date(),
                             format="DD/MM/YYYY")
    prob27 = st.slider("Prob. acumulada de alzas en 2027 (%)", 0, 100, int(round(mb.PROB_ALZAS_ADICIONALES_2027 * 100)),
                       help="Mueve la deriva del bono 5Y y del dólar en el escenario base.")
    st.divider()
    if st.button("Recargar datos", icon=":material/refresh:", width="stretch",
                 help="Vuelve a descargar los datos y a estimar los modelos (alrededor de 1 minuto)."):
        cargar.clear()

st.title("LongX · BTC vs. Fed")
if total == 0:
    st.error("Ingresa las probabilidades FedWatch en la barra lateral.")
    st.stop()

dia_utc = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
R = cargar(f"{dia_utc:%Y-%m-%d}")
d, m, ecm, etf, mk, gm, es, cz = R["d"], R["m"], R["ecm"], R["etf"], R["mk"], R["gm"], R["es"], R["cz"]
ultimo_dia = R["ultimo_dia"]

args = SimpleNamespace(fedwatch=",".join(f"{pb}:{v * 100 / total:.4f}" for pb, v in valores.items()),
                       fecha_fedwatch=f"{fecha_fw:%Y-%m-%d}", prob_alzas_2027=None)
probs, e_dr, _, proxima, avisos = mb.preparar_fedwatch(args, R["hoy"])

escenarios = mb.preparar_escenarios(e_dr, prob27 / 100)
proy, estados = mb.proyectar(m, d, ecm, etf, escenarios, R["fechas_futuras"])
sigma_acum, vol_mes1 = mb.bandas_garch(gm, R["fechas_futuras"], estados["Base (FedWatch)"])
proy_alt, _ = mb.proyectar(m, d, R["ecm_alt"], etf, escenarios, R["fechas_futuras"])
comp = mb.comparar_ecm(ecm, R["ecm_alt"], proy, proy_alt)
fz = mb.estimar_fondo(R["historia"], cz["ciclos"], ultimo_dia, proy, sigma_acum)
ancla = m["BTC"].iloc[-1]
ancla_actual = m.index[-1]
seg_actual = mb.evaluar_seguimiento(proy, sigma_acum, d["BTC"], ultimo_dia)

# Registro diario de la proyección (para ver después si se cumplió). Solo se reescribe si cambian los supuestos.
firma = (f"{R['hoy']:%Y-%m-%d}", args.fedwatch, prob27, args.fecha_fedwatch)
if st.session_state.get("registro_firma") != firma:
    try:
        mb.guardar_registro(R["hoy"], proy, sigma_acum, args.fedwatch, prob27 / 100, pd.Timestamp(fecha_fw))
        st.session_state["registro_firma"] = firma
    except OSError as e:
        st.toast(f"No se pudo guardar la proyección del día: {e}", icon=":material/error:")
registro = mb.leer_registro()

# Proyección fijada: la que se sigue día a día durante 12 meses. La primera vez se fija la de hoy.
fijada = mb.leer_fijada()
if fijada is None:
    try:
        mb.fijar_proyeccion(R["hoy"], proy, sigma_acum, args.fedwatch, prob27 / 100, pd.Timestamp(fecha_fw))
        fijada = mb.leer_fijada()
    except OSError as e:
        st.toast(f"No se pudo fijar la proyección: {e}", icon=":material/error:")

# ------------------------------------------------------------------------------
# Encabezado e indicadores
# ------------------------------------------------------------------------------
st.caption("Modelo econométrico de Bitcoin frente a la Fed, la curva del Tesoro y la liquidez. "
           f"Datos hasta el {ultimo_dia:%d-%m-%Y} (último día completo); modelos mensuales hasta {m.index[-1]:%m-%Y}."
           + (f" Próxima reunión FOMC: {proxima:%d-%m-%Y}." if proxima is not None else ""))
for a in avisos:
    st.warning(a.capitalize(), icon=":material/schedule:")


def hace(serie, dias):
    s = serie.dropna()
    return s.iloc[-1], s.asof(s.index[-1] - pd.Timedelta(days=dias))


f1 = fila()
v, v0 = hace(d["BTC"], 30)
f1.metric("BTC · último cierre", f"${v:,.0f}", f"{v / v0 - 1:+.1%} en 30 días", border=True,
          chart_data=d["BTC"].iloc[-90:], chart_type="area", help="Gráfico: últimos 90 días.")
for k, nombre in [("DGS5", "Bono 5 años"), ("DGS10", "Bono 10 años"), ("MOVE", "Volatilidad de bonos (MOVE)")]:
    v, v0 = hace(d[k], 30)
    bono = k != "MOVE"
    f1.metric(nombre, f"{v:.2f} %" if bono else f"{v:.1f}",
              f"{(v - v0) * 100:+.0f} pb en 30 días" if bono else f"{v - v0:+.1f} en 30 días",
              delta_color="off", border=True, chart_data=d[k].iloc[-90:], help="Gráfico: últimos 90 días.")

c = [fila()] * 4
v, v0 = hace(d["DFEDTARU"], 365)
c[0].metric("Tasa Fed (techo del rango)", f"{v:.2f} %", f"{(v - v0) * 100:+.0f} pb en 12 meses", delta_color="off",
            border=True, chart_data=d["DFEDTARU"].iloc[-730:], help="Gráfico: últimos 2 años.")
c[1].metric("Cambio esperado (FedWatch)", f"{e_dr * 100:+.0f} pb",
            f"reunión del {proxima:%d-%m-%Y}" if proxima is not None else None, delta_color="off", delta_arrow="off",
            border=True, help="E[Δr] = Σ P_k · Δr_k con las probabilidades de la barra lateral.")
act = cz["actual"]
c[2].metric("Cruce SMA50 / SMA200", "Muerte" if act["estado"] == "Muerte" else "Dorado",
            f"SMA50 {act['distancia']:+.1%} vs. SMA200", border=True,
            chart_data=(d["SMA_C"] / d["SMA_L"] - 1).iloc[-180:],
            help="Muerte: la media de 50 días está bajo la de 200. Gráfico: distancia entre ambas, últimos 180 días.")
if seg_actual is not None:
    lado = "dentro de" if seg_actual["dentro"] else ("sobre" if seg_actual["z"] > 0 else "bajo")
    c[3].metric("BTC vs. trayectoria Base", f"{seg_actual['error']:+.1%}", f"{lado} la banda ±1σ",
                delta_color="off" if seg_actual["dentro"] else ("green" if seg_actual["z"] > 0 else "red"),
                delta_arrow="off", border=True,
                help=f"Último cierre frente a la trayectoria Base proyectada desde {ancla_actual:%m-%Y}, "
                     "interpolada día a día.")
else:
    c[3].metric("BTC vs. trayectoria Base", "—", "la proyección recién empieza", delta_color="off",
                delta_arrow="off", border=True)

# ------------------------------------------------------------------------------
# Proyección a 12 meses y seguimiento
# ------------------------------------------------------------------------------
st.subheader("Proyección a 12 meses")
st.caption(f"Ancla: cierre de {ancla_actual:%m-%Y} ({usd(ancla)}). ARDL-ECM en niveles con el cruce de la muerte "
           "endógeno; banda ±1σ del GARCH con recargo en días FOMC e IPC.")
c = st.columns(3)
s12 = sigma_acum.iloc[-1]
for col, (nombre, serie) in zip(c, proy.items()):
    fin = serie.iloc[-1]
    color = gi.color_escenario(nombre, TEMA)
    alt = proy_alt[nombre].iloc[-1]
    with col.container(border=True):
        st.markdown(f'<span style="display:inline-block;width:24px;border-top:3px dashed {color};'
                    f'vertical-align:middle;margin-right:8px"></span>**{nombre}**', unsafe_allow_html=True)
        st.metric(f"Precio a {serie.index[-1]:%m-%Y}", f"${fin:,.0f}", f"{fin / ancla - 1:+.1%}")
        st.caption(f"Banda ±1σ: {usd(fin * np.exp(-s12))} – {usd(fin * np.exp(s12))}  \n"
                   f"Señal técnica: {mb.describir_estado(estados[nombre])}  \n"
                   f"Sin la variable de ciclo: {usd(alt)} ({alt / ancla - 1:+.1%})")

bt = R["bt"]
anclas = list(bt) + [ancla_actual]
c = st.columns([3, 1], vertical_alignment="bottom")
ancla_sel = c[0].select_slider(
    "Ver la proyección hecha al cierre de", options=anclas, value=ancla_actual,
    format_func=lambda a: f"{a:%m-%Y}" + (" (actual)" if a == ancla_actual else ""),
    help="Mueve el control a un mes anterior para ver qué proyectaba el modelo entonces y si se cumplió.")
anios = c[1].segmented_control("Historia previa", [1, 2, 4], default=2,
                               format_func=lambda n: f"{n} año{'s' if n > 1 else ''}", required=True)
st.space("small")   # la barra de herramientas del gráfico aparece encima de él: que no tape los controles

if ancla_sel == ancla_actual:
    v_proy, v_sigma, v_estados, v_macro = proy, sigma_acum, estados, None
    fuente = None
else:
    b = bt[ancla_sel]
    reg = mb.proyeccion_registrada(registro, ancla_sel)
    v_macro = b["macro_real"]
    if reg is not None:
        v_proy, v_sigma, f_reg = reg
        v_estados = None
        fuente = (f"Proyección guardada el {f_reg:%d-%m-%Y} con los supuestos FedWatch de ese día. La línea violeta "
                  "re-proyecta con la macro que realmente ocurrió.")
    else:
        v_proy, v_sigma, v_estados = b["proy"], b["sigma"], b["estados"]
        fuente = (f"Backtest: el modelo se re-estimó solo con datos hasta {ancla_sel:%m-%Y}. Sin FedWatch de esa fecha, "
                  "el escenario base supone la macro sin cambios; la línea violeta usa la macro que realmente ocurrió, "
                  "para separar el error del modelo del error de los supuestos.")

opcion, alt = gi.proyeccion(R["historia"]["BTC"], v_proy, v_sigma, ultimo_dia, TEMA, estados=v_estados,
                            macro_real=v_macro, meses_hist=12 * anios)
st.echarts_chart(opcion, height=500, key="proyeccion", alt=alt)
st.caption("Pasa el cursor para leer cada línea en un día; clic en la leyenda para ocultar una serie; rueda del mouse "
           "o barra inferior para acercar. Los triángulos marcan cruces SMA50/200 proyectados (▲ dorado, ▼ muerte)."
           + (f"  \n{fuente}" if fuente else ""))

v_seg = seg_actual if ancla_sel == ancla_actual else mb.evaluar_seguimiento(v_proy, v_sigma, d["BTC"], ultimo_dia)
st.markdown(f"**¿Se va cumpliendo?** Proyección desde {ancla_sel:%m-%Y}")
if v_seg is None:
    st.info("La proyección recién empieza: todavía no hay precios posteriores al ancla.", icon=":material/hourglass:")
else:
    c = [fila()] * 4
    meses = v_seg["dias"] / 30.44
    c[0].metric("Tiempo transcurrido",
                f"{v_seg['dias']} día{'s' if v_seg['dias'] != 1 else ''}" if v_seg["dias"] < 60
                else f"{min(meses, 12):.0f} meses",
                "proyección terminada" if v_seg["terminada"] else "de 12 meses", delta_color="off", delta_arrow="off",
                border=True)
    c[1].metric("BTC real vs. Base", f"{v_seg['error']:+.1%}",
                f"real {usd(v_seg['real'])} · Base {usd(v_seg['base'])}", delta_color="off", delta_arrow="off",
                border=True, help=f"Al {v_seg['fecha']:%d-%m-%Y}. La Base se interpola día a día entre los cierres "
                                  "mensuales proyectados.")
    dentro = v_seg["dentro"]
    c[2].metric("Banda ±1σ", "Dentro" if dentro else ("Por encima" if v_seg["z"] > 0 else "Por debajo"),
                f"{v_seg['z']:+.1f}σ respecto de la Base", delta_color="off", delta_arrow="off", border=True,
                icon=":material/check_circle:" if dentro else ":material/error:",
                help="Si la banda está bien calibrada, el precio real queda dentro cerca del 68 % del tiempo.")
    c[3].metric("Escenario más cercano", v_seg["cercano"].split(" ")[0],
                f"real a {v_seg['dist_cercano']:+.1%} de esa trayectoria", delta_color="off", delta_arrow="off",
                border=True, help=v_seg["cercano"])
    if v_seg["meses_cerrados"]:
        st.caption(f"Cierres mensuales dentro de la banda ±1σ: {v_seg['meses_dentro']} de {v_seg['meses_cerrados']}.")

# ------------------------------------------------------------------------------
# Proyección fijada: precio real día a día frente a la proyección que se sigue
# ------------------------------------------------------------------------------
st.subheader("Seguimiento diario de la proyección fijada")
if fijada is None:
    st.info("No hay una proyección fijada.", icon=":material/push_pin:")
else:
    f_proy, f_sigma = fijada["proy"], fijada["sigma"]
    f_fin = f_proy[mb.clave_base(f_proy)].index[-1]
    st.caption(f"Fijada el {fijada['fecha_calculo']:%d-%m-%Y}, con ancla en el cierre de {fijada['ancla']:%m-%Y} y "
               f"FedWatch {fmt_fedwatch(fijada['fedwatch'])}. No cambia cuando cierra un mes ni al mover los controles; "
               f"cada día se agrega el último cierre de BTC hasta el {f_fin:%d-%m-%Y}.")
    diario = mb.seguimiento_diario(f_proy, f_sigma, d["BTC"], ultimo_dia)
    f_seg = mb.evaluar_seguimiento(f_proy, f_sigma, d["BTC"], ultimo_dia)
    if diario is None or f_seg is None:
        st.info("Todavía no hay cierres posteriores al ancla.", icon=":material/hourglass:")
    else:
        c = [fila()] * 4
        c[0].metric("Días con precio real", f"{len(diario)}", f"de {(f_fin - fijada['ancla']).days}",
                    delta_color="off", delta_arrow="off", border=True)
        c[1].metric("BTC real vs. Base", f"{f_seg['error']:+.1%}",
                    f"real {usd(f_seg['real'])} · Base {usd(f_seg['base'])}", delta_color="off", delta_arrow="off",
                    border=True, help=f"Al {f_seg['fecha']:%d-%m-%Y}.")
        c[2].metric("Días dentro de la banda ±1σ", f"{diario['Dentro ±1σ'].mean():.0%}",
                    f"{int(diario['Dentro ±1σ'].sum())} de {len(diario)} días", delta_color="off", delta_arrow="off",
                    border=True, help="Con una banda bien calibrada, cerca del 68 % de los días cae dentro.")
        c[3].metric("Escenario más cercano hoy", f_seg["cercano"].split(" ")[0],
                    f"real a {f_seg['dist_cercano']:+.1%} de esa trayectoria", delta_color="off", delta_arrow="off",
                    border=True, help=f_seg["cercano"])
        opcion, alt = gi.proyeccion(R["historia"]["BTC"], f_proy, f_sigma, ultimo_dia, TEMA, meses_hist=3)
        st.echarts_chart(opcion, height=440, key="fijada", alt=alt)
        vista = diario.sort_index(ascending=False).reset_index()
        vista["Dentro ±1σ"] = vista["Dentro ±1σ"].map({True: "Sí", False: "No"})
        precios = ["BTC real", *f_proy, "Banda inferior", "Banda superior"]
        tabla(vista, usd_cols=precios, pct=["Real vs. Base"], signo=["Real vs. Base"], fechas=["Fecha"],
              dec={"Desvío (σ)": "{:+.1f}"}, hide_index=True, height=320)
        try:
            diario.to_csv(mb.SEGUIMIENTO_CSV)
        except OSError:
            pass
        st.download_button("Descargar seguimiento diario (CSV)", diario.to_csv().encode("utf-8"),
                           file_name="seguimiento_fijada.csv", mime="text/csv", icon=":material/download:")
    with st.popover("Fijar la proyección de hoy", icon=":material/push_pin:"):
        st.markdown("Reemplaza la proyección fijada por la de hoy, con los supuestos FedWatch de la barra lateral. "
                    "El seguimiento vuelve a empezar desde el ancla de hoy.")
        if st.button("Sí, reemplazar", type="primary"):
            mb.fijar_proyeccion(R["hoy"], proy, sigma_acum, args.fedwatch, prob27 / 100, pd.Timestamp(fecha_fw))
            st.rerun()

# ------------------------------------------------------------------------------
# BTC actual vs. un ciclo anterior (2022 o 2018), con el precio en tiempo real
# ------------------------------------------------------------------------------
@st.cache_data(ttl=30, show_spinner=False)
def precio_vivo():
    return mb.precio_en_vivo()


@st.cache_data(ttl=300, show_spinner=False)
def velas_4h():
    return mb.precio_intradia("4h")


@st.cache_data(ttl=300, show_spinner=False)
def piso_reciente():
    return mb.minimo_intradia()


@st.cache_data(ttl=2, show_spinner=False)
def ticker_exchange():
    return mb.precio_exchange()


TICKER_SEGUNDOS = 3
TICKS_MAX = 200   # precios que guarda el minigráfico del ticker (~10 minutos)
ALERTA_ZONA = (56_000, 57_000)            # zona de alerta por defecto (US$): el techo esperado del primer rebote
ALERTA_PAUSA = pd.Timedelta(minutes=15)   # no repetir la notificación si el precio entra y sale de la zona seguido


def zona_alerta():
    """(desde, hasta) de la alerta de precio, o None si los valores no sirven."""
    lo = st.session_state.get("alerta_desde", ALERTA_ZONA[0])
    hi = st.session_state.get("alerta_hasta", ALERTA_ZONA[1])
    return (float(lo), float(hi)) if lo is not None and hi is not None and lo < hi else None


def aviso_zona(p, mom):
    """Aviso en la página mientras BTC está en la zona de alerta, y una notificación cuando entra en ella.
    Devuelve el texto para el pie del ticker cuando el precio todavía está bajo la zona."""
    zona = zona_alerta()
    if zona is None:
        return ""
    lo, hi = zona
    if st.session_state.get("alerta_zona") != zona:   # zona nueva: la alerta empieza de cero
        st.session_state["alerta_zona"] = zona
        for clave in ("alerta_estado", "alerta_entrada", "alerta_notificada"):
            st.session_state.pop(clave, None)
    estado = "abajo" if p < lo else "arriba" if p > hi else "zona"
    antes = st.session_state.get("alerta_estado")
    st.session_state["alerta_estado"] = estado
    if estado == "zona":
        if antes != "zona":
            st.session_state["alerta_entrada"] = mom
            ultima = st.session_state.get("alerta_notificada")
            if ultima is None or mom - ultima > ALERTA_PAUSA:
                st.session_state["alerta_notificada"] = mom
                st.toast(f"**BTC llegó a ${p:,.0f}**: entró en tu zona de alerta (${lo:,.0f} – ${hi:,.0f}).",
                         icon=":material/notifications_active:", duration="infinite")
        entrada = st.session_state.get("alerta_entrada", mom)
        st.warning(f"**Alerta: BTC está en ${p:,.0f}**, dentro de tu zona de ${lo:,.0f} – ${hi:,.0f} "
                   f"(entró a las {entrada:%H:%M} UTC).", icon=":material/notifications_active:")
    elif estado == "arriba":
        st.info(f"BTC (${p:,.0f}) pasó sobre tu zona de alerta: ya superó los ${hi:,.0f}.",
                icon=":material/arrow_upward:")
    else:
        return f" · alerta a ${lo:,.0f} (falta {lo / p - 1:+.1%})"
    return ""


@st.fragment(run_every=f"{TICKER_SEGUNDOS}s")
def ticker_btc():
    """Precio de BTC en un exchange, renovado cada pocos segundos: solo este bloque se vuelve a ejecutar."""
    tk = ticker_exchange()
    if tk is None:
        st.caption("Sin conexión con Coinbase ni Binance: los gráficos siguen con el precio de Yahoo (cada 60 s). "
                   "La alerta de precio queda en pausa.")
        return
    p, mom = tk["precio"], tk["momento"]
    ticks = st.session_state.setdefault("ticks_btc", [])
    if not ticks or ticks[-1][0] != mom:
        ticks.append((mom, p))
        del ticks[:-TICKS_MAX]
    pie_alerta = aviso_zona(p, mom)
    par = "BTC-USD" if tk["fuente"] == "Coinbase" else "BTC-USDT"
    k = fila()
    k.metric("BTC en tiempo real", f"${p:,.0f}", f"{p / tk['apertura_24h'] - 1:+.2%} en 24 h", border=True,
             chart_data=[v for _, v in ticks] if len(ticks) > 1 else None, chart_type="line",
             help=f"{tk['fuente']} ({par}). Se actualiza cada {TICKER_SEGUNDOS} segundos; el minigráfico muestra los "
                  "precios desde que abriste la página (hasta unos 10 minutos).")
    k.metric("Rango de 24 h", f"${tk['min_24h']:,.0f} – ${tk['max_24h']:,.0f}",
             f"ahora {p / tk['min_24h'] - 1:+.1%} sobre el mínimo", delta_color="off", delta_arrow="off", border=True)
    nv = st.session_state.get("v3_niveles")
    if nv:
        bajo, llego = p < nv["piso"], p >= nv["objetivo"]
        k.metric("Sobre el piso del v3", f"{p / nv['piso'] - 1:+.1%}",
                 "bajo el piso: el v3 deja de valer" if bajo else f"piso ${nv['piso']:,.0f}",
                 delta_color="red" if bajo else "off", delta_arrow="off", border=True)
        k.metric("Falta para el rebote del v3", "alcanzado" if llego else f"{nv['objetivo'] / p - 1:+.1%}",
                 f"objetivo ${nv['objetivo']:,.0f}", delta_color="green" if llego else "off", delta_arrow="off",
                 border=True)
    st.caption(f"{tk['fuente']} · último dato {mom:%H:%M:%S} UTC · se actualiza cada {TICKER_SEGUNDOS} s{pie_alerta}")


def ajustes_alerta():
    """Zona de la alerta de precio. Va fuera del ticker para que sus valores no dependan de la conexión al exchange."""
    zona = zona_alerta()
    rotulo = f"Alerta: ${zona[0]:,.0f} – ${zona[1]:,.0f}" if zona else "Alerta de precio (sin zona válida)"
    with st.popover(rotulo, icon=":material/notifications:"):
        c = st.columns(2)
        c[0].number_input("Desde (US$)", min_value=1_000, max_value=1_000_000, value=ALERTA_ZONA[0], step=500,
                          key="alerta_desde")
        c[1].number_input("Hasta (US$)", min_value=1_000, max_value=1_000_000, value=ALERTA_ZONA[1], step=500,
                          key="alerta_hasta")
        if zona_alerta() is None:
            st.warning("«Desde» tiene que ser menor que «Hasta»: la alerta queda apagada.")
        st.caption("Mientras BTC esté entre estos dos precios aparece un aviso amarillo sobre el ticker. Al entrar en "
                   "la zona también sale una notificación en la esquina superior derecha, que queda hasta que la "
                   "cierres (como mucho una cada 15 minutos). Solo funciona con esta página abierta.")


VEL_RANGO, INT_RANGO = (0.5, 3.0), (0.3, 1.5)   # límites de duración y profundidad (× las del ciclo de referencia)


@st.fragment(run_every=60)
def seccion_comparacion():
    """Solo esta sección se vuelve a ejecutar cada 60 s, con el último precio de Yahoo (velas de 1 minuto)."""
    vivo = precio_vivo()
    tk = ticker_exchange()
    if tk is not None:   # el último dato, del exchange: las velas de 1 minuto de Yahoo llegan con 1-2 minutos de atraso
        vivo = (mb.con_precio_vivo(vivo, tk["precio"], tk["momento"]) if vivo is not None and len(vivo)
                else pd.Series([tk["precio"]], index=[tk["momento"]]))
    fuente = tk["fuente"] if tk is not None else "Yahoo Finance"
    en_vivo = vivo is not None and len(vivo) > 0
    p_vivo, momento = (float(vivo.iloc[-1]), vivo.index[-1]) if en_vivo else (float(d["BTC"].iloc[-1]), ultimo_dia)
    # BTC del ciclo actual en velas de 4 h (con el precio en vivo al final); 2022 y los cálculos siguen en diario
    velas = velas_4h()
    btc_4h = mb.con_precio_vivo(velas, p_vivo, momento) if velas is not None and en_vivo else velas

    ref = st.segmented_control("Comparar con", [2020, 2016], default=2020, required=True, key="cmp_ref",
                               format_func=lambda h: "2022" if h == 2020 else "2018",
                               help="Mercado bajista posterior al halving de 2020 (2022) o al de 2016 (2018). "
                                    "Vale para v1 y v2.")
    et = "2022" if ref == 2020 else "2018"
    st.markdown(f"#### v1 · {et} alineado por ATH, por caída y por forma")
    c = st.columns([2, 1], vertical_alignment="bottom")
    modo = c[0].segmented_control(
        "Duración y profundidad de las caídas", ["igual", "ciclo", "manual"], default="igual", required=True,
        key="cmp_modo",
        format_func=lambda k: {"igual": f"Como en {et}", "ciclo": "Al ritmo de este ciclo", "manual": "Manual"}[k],
        help=f"Como en {et}: repite sus caídas tal cual. Al ritmo de este ciclo: las estira y suaviza según lo que este "
             f"ciclo tardó y cayó frente a {et}. Manual: elige tú los dos factores.")
    corrimiento = int(c[1].number_input(
        f"Mover BTC frente a {et} (días)", min_value=-365, max_value=365, value=0, step=1, key="cmp_corrimiento",
        help=f"− mueve BTC hacia atrás: la línea de {et} y los dos caminos se corren hacia adelante, y hoy equivale a "
             f"un día anterior de {et}. + hace lo contrario. 0 = alineación automática. Las fechas del gráfico y de "
             "las tablas siguen siendo las reales."))
    medido = mb.comparar_con_ciclo(R["historia"]["BTC"], cz["ciclos"], p_vivo, momento, halving_ref=ref,
                                   corrimiento=corrimiento)
    vm = float(np.clip(medido["vel_medida"], *VEL_RANGO)) if pd.notna(medido["vel_medida"]) else 1.0
    im = float(np.clip(medido["int_medida"], *INT_RANGO)) if pd.notna(medido["int_medida"]) else 1.0
    if modo == "ciclo":
        vel, inten = vm, im
    elif modo == "manual":
        s = st.columns(2)
        vel = s[0].slider(f"Duración de las caídas (× la de {et})", *VEL_RANGO, 1.0, 0.05, key="cmp_vel",
                          help="Más de 1: las caídas tardan más que entonces. Menos de 1: son más rápidas. "
                               f"Este ciclo, medido: {medido['vel_medida']:.2f}×.")
        inten = s[1].slider(f"Profundidad de las caídas (× la de {et}, en log)", *INT_RANGO, 1.0, 0.05, key="cmp_int",
                            help=f"1 = caídas tan profundas como en {et}. Este ciclo, medido: {medido['int_medida']:.2f}×.")
    else:
        vel, inten = 1.0, 1.0
    comp = medido if (vel, inten) == (1.0, 1.0) else mb.comparar_con_ciclo(
        R["historia"]["BTC"], cz["ciclos"], p_vivo, momento, halving_ref=ref, velocidad=vel, intensidad=inten,
        corrimiento=corrimiento)
    lc, lf = comp["lecturas"]["caida"], comp["lecturas"]["forma"]
    movido = (f"BTC movido {abs(corrimiento)} día{'s' if abs(corrimiento) != 1 else ''} hacia "
              f"{'atrás' if corrimiento < 0 else 'adelante'}. " if corrimiento else "")
    st.caption(f"{movido}Hoy equivale en {et} al **{lc['t0']:%d-%m-%Y}** (misma caída) y al **{lf['t0']:%d-%m-%Y}** "
               f"(forma; correlación de los últimos {mb.COMPARACION_VENTANA} días: {lf['correlacion']:.2f}).")

    k = fila()
    cierre = float(d["BTC"].iloc[-1])
    k.metric("BTC en los gráficos" if en_vivo else "BTC (último cierre)", f"${p_vivo:,.0f}",
             f"{p_vivo / cierre - 1:+.1%} vs. cierre del {ultimo_dia:%d-%m}", border=True,
             chart_data=vivo if en_vivo else None, chart_type="area",
             help=(f"El precio que usan los gráficos y los cálculos: {fuente}, {momento:%d-%m-%Y %H:%M:%S} UTC. Se "
                   "renueva cada 60 segundos (el de arriba, cada pocos segundos). Minigráfico: velas de 1 minuto de "
                   "Yahoo de las últimas 24 horas.") if en_vivo else
                  "No se pudo leer el precio en vivo: se muestra el último cierre diario.")
    nuevo_min = comp["f_min_actual"] >= comp["hoy"]
    k.metric("Mínimo del ciclo en curso", f"${comp['min_actual']:,.0f}",
             "nuevo mínimo hoy" if nuevo_min else f"ahora {p_vivo / comp['min_actual'] - 1:+.1%} sobre él",
             delta_color="red" if nuevo_min else "off", delta_arrow="off", border=True,
             help=f"Precio más bajo desde el ATH del {comp['ath']:%d-%m-%Y}, con el precio en vivo de hoy. "
                  f"Fecha: {comp['f_min_actual']:%d-%m-%Y}.")
    for lec, corto in ((lc, "misma caída"), (lf, "forma")):
        k.metric(f"Mínimo si repite {et} ({corto})", f"${lec['minimo']:,.0f}",
                 f"{lec['f_minimo']:%d-%m-%Y} · {lec['minimo'] / p_vivo - 1:+.0%} vs. ahora", delta_color="off",
                 delta_arrow="off", border=True, help=lec["nombre"])
    if lc["caidas"]:
        a, b, v0, v1 = lc["caidas"][0]
        k.metric("Próxima caída (misma caída)", f"{v1 / v0 - 1:+.0%}", f"{a:%d-%m-%Y} → {b:%d-%m-%Y}",
                 delta_color="off", delta_arrow="off", border=True,
                 help=f"Primera caída de {mb.COMPARACION_UMBRAL:.0%} o más en el camino 'misma caída': "
                      f"de ${v0:,.0f} a ${v1:,.0f}.")
    else:
        k.metric("Próxima caída (misma caída)", "—", f"ninguna de {mb.COMPARACION_UMBRAL:.0%} o más",
                 delta_color="off", delta_arrow="off", border=True)

    opcion, alt = gi.comparacion_ciclo(comp, TEMA, intradia=btc_4h)
    st.echarts_chart(opcion, height=540, key="cmp_grafico", alt=alt)
    st.caption(("BTC actual en velas de 4 h (UTC); " if btc_4h is not None else "BTC actual en cierres diarios (no se "
                "pudieron leer las velas de 4 h); ") + f"{et} y los caminos, en cierres diarios. Los cálculos usan "
               "cierres diarios en los dos ciclos, para comparar lo mismo. "
               "Escala logarítmica: una misma caída en % ocupa el mismo alto a $100.000 que a $30.000. Línea punteada "
               f"gris: {et} día por día desde su ATH, llevado al ATH actual. Líneas de rayas: lo que haría BTC desde "
               f"hoy si repitiera {et}; las franjas marcan las fechas de cada caída (pasa el cursor para ver el detalle) "
               "y los triángulos, el mínimo de cada camino. Clic en la leyenda para ocultar una línea.")

    t = st.columns([1, 1.3])
    with t[0]:
        st.markdown("**Precios mínimos según cada lectura**")
        tabla(comp["minimos"], usd_cols=["Precio mínimo"], pct0=["Vs. ahora", "Desde el ATH"], fechas=["Fecha"],
              signo=["Vs. ahora"], hide_index=True)
    with t[1]:
        st.markdown(f"**Fechas posibles de caídas** (de {mb.COMPARACION_UMBRAL:.0%} o más)")
        if comp["tramos"].empty:
            st.caption("Ningún camino tiene caídas de ese tamaño.")
        else:
            tabla(comp["tramos"], usd_cols=["Precio al empezar", "Precio al terminar"], pct0=["Caída"],
                  fechas=["Empieza", "Termina"], signo=["Caída"], hide_index=True)

    recorte = modo == "ciclo" and (vm != medido["vel_medida"] or im != medido["int_medida"])
    st.caption(
        f"**Cómo se arma.** Hoy BTC está {comp['dd_hoy']:+.0%} bajo su ATH, en el día {comp['dia_hoy']} del ciclo. "
        f"*Misma caída:* {et} cayó eso por primera vez el {lc['t0_auto']:%d-%m-%Y}; el camino repite desde hoy lo que "
        f"hizo {et} desde ese día. *Forma más parecida:* los {mb.COMPARACION_VENTANA} días previos al "
        f"{lf['t0_auto']:%d-%m-%Y} son los más parecidos a los últimos {mb.COMPARACION_VENTANA} días. "
        + (f"*Mover BTC* corre {et} (la línea alineada por ATH y los dos caminos) {abs(comp['corrimiento'])} días "
           f"hacia {'adelante' if comp['corrimiento'] < 0 else 'atrás'}. " if comp["corrimiento"] else "")
        + f"*Ritmo de este ciclo:* tardó {comp['d_act']} días en caer "
        f"{abs(comp['prof']):.0%} y {et}, {comp['d_ref']:.0f} → duración {medido['vel_medida']:.2f}×; su caída máxima es "
        f"{comp['prof']:.0%} frente a {comp['prof_ref']:.0%} de {et} al mismo día del ciclo → profundidad "
        f"{medido['int_medida']:.2f}× (en logaritmo)."
        + (f" El preajuste usa {vm:.2f}× y {im:.2f}×, los límites de los controles." if recorte else "")
        + " Son analogías con un solo ciclo: muestran qué pasaría si se repitiera, no qué va a pasar.")

    st.divider()
    seccion_v2(ref, et, p_vivo, momento, btc_4h)
    st.divider()
    seccion_v3(ref, et, p_vivo, momento, vivo if en_vivo else None, btc_4h)


def seccion_v2(ref, et, p_vivo, momento, btc_4h=None):
    """v2: el ciclo de referencia desplazado para que una de sus capitulaciones quede un poco antes de hoy."""
    st.markdown(f"#### v2 · {et} desplazado a su capitulación")
    caps = mb.capitulaciones_ciclo(R["historia"]["BTC"], cz["ciclos"], ref)
    peor = min(caps, key=lambda x: x[1])[0]
    nombres = {f"{f:%Y-%m-%d}": f"{f:%d-%m-%Y} · {r:+.1%}" + (" (la más fuerte)" if f == peor else "")
               for f, r in caps}
    nombres["mejor"] = "Mejor calce (automático)"
    c = st.columns([2, 1], vertical_alignment="bottom")
    sel = c[0].segmented_control(
        f"Capitulación de {et} que se alinea", list(nombres), default=f"{peor:%Y-%m-%d}", required=True,
        key=f"v2_cap_{ref}", format_func=nombres.get,
        help=f"Los peores días del mercado bajista de {et}, uno por episodio. 'Mejor calce' elige la que más se "
             f"parece a los últimos {mb.COMPARACION_VENTANA} días de BTC.")
    desf = c[1].select_slider(
        "Días desde esa capitulación hasta hoy", ["auto", *range(mb.CAPITULACION_DESFASE_MAX + 1)], value="auto",
        key=f"v2_desf_{ref}", format_func=lambda x: "Auto" if x == "auto" else f"{x}",
        help=f"Cuánto antes de hoy queda la capitulación de {et}. 0 = hoy es ese día. Auto: el desfase que mejor calza.")
    v2 = mb.alinear_capitulacion(R["historia"]["BTC"], cz["ciclos"], p_vivo, momento, halving_ref=ref,
                                 capitulacion=None if sel == "mejor" else pd.Timestamp(sel),
                                 desfase=None if desf == "auto" else int(desf))

    k = fila()
    k.metric(f"Capitulación de {et} alineada", f"{v2['capitulacion']:%d-%m-%Y}",
             f"{v2['caida_capitulacion']:+.1%} ese día · {v2['desfase']} días antes de hoy", delta_color="off",
             delta_arrow="off", border=True)
    k.metric(f"Calce de los últimos {v2['ventana']} días", f"{v2['correlacion']:.2f}",
             f"ajuste {v2['ajuste']:.0%} vs. camino plano", delta_color="off", delta_arrow="off", border=True,
             help="Correlación entre el log-precio de BTC y el de {et} desplazado, en los últimos días. Ajuste: cuánto "
                  "menor es el error que el de un camino plano (0 % = no mejor que plano).".format(et=et))
    k.metric(f"Hoy equivale en {et} al", f"{v2['t_eq']:%d-%m-%Y}", f"{v2['desplazamiento'].days:,} días de desfase",
             delta_color="off", delta_arrow="off", border=True)
    k.metric(f"Mínimo si sigue como {et}", f"${v2['minimo']:,.0f}",
             f"{v2['f_minimo']:%d-%m-%Y} · {v2['minimo'] / p_vivo - 1:+.0%} vs. ahora", delta_color="off",
             delta_arrow="off", border=True, help="Mínimo de los próximos 12 meses en el camino desplazado.")
    if v2["caidas"]:
        a, b, v0, v1 = v2["caidas"][0]
        k.metric("Próxima caída", f"{v1 / v0 - 1:+.0%}", f"{a:%d-%m-%Y} → {b:%d-%m-%Y}", delta_color="off",
                 delta_arrow="off", border=True, help=f"De ${v0:,.0f} a ${v1:,.0f}.")
    else:
        k.metric("Próxima caída", "—", f"ninguna de {mb.COMPARACION_UMBRAL:.0%} o más", delta_color="off",
                 delta_arrow="off", border=True)

    opcion, alt = gi.capitulacion_ciclo(v2, TEMA, intradia=btc_4h)
    st.echarts_chart(opcion, height=540, key="v2_grafico", alt=alt)
    st.caption(("BTC actual en velas de 4 h; " if btc_4h is not None else "BTC actual en cierres diarios; ")
               + f"{et}, en cierres diarios. "
               f"Línea violeta punteada: {et} desplazado en el tiempo y reescalado al precio de ahora. Antes de hoy "
               f"muestra si su caída calza con la de BTC; el triángulo violeta marca su capitulación. Línea naranja: "
               f"lo que seguiría desde hoy si repitiera {et}, con las caídas sombreadas y su mínimo. Arranca mostrando "
               "los últimos 200 días: usa la barra inferior para ver más.")

    t = st.columns([1.4, 1])
    with t[0]:
        st.markdown(f"**¿Qué capitulación de {et} calza mejor?**")
        cand = v2["candidatos"].copy()
        cand.insert(0, "Usada", np.where(cand["Capitulación"] == v2["capitulacion"], "◀", ""))
        tabla(cand, usd_cols=["Mínimo si sigue igual"], pct=["Caída ese día"], pct0=["Vs. ahora"],
              fechas=["Capitulación", "Fecha del mínimo"], signo=["Vs. ahora"],
              dec={"Correlación": "{:.2f}", "Ajuste vs. camino plano": "{:.0%}"}, hide_index=True)
    with t[1]:
        st.markdown(f"**Fechas posibles de caídas** (de {mb.COMPARACION_UMBRAL:.0%} o más)")
        if v2["tramos"].empty:
            st.caption("El camino no tiene caídas de ese tamaño.")
        else:
            tabla(v2["tramos"], usd_cols=["Precio al empezar", "Precio al terminar"], pct0=["Caída"],
                  fechas=["Empieza", "Termina"], signo=["Caída"], hide_index=True)
    mj = v2["mejor"]
    st.caption(
        f"Cada fila alinea una capitulación de {et} con el desfase que mejor calza (o el elegido) y mide el parecido "
        f"de los últimos {v2['ventana']} días. La que mejor calza hoy es la del {mj['Capitulación']:%d-%m-%Y}, "
        f"{int(mj['Desfase (días)'])} días antes de hoy (correlación {mj['Correlación']:.2f}). Es una analogía con un "
        "solo ciclo, no un pronóstico.")


DURACIONES_V3 = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]


def seccion_v3(ref, et, p_vivo, momento, vivo=None, btc_4h=None):
    """v3: la caída de estos días fue una capitulación, el piso ya está y BTC rebota hasta un objetivo."""
    st.markdown(f"#### v3 · El piso ya está: BTC rebota como tras una capitulación de {et}")
    # Piso automático: lo más bajo de los últimos días (mínimos de velas de 1 h, minuto a minuto de hoy y ahora)
    precios_bajos = [(momento, p_vivo)]
    if (m := piso_reciente()) is not None:
        precios_bajos.append(m)
    if vivo is not None:
        precios_bajos.append((vivo.idxmin(), float(vivo.min())))
    if btc_4h is not None:
        reciente = btc_4h.loc[momento - pd.Timedelta(days=mb.PISO_DIAS):]
        precios_bajos.append((reciente.idxmin(), float(reciente.min())))
    f_piso, piso_auto = min(precios_bajos, key=lambda x: x[1])

    fondos = mb.fondos_capitulacion(R["historia"]["BTC"], cz["ciclos"], ref)
    peor = min(fondos, key=lambda x: x[1])[2]
    nombres = {f"{ff:%Y-%m-%d}": f"{ff:%d-%m-%Y} (tras el {fc:%d-%m}, {r:+.0%})" + (" · la más fuerte" if ff == peor else "")
               for fc, r, ff, _ in fondos}
    c = st.columns([2, 1], vertical_alignment="bottom")
    sel = c[0].segmented_control(
        f"Fondo de {et} que queda sobre el piso de BTC", list(nombres), default=f"{peor:%Y-%m-%d}", required=True,
        key=f"v3_fondo_{ref}", format_func=nombres.get,
        help=f"El cierre más bajo de {et} en los {mb.FONDO_DIAS} días siguientes a cada una de sus capitulaciones (las "
             "mismas del v2). Su fecha se alinea con el día del piso de BTC.")
    duracion = c[1].select_slider(
        f"Duración (× la de {et})", DURACIONES_V3, value=1.0, key="v3_duracion", format_func=lambda x: f"{x:g}×",
        help=f"1× = cada movimiento dura los mismos días que en {et}. 0,5× = todo pasa en la mitad de días (más "
             "rápido). 2× = el doble de días.")
    c = st.columns([1, 1, 2], vertical_alignment="bottom")
    piso_in = c[0].number_input(
        "Piso (US$)", min_value=1_000, max_value=1_000_000, value=None, step=500, key="v3_piso",
        placeholder=f"Auto: ${piso_auto:,.0f}",
        help=f"Vacío = automático: el precio más bajo de los últimos {mb.PISO_DIAS} días (mínimos de las velas de 1 h "
             "de Yahoo y precio minuto a minuto). Escribe otro valor si tu exchange marcó un mínimo distinto.")
    objetivo = c[1].number_input(
        "Rebote hasta (US$)", min_value=1_000, max_value=1_000_000, value=mb.REBOTE_OBJETIVO, step=500,
        key="v3_objetivo", help=f"Hasta dónde llega el primer rebote. {mb.REBOTE_OBJETIVO:,} = el medio de 56-57k.")
    c[2].caption(f"**Supuesto:** la caída de estos días fue una capitulación y el precio ya no baja del piso; desde ahí "
                 f"BTC rebota hasta el objetivo y después sigue el camino que hizo {et} tras ese fondo.")
    piso = float(piso_in) if piso_in is not None else piso_auto
    if objetivo <= piso:
        st.session_state.pop("v3_niveles", None)
        st.warning(f"El rebote (${objetivo:,.0f}) tiene que quedar sobre el piso (${piso:,.0f}).")
        return
    st.session_state["v3_niveles"] = {"piso": piso, "objetivo": float(objetivo)}   # para el ticker de arriba
    v3 = mb.rebote_desde_piso(R["historia"]["BTC"], cz["ciclos"], p_vivo, momento, piso, f_piso, objetivo=objetivo,
                              halving_ref=ref, fondo=pd.Timestamp(sel), duracion=duracion)

    k = fila()
    bajo = p_vivo < piso
    k.metric("Piso supuesto", f"${piso:,.0f}",
             "el precio está bajo el piso" if bajo else f"ahora {p_vivo / piso - 1:+.1%} sobre él",
             delta_color="red" if bajo else "off", delta_arrow="off", border=True,
             help=(f"Automático: el precio más bajo de los últimos {mb.PISO_DIAS} días, el {f_piso:%d-%m-%Y %H:%M} UTC."
                   if piso_in is None else f"Elegido a mano; su día es el del precio más bajo reciente "
                                           f"({f_piso:%d-%m-%Y})."))
    k.metric("Rebote hasta", f"${objetivo:,.0f}", f"{v3['f_rebote']:%d-%m-%Y} · {objetivo / p_vivo - 1:+.1%} vs. ahora",
             delta_color="off", delta_arrow="off", border=True,
             help=f"En {et}: del fondo del {v3['fondo']:%d-%m-%Y} al máximo del {v3['f_top_ref']:%d-%m-%Y} "
                  f"({v3['rebote_ref']:+.1%}).")
    if v3["f_vuelta"] is not None:
        k.metric("Después vuelve a", f"${v3['vuelta']:,.0f}",
                 f"{v3['f_vuelta']:%d-%m-%Y} · {v3['vuelta'] / piso - 1:+.1%} vs. el piso", delta_color="off",
                 delta_arrow="off", border=True,
                 help=f"Lo más bajo de los {mb.REBOTE_VUELTA_DIAS} días siguientes al rebote (en {et}: el "
                      f"{v3['f_vuelta_ref']:%d-%m-%Y}).")
    rompe = v3["rompe"]
    k.metric("¿Rompe el piso?", f"{rompe:%d-%m-%Y}" if rompe is not None else "No",
             f"{(rompe - v3['dia0']).days} días después del piso" if rompe is not None else "en los próximos 12 meses",
             delta_color="off", delta_arrow="off", border=True, help="Primer día en que el camino queda bajo el piso.")
    k.metric("Mínimo en 12 meses", f"${v3['minimo']:,.0f}",
             f"{v3['f_minimo']:%d-%m-%Y} · {v3['minimo'] / piso - 1:+.0%} vs. el piso", delta_color="off",
             delta_arrow="off", border=True)

    opcion, alt = gi.rebote_ciclo(v3, TEMA, intradia=btc_4h)
    st.echarts_chart(opcion, height=540, key="v3_grafico", alt=alt)
    st.caption(("BTC actual en velas de 4 h; " if btc_4h is not None else "BTC actual en cierres diarios; ")
               + f"{et}, en cierres diarios. Línea violeta punteada: la caída de {et} hasta su fondo del "
               f"{v3['fondo']:%d-%m-%Y}, desplazada para que ese fondo quede sobre el piso de BTC ({v3['dia0']:%d-%m-%Y}). "
               f"Línea verde: lo que seguiría desde el piso si BTC repitiera lo que hizo {et} después. {et} rebotó "
               f"{v3['rebote_ref']:+.1%} y aquí el rebote es de {objetivo / piso - 1:+.1%} desde el piso, así que todas "
               f"las variaciones de {et} se escalan a {v3['k']:.2f}× (en logaritmo). Líneas horizontales: el piso y el "
               "rebote. Arranca mostrando 60 días antes y 150 después de hoy: usa la barra inferior para ver más.")
    if v3["k"] > 1.25:
        st.caption(f":orange[**Ojo:** tras ese fondo {et} rebotó solo {v3['rebote_ref']:+.1%}. Para que el rebote llegue "
                   f"a ${objetivo:,.0f}, sus variaciones se agrandan {v3['k']:.2f}×, y sus caídas posteriores también: "
                   "el camino exagera ese ciclo.]")

    t = st.columns([1.2, 1])
    with t[0]:
        st.markdown(f"**Puntos clave del camino** (giros de {mb.REBOTE_UMBRAL:.0%} o más en {et})")
        tabla(v3["puntos"], usd_cols=["Precio", f"Precio en {et}"], pct=["Cambio", "Vs. piso", "Vs. ahora"],
              fechas=["Fecha", f"Fecha en {et}"], signo=["Cambio", "Vs. piso", "Vs. ahora"], hide_index=True)
    with t[1]:
        st.markdown(f"**¿Con qué fondo de {et} aguanta el piso?**")
        cand = v3["candidatos"].copy()
        cand.insert(0, "Usado", np.where(cand[f"Fondo de {et}"] == v3["fondo"], "◀", ""))
        tabla(cand, usd_cols=["Vuelta abajo", "Mínimo 12 meses"], pct=[f"Primer rebote en {et}"], pct0=["Vs. piso"],
              fechas=[f"Fondo de {et}", "Capitulación", "Rompe el piso", "Fecha del mínimo"], signo=["Vs. piso"],
              dec={"Escala": "{:.2f}×"}, vacio="no", hide_index=True)
    st.caption(f"Cada fila pone otro fondo de {et} sobre el piso, con el rebote hasta ${objetivo:,.0f}. *Rompe el "
               "piso*: el primer día en que ese camino queda bajo el piso ('no' = aguanta los 12 meses). *Escala*: "
               f"cuánto se achican (bajo 1) o agrandan las variaciones de {et} para que el rebote llegue al objetivo. "
               "Es una analogía con un solo ciclo, no un pronóstico.")


st.subheader("BTC actual vs. el mercado bajista de 2022")
st.caption("Precio en tiempo real, fechas posibles de caídas y precios mínimos si BTC repitiera desde hoy el camino "
           f"de 2022 (o de 2018). El precio se actualiza cada {TICKER_SEGUNDOS} segundos; los gráficos, cada 60.")
ticker_btc()
ajustes_alerta()
seccion_comparacion()

# ------------------------------------------------------------------------------
# Detalle por módulo
# ------------------------------------------------------------------------------
st.space("small")
tab_seg, tab_macro, tab_mod, tab_tec, tab_an = st.tabs(
    ["Seguimiento", "Macro y Fed", "Modelos", "Técnico y ciclo", "Análogos"])

with tab_seg:
    prec = R["prec"]
    st.markdown(f"**¿Qué tan bien proyectó el modelo en los últimos {len(bt)} meses?**")
    st.caption("Backtest: al cierre de cada mes se re-estimó el modelo solo con los datos disponibles entonces y se "
               "proyectaron 12 meses; luego se comparó con el cierre real. El escenario base del backtest supone la "
               "macro sin cambios (no hay FedWatch histórico).")
    if prec.empty:
        st.info("Todavía no hay meses suficientes para evaluar.")
    else:
        resumen = mb.resumen_precision(prec)
        tabla(resumen, hide_index=True,
              dec={"Error típico": "{:.0%}", "Dentro de ±1σ": "{:.0%}", "Dirección acertada": "{:.0%}",
                   "Error típico con la macro real": "{:.0%}"})
        st.caption("Error típico: mediana del error absoluto frente al cierre real. Con una banda ±1σ bien calibrada, "
                   "cerca del 68 % de los cierres cae dentro; la dirección se acierta al azar el 50 % de las veces.")
        opcion, alt = gi.precision_por_horizonte(prec, TEMA)
        st.echarts_chart(opcion, height=360, key="precision", alt=alt)
        st.markdown("**Error de la proyección Base por mes de inicio y horizonte** (real / Base − 1)")
        piv = prec.pivot(index="Ancla", columns="Horizonte", values="Error").sort_index(ascending=False)
        piv.index = piv.index.strftime("%m-%Y")
        piv.columns = [f"{h} m" for h in piv.columns]
        tabla(piv.rename_axis("Ancla"), pct0=piv.columns, divergente=piv.columns, tope=0.6, vacio="")
        st.caption("Azul: el precio real terminó por encima de la proyección (el modelo fue pesimista). Rojo: terminó "
                   "por debajo (fue optimista). Las celdas vacías son meses que aún no cierran.")
    st.markdown("**Proyecciones guardadas**")
    if registro is None:
        st.caption("Aún no hay proyecciones guardadas.")
    else:
        g = registro[registro["escenario"].str.startswith("Base")].sort_values("fecha")
        vista = g.groupby("fecha_calculo").agg(ancla=("ancla", "first"), base=("precio", "last"),
                                               fedwatch=("fedwatch", "first")).reset_index()
        vista.columns = ["Calculada el", "Ancla", "Base a 12 meses", "FedWatch usado"]
        vista["Ancla"] = vista["Ancla"].dt.strftime("%m-%Y")
        vista["FedWatch usado"] = vista["FedWatch usado"].map(fmt_fedwatch)
        tabla(vista.sort_values("Calculada el", ascending=False), usd_cols=["Base a 12 meses"],
              fechas=["Calculada el"], hide_index=True)
        st.caption(f"Se guarda una por día en {mb.REGISTRO_CSV.relative_to(mb.BASE_DIR).as_posix()} (la última de cada "
                   "día). Cuando el ancla pase a ser un mes anterior, el control de arriba mostrará la proyección guardada "
                   "en lugar del backtest.")
        st.download_button("Descargar registro (CSV)", mb.REGISTRO_CSV.read_bytes(), file_name="proyecciones.csv",
                           mime="text/csv", icon=":material/download:")

with tab_macro:
    st.markdown("**Correlación de BTC con cada variable, por horizonte (2020–hoy)**")
    corr = R["corr"]
    tabla(corr, pct=corr.columns, divergente=corr.columns, tope=0.7)
    st.caption("Azul: se mueven juntos. Rojo: en sentido contrario. Más intenso, más fuerte.")
    st.markdown("**Correlación móvil de 12 meses: retorno de BTC vs. cambio del bono 10Y**")
    opcion, alt = gi.correlacion_movil(m, TEMA)
    st.echarts_chart(opcion, height=340, key="corr_movil", alt=alt)
    st.markdown("**Ciclos de la Fed desde 2020** (techo de la tasa objetivo)")
    cf = R["ciclos"].copy()
    tabla(cf, pct=["Retorno BTC", "Δ M2"], usd_cols=["BTC inicio", "BTC fin"], fechas=["Desde", "Hasta"],
          dec={"Meses": "{:.1f}", "Δ tasa (pb)": "{:+d}", "Δ 10Y (pb)": "{:+d}"}, signo=["Retorno BTC"],
          hide_index=True)

with tab_mod:
    s_ecm, s_etf, s_mk, s_garch, s_fomc = st.tabs(["ARDL-ECM", "Flujos ETF", "Markov-Switching", "GARCH",
                                                   "FOMC y FedWatch"])
    with s_ecm:
        a = ecm["alpha"]
        vida = np.log(0.5) / np.log(1 + a) if -1 < a < 0 else np.nan
        bt_ecm = ecm["bounds"]
        c = [fila()] * 4
        c[0].metric("Velocidad de ajuste α", f"{a:.3f}", f"p = {ecm['uecm'].pvalues['ln_btc.L1']:.3f}",
                    delta_color="off", delta_arrow="off", border=True)
        c[1].metric("Vida media de un desvío", f"{vida:.1f} meses" if pd.notna(vida) else "n/d", border=True)
        if bt_ecm is not None:
            sup = bt_ecm.critical_values.loc[95.0, "upper"]
            c[2].metric("Bounds test F", f"{ecm['bounds_F']:.2f}", f"cota sup. 5 %: {sup:.2f}", delta_color="off",
                        delta_arrow="off", border=True)
        c[3].metric("Brecha vs. equilibrio", f"{np.exp(ecm['brecha'].iloc[-1]) - 1:+.1%}", border=True,
                    help="Precio real frente al nivel que explican las variables macro.")
        filas = []
        for v, r in ecm["lp"].iterrows():
            efecto = (f"+1 % → BTC {r['beta']:+.2f} %" if v.startswith("ln_")
                      else f"+25 pb → BTC {np.exp(0.25 * r['beta']) - 1:+.1%}")
            filas.append({"Variable": mb.NOMBRES[v], "β largo plazo": r["beta"], "Error est.": r["se"],
                          "p-valor": r["p"], "Efecto": efecto})
        st.markdown("**Relación de largo plazo (ln BTC)**")
        tabla(pd.DataFrame(filas), dec={"β largo plazo": "{:+.3f}", "Error est.": "{:.3f}", "p-valor": "{:.3f}"},
              hide_index=True)
        st.markdown("**Equilibrio macro vs. precio real**")
        opcion, alt = gi.equilibrio_ecm(m, ecm, TEMA)
        st.echarts_chart(opcion, height=380, key="ecm", alt=alt)

    with s_etf:
        if etf is None:
            st.info("Sin datos de flujos de ETF.")
        else:
            o = etf["ols"]
            st.markdown("Residuo del ECM = a + b·flujo(t) + c·flujo(t−1), con flujos en USD miles de millones por mes, "
                        "desde 2024.")
            tabla(pd.DataFrame({"Coeficiente": [o.params["flujo_bn"], o.params["flujo_bn_L1"]],
                                "p-valor": [o.pvalues["flujo_bn"], o.pvalues["flujo_bn_L1"]]},
                               index=["b · mismo mes", "c · mes anterior"]),
                  dec={"Coeficiente": "{:+.4f}", "p-valor": "{:.3f}"})
            st.caption("El efecto rezagado entra en la proyección." if etf["usar"] else
                       "El efecto rezagado (el único que sirve para proyectar) no es significativo, así que no entra en "
                       "la proyección. El efecto del mismo mes refleja en parte flujos que siguen al precio.")
            opcion, alt = gi.flujos_etf(etf, TEMA)
            st.echarts_chart(opcion, height=340, key="etf", alt=alt)

    with s_mk:
        res = mk["res"]
        filas = []
        for i, nombre in [(mk["i_neg"], "Tasa libre de riesgo"), (mk["i_pos"], "Cobertura fiscal")]:
            k = mb._param_beta(res, i)
            filas.append({"Régimen": nombre, "β 10Y": res.params[k], "p-valor": res.pvalues[k],
                          "+25 pb en 10Y → BTC en el mes": np.exp(0.25 * res.params[k]) - 1,
                          "Duración esperada (meses)": mk["duraciones"][i]})
        c = st.columns([3, 1])
        with c[0]:
            tabla(pd.DataFrame(filas), pct=["+25 pb en 10Y → BTC en el mes"], signo=["+25 pb en 10Y → BTC en el mes"],
                  dec={"β 10Y": "{:+.3f}", "p-valor": "{:.3f}", "Duración esperada (meses)": "{:.1f}"},
                  hide_index=True)
        c[1].metric("Prob. actual de 'Cobertura fiscal'", f"{mk['prob_pos'].iloc[-1]:.0%}", border=True)
        st.markdown("**Probabilidad del régimen 'Cobertura fiscal'**")
        opcion, alt = gi.prob_markov(mk, TEMA)
        st.echarts_chart(opcion, height=320, key="markov", alt=alt)

    with s_garch:
        res = gm["res"]
        c = [fila()] * 3
        c[0].metric("Volatilidad próximo mes (1σ)", f"±{vol_mes1:.1%}", border=True)
        c[1].metric("Varianza día FOMC", f"{gm['mult']['fomc']:.2f}×", "vs. un día normal", delta_color="off",
                    delta_arrow="off", border=True)
        c[2].metric("Varianza día IPC", f"{gm['mult']['ipc']:.2f}×", "vs. un día normal", delta_color="off",
                    delta_arrow="off", border=True)
        tabla(pd.DataFrame({"Coeficiente": res.params, "p-valor": res.pvalues}),
              dec={"Coeficiente": "{:+.4f}", "p-valor": "{:.3f}"})

    with s_fomc:
        s, an_ = es["sorpresa"], es["anticipacion"]
        c = st.columns(2)
        c[0].metric("Sorpresa: +1 pp en el 2Y el día de la decisión", fmt_pct(np.exp(s.params["sorpresa"]) - 1),
                    f"p = {s.pvalues['sorpresa']:.3f}", delta_color="off", delta_arrow="off", border=True)
        c[1].metric(f"Anticipación: +1 pp en el 2Y ({es['ventana']} días previos)",
                    fmt_pct(np.exp(an_.params["anticipacion"]) - 1), f"p = {an_.pvalues['anticipacion']:.3f}",
                    delta_color="off", delta_arrow="off", border=True)
        st.markdown(f"**Reacción estimada de BTC el día de la decisión** (E[Δr] = {e_dr * 100:+.1f} pb ya descontado)")
        tabla(pd.DataFrame([{"Resultado": f"{dr * 100:+.0f} pb", "Probabilidad": p, "Sorpresa (pb)": (dr - e_dr) * 100,
                             "BTC ese día": np.exp(s.params["sorpresa"] * (dr - e_dr)) - 1}
                            for dr, p in probs.items()]),
              pct=["BTC ese día"], signo=["BTC ese día"], dec={"Probabilidad": "{:.1%}", "Sorpresa (pb)": "{:+.1f}"},
              hide_index=True)
        st.caption("El bono a 2 años reacciona menos que 1 a 1 a la tasa de la Fed; tomar la escala como aproximación.")

with tab_tec:
    s_cruce, s_ciclo = st.tabs(["Cruce de la muerte", "Ciclo y fondo"])
    with s_cruce:
        c = [fila()] * 4
        c[0].metric("Estado del cruce", "Muerte" if act["estado"] == "Muerte" else "Dorado",
                    f"desde {act['desde']:%d-%m-%Y}" if act["desde"] is not None else None, delta_color="off",
                    delta_arrow="off", border=True)
        c[1].metric(f"SMA{mb.SMA_CORTA}", f"${act['sma_c']:,.0f}", border=True)
        c[2].metric(f"SMA{mb.SMA_LARGA}", f"${act['sma_l']:,.0f}", border=True)
        c[3].metric("SMA corta vs. larga", f"{act['distancia']:+.1%}", border=True)
        opcion, alt = gi.medias_moviles(R["historia"], TEMA)
        st.echarts_chart(opcion, height=420, key="sma", alt=alt)
        st.caption("Sombreado: régimen de cruce de la muerte. Arrastra la barra inferior para ver toda la historia "
                   "desde 2015; pasa el cursor sobre un triángulo para ver la fecha del cruce.")
        st.markdown("**Estado proyectado por escenario** (recalculado sobre la trayectoria de cada escenario)")
        st.dataframe(pd.DataFrame({"Escenario": list(estados),
                                   "Señal técnica": [mb.describir_estado(v) for v in estados.values()]}),
                     hide_index=True)
        st.markdown("**¿Qué hizo BTC después de cada cruce?** (toda la historia disponible)")
        c = st.columns(2)
        for col, tipo in zip(c, ("Muerte", "Dorado")):
            r = mb.resumen_cruces(cz["tabla"], tipo)
            r["Casos"] = r["Casos"].astype(int)
            with col:
                st.markdown(f"Después de un cruce **{'de la muerte' if tipo == 'Muerte' else 'dorado'}**")
                tabla(r, pct=["Media", "Mediana", "Peor", "Mejor"], signo=["Media", "Mediana", "Peor", "Mejor"],
                      dec={"% al alza": "{:.0%}"})
        t = cz["tabla"]
        solo = st.segmented_control("Mostrar", ["Todos", "Cruces de la muerte", "Cruces dorados"], default="Todos",
                                    required=True)
        if solo != "Todos":
            t = t[t["Tipo"] == ("Muerte" if "muerte" in solo else "Dorado")]
        tabla_eventos(t, hide_index=True)
        b, pb = ecm["uecm"].params["cm_L1"], ecm["uecm"].pvalues["cm_L1"]
        st.markdown(f"- **ECM:** con cruce de la muerte vigente al cierre del mes anterior, BTC {fmt_pct(np.exp(b) - 1)} "
                    f"en el mes (p = {pb:.3f}), controlando macro y equilibrio.\n"
                    f"- **GARCH diario:** {gm['res'].params['cruce_muerte']:+.3f} % por día "
                    f"(p = {gm['res'].pvalues['cruce_muerte']:.3f}); varianza {gm['mult']['muerte']:.2f}× en régimen "
                    f"de muerte vs. {gm['mult']['dorado']:.2f}× en dorado.")
        st.caption("Señal técnica construida con el propio precio: entra rezagada para no explicar el precio consigo mismo.")

    with s_ciclo:
        c = [fila()] * 5
        c[0].metric("ATH del ciclo", f"${fz['ath']:,.0f}", f"{fz['f_ath']:%d-%m-%Y}", delta_color="off",
                    delta_arrow="off", border=True)
        c[1].metric("Hoy vs. ATH", f"{fz['hoy'] / fz['ath'] - 1:+.0%}", f"hace {fz['meses_desde_ath']:.1f} meses",
                    delta_color="off", delta_arrow="off", border=True)
        c[2].metric("Mínimo del ciclo", f"${fz['minimo_actual']:,.0f}", f"{fz['f_minimo_actual']:%d-%m-%Y}",
                    delta_color="off", delta_arrow="off", border=True, help="Mínimo del ciclo en curso hasta ahora.")
        c[3].metric(f"SMA {mb.SMA_SEMANAS} semanas", f"${fz['sma_200s']:,.0f}", border=True)
        c[4].metric("Fase del ciclo", act["fase_ciclo"].split(" (")[0], f"mes {act['mes_ciclo']:.0f} desde el halving",
                    delta_color="off", delta_arrow="off", border=True, help=act["fase_ciclo"])
        opcion, alt = gi.ciclo_halving(R["historia"], cz["ciclos"], fz, TEMA)
        st.echarts_chart(opcion, height=460, key="ciclo", alt=alt)
        q1, med, q3 = fz["zona"]
        v0, v1 = fz["ventana"]
        st.markdown(f"**Zona central de fondo** (franja roja a la derecha del gráfico; cuartiles de los métodos "
                    f"históricos): {usd(q1)} – {usd(q3)}, "
                    f"mediana {usd(med)}.  \n**Ventana por calendario** (meses del ATH al mínimo en ciclos anteriores): "
                    f"{v0:%m-%Y} a {v1:%m-%Y}.")
        tabla(fz["tabla"], usd_cols=["Precio"], pct0=["Desde ATH", "Vs. hoy"], signo=["Vs. hoy"], hide_index=True)
        st.caption("Niveles de referencia por analogía con 2-3 ciclos, no predicciones. El mínimo del ciclo solo se "
                   "confirma cuando BTC sube más de 50 % desde él.")
        st.markdown("**Ciclos de 4 años (halving a halving)**")
        st.dataframe(mb.vista_ciclos(cz["ciclos"]), hide_index=True)
        st.caption("* Mínimo del ciclo en curso aún no confirmado. El máximo de diciembre de 2013 es anterior a los "
                   "datos de Yahoo.")
        if "bajista_cal" in ecm["controles"]:
            b, pb = ecm["uecm"].params["bajista_cal"], ecm["uecm"].pvalues["bajista_cal"]
            st.markdown(f"**En el ECM:** la ventana bajista del ciclo (meses {mb.FASE_BAJISTA_MESES[0]}-"
                        f"{mb.FASE_BAJISTA_MESES[1]} desde el halving) resta {fmt_pct(np.exp(b) - 1)} por mes "
                        f"(p = {pb:.3f}).")
        st.markdown("**Sensibilidad del ECM a la variable de ciclo**")
        v = comp.set_index("Especificación").T
        v = v.apply(lambda fila: fila.map(
            lambda x: f"{x:+.1%}" if fila.name == "Brecha" or fila.name.endswith("12m")
            else (f"{x:.1f}" if abs(x) >= 100 else f"{x:.3f}")), axis=1)
        st.dataframe(v, alt="ECM con y sin la variable de ciclo: ajuste, elasticidades y proyección")
        st.caption("La ventana bajista vale 0 en los 12 meses proyectados, así que el modelo con ciclo proyecta más alza. "
                   "Filas '12m' y 'Brecha' en porcentaje.")

with tab_an:
    ana = R["an"]
    st.markdown("**La historia no se repite, pero rima.** Momentos anteriores más parecidos a hoy, buscados de tres "
                "formas, y lo que hizo BTC después. Solo cuentan ciclos anteriores (antes del ATH de este ciclo), "
                "con un análogo por episodio.")
    c = [fila()] * 4
    for col, (_, r) in zip(c, ana["resumen"].iterrows()):
        col.metric(r["Método"], f"{r['Mediana 365 días']:+.0%}",
                   f"peor caída 180 d: {r['Mediana caída máx. 180d']:+.0%}", delta_color="off", delta_arrow="off",
                   border=True, help="Mediana del retorno a 365 días de los análogos; debajo, la mediana de la mayor "
                                     "caída en los 180 días siguientes.")
    paneles = [
        ("1 · Por estado del mercado (ciclo, técnico y macro)", "an_estado", gi.abanico(ana, "estado")),
        (f"2 · Por forma de los últimos {ana['ventana']} días", "an_forma", gi.abanico(ana, "forma")),
        ("3 · Reloj del ATH: misma distancia desde el máximo", "an_ath", gi.reloj(ana, "ATH", TEMA)),
        ("4 · Reloj del halving: misma distancia desde el halving", "an_halving", gi.reloj(ana, "Halving", TEMA)),
    ]
    for par in (paneles[:2], paneles[2:]):   # no usar "fila": es la función de las filas de indicadores
        for col, (titulo, clave, (opcion, alt)) in zip(st.columns(2), par):
            col.markdown(f"**{titulo}**")
            col.echarts_chart(opcion, height=gi.ALTO, key=clave, alt=alt)
    st.caption("Arriba, cada análogo está reescalado para que su día 0 coincida con el precio de hoy. Abajo, los "
               "triángulos marcan el mínimo de cada ciclo; el del ciclo en curso aún no está confirmado.")
    st.markdown(f"**1 · Por estado del mercado** ({len(mb.VARS_ANALOGOS)} variables de ciclo, técnico, momentum, "
                f"volatilidad y macro, estandarizadas). Distancia: 0 = idéntico; la mediana de todos los días es "
                f"{ana['dist_tipica']:.2f}.")
    st.dataframe(mb.vista_comparacion(ana))
    tabla_eventos(ana["estado"], hide_index=True)
    st.markdown(f"**2 · Por forma de los últimos {ana['ventana']} días** (log-precio alineado en el último día; solo "
                f"tramos con correlación ≥ {mb.ANALOGOS_CORR_MIN}). Ajuste: cuánto menor es el error que el de un "
                "camino plano.")
    tabla_eventos(ana["trayectoria"], hide_index=True)
    st.markdown("**3 · Mismo punto del reloj del ciclo** (misma distancia desde el ATH y desde el halving)")
    tabla_eventos(ana["relojes"], hide_index=True)
    st.caption("Son pocos episodios (3 ciclos completos) y se solapan entre métodos: sirven para encuadrar escenarios, "
               "no como probabilidades.")

with st.expander("Salida completa del modelo (texto)", icon=":material/terminal:"):
    buf = io.StringIO()
    with redirect_stdout(buf):
        mb.imprimir_ecm(ecm, m)
        mb.imprimir_etf(etf)
        mb.imprimir_markov(mk)
        mb.imprimir_garch(gm, vol_mes1)
        mb.imprimir_eventos(es, probs, e_dr, proxima)
        mb.imprimir_cruces(cz, ecm, gm, ultimo_dia)
        mb.imprimir_ciclos(cz)
        mb.imprimir_comparacion_ecm(comp)
        mb.imprimir_fondo(fz)
        mb.imprimir_analogos(R["an"])
        mb.imprimir_seguimiento(R["prec"])
    st.code(buf.getvalue(), language=None)
