"""
Modelo econométrico BTC vs. política de la Fed, curva del Tesoro y liquidez (proyecto LongX).

Uso:
    python modelo_btc_macro.py
    python modelo_btc_macro.py --fedwatch="-25:0,0:2,25:93,50:5" --fecha-fedwatch=2026-12-02

Módulos:
    1. Correlaciones por horizonte y tabla de ciclos de la Fed desde 2020.
    2. ARDL-ECM en niveles: elasticidades de largo plazo, velocidad de ajuste y bounds test.
    3. Flujos de ETF al contado (Farside) en un modelo auxiliar desde enero de 2024.
    4. Markov-Switching mensual: sensibilidad de BTC al bono 10Y por régimen.
    5. ARX-GARCH(1,1) diario con exógenas y variables ficticias de FOMC e IPC.
    6. Estudio de eventos FOMC: efecto anticipación frente a efecto sorpresa, integrado con FedWatch.
    7. Cruce de la muerte / dorado (SMA50 vs. SMA200): en el ECM, en el GARCH y endógeno en la proyección.
    8. Ciclo de 4 años (halvings) y niveles de referencia para el fondo del ciclo.
    9. Proyección a 12 meses en 3 escenarios y panel gráfico.
   10. Análogos históricos: momentos anteriores más parecidos a hoy y lo que pasó después.
"""
import argparse
import io
import json
import sys
import urllib.request
import warnings
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import yfinance as yf
import matplotlib
import matplotlib.pyplot as plt
from matplotlib import ticker as mticker
import statsmodels.api as sm
from scipy.stats import norm
from statsmodels.tsa.ardl import ARDL, UECM, ardl_select_order
from statsmodels.tsa.regime_switching.markov_regression import MarkovRegression
from arch import arch_model

warnings.filterwarnings("ignore")
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

BASE_DIR = Path(__file__).resolve().parent
CACHE_DIR = BASE_DIR / "datos" / "cache"
SALIDAS_DIR = BASE_DIR / "salidas"
USER_AGENT = "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"

# ==============================================================================
# 0. CONFIGURACIÓN (EDITABLE)
# ==============================================================================
START_DATE = "2020-01-01"   # Ventana principal: era institucional de BTC
HORIZONTE_MESES = 12        # Proyección a 12 meses
ETF_INICIO = "2024-01-01"   # Primer mes con ETF al contado (operan desde el 11-ene-2024)

# Cruce de la muerte: media móvil corta por debajo de la larga (días calendario, BTC opera 7 días).
# Se descarga BTC desde antes de START_DATE para que la SMA200 exista desde el inicio de la muestra.
SMA_CORTA = 50
SMA_LARGA = 200
BTC_INICIO_SMA = "2014-01-01"   # toda la historia de Yahoo (desde sep-2014) para el estudio de cruces
HORIZONTES_CRUCE = (30, 90, 180, 365)

# Ciclo de 4 años: halvings de Bitcoin (bloques 210.000, 420.000, 630.000 y 840.000).
# El próximo (bloque 1.050.000) se estima para abril de 2028; la fecha exacta depende del ritmo de bloques.
HALVINGS = pd.to_datetime(["2012-11-28", "2016-07-09", "2020-05-11", "2024-04-20"])
PROXIMO_HALVING_EST = pd.Timestamp("2028-04-15")
# El máximo del ciclo 2012-2016 (dic-2013) es anterior a los datos de Yahoo (desde sep-2014): se fija a mano.
PICOS_FUERA_DE_DATOS = {pd.Timestamp("2012-11-28"): (pd.Timestamp("2013-12-04"), np.nan)}
# Ventana bajista típica del ciclo, en meses desde el halving (ATH ~17-18 meses; mínimo ~12 meses después)
FASE_BAJISTA_MESES = (18, 30)
SMA_SEMANAS = 200

# Análogos históricos ("la historia no se repite, pero rima"): momentos anteriores más parecidos a hoy
ANALOGOS_K = 5                # análogos por método
ANALOGOS_SEPARACION = 120     # días mínimos entre dos análogos: cada episodio cuenta una sola vez
ANALOGOS_VENTANA = 180        # días de trayectoria que se comparan (con 365 casi ningún tramo supera a un camino plano)
ANALOGOS_CORR_MIN = 0.5       # correlación mínima de forma: sin ella, el RMSE premia tramos planos
ANALOGOS_COLORES = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]   # paleta categórica, orden fijo
CICLOS_COLORES = {2016: "#008a17", 2020: "#6a4ce2"}
# Variables del estado del mercado: (descripción, tipo). Los tipos "pct" y "vol" se comparan en logaritmo.
VARS_ANALOGOS = {
    "dd_2a": ("Caída desde el máximo de 2 años", "pct"),
    "vs_sma200": ("BTC vs. SMA200", "pct"),
    "sma50_200": ("SMA50 vs. SMA200", "pct"),
    "ret_30": ("Retorno 30 días", "pct"),
    "ret_180": ("Retorno 180 días", "pct"),
    "vol_30": ("Volatilidad 30 días (anualizada)", "vol"),
    "mes_ciclo": ("Mes del ciclo (desde el halving)", "meses"),
    "fed_12m": ("Cambio de la tasa Fed en 12 meses", "pp"),
    "exp_fed": ("Bono 2Y menos tasa Fed (expectativas)", "pp"),
    "d10y_6m": ("Cambio del bono 10Y en 6 meses", "pp"),
    "dxy_6m": ("Cambio del DXY en 6 meses", "pct"),
}

# Probabilidades CME FedWatch (%) para la PRÓXIMA reunión FOMC, por cambio en puntos básicos.
# Actualízalas antes de cada corrida (o usa --fedwatch); el script avisa si están viejas.
FEDWATCH_PCT = {-25: 0.0, 0: 2.0, 25: 93.0, 50: 5.0}
FEDWATCH_FECHA = "2026-12-02"      # Día en que se copiaron del CME
FEDWATCH_MAX_DIAS = 7              # Antigüedad máxima antes de avisar
PROB_ALZAS_ADICIONALES_2027 = 0.69 # Prob. acumulada de alzas en 2027 (0 a 1)

# Días de decisión del FOMC (incluye las reuniones de emergencia de marzo de 2020).
# Fuente: calendario de federalreserve.gov. Agrega las fechas de 2027 cuando se publiquen.
FOMC_FECHAS = pd.to_datetime([
    "2020-01-29", "2020-03-03", "2020-03-15", "2020-04-29", "2020-06-10", "2020-07-29", "2020-09-16", "2020-11-05", "2020-12-16",
    "2021-01-27", "2021-03-17", "2021-04-28", "2021-06-16", "2021-07-28", "2021-09-22", "2021-11-03", "2021-12-15",
    "2022-01-26", "2022-03-16", "2022-05-04", "2022-06-15", "2022-07-27", "2022-09-21", "2022-11-02", "2022-12-14",
    "2023-02-01", "2023-03-22", "2023-05-03", "2023-06-14", "2023-07-26", "2023-09-20", "2023-11-01", "2023-12-13",
    "2024-01-31", "2024-03-20", "2024-05-01", "2024-06-12", "2024-07-31", "2024-09-18", "2024-11-07", "2024-12-18",
    "2025-01-29", "2025-03-19", "2025-05-07", "2025-06-18", "2025-07-30", "2025-09-17", "2025-10-29", "2025-12-10",
    "2026-01-28", "2026-03-18", "2026-04-29", "2026-06-17", "2026-07-29", "2026-09-16", "2026-10-28", "2026-12-09",
])

# Supuestos mensuales de cada escenario (cambio por mes; *_ln en logaritmo, el resto en puntos porcentuales).
# El escenario base se completa con FedWatch en preparar_escenarios().
ESCENARIOS = {
    "Base (FedWatch)":          {"DGS5": None,  "spread_10_5": 0.00,  "ln_m2": 0.003,  "ln_dxy": None,   "exp_fed": None,  "d_ln_move": 0.00},
    "Alcista (Pausa/Recortes)": {"DGS5": -0.08, "spread_10_5": 0.02,  "ln_m2": 0.006,  "ln_dxy": -0.005, "exp_fed": -0.06, "d_ln_move": -0.02},
    "Bajista (Tasas Altas)":    {"DGS5": 0.06,  "spread_10_5": -0.02, "ln_m2": -0.002, "ln_dxy": 0.006,  "exp_fed": 0.06,  "d_ln_move": 0.03},
}
# Mismos tonos que el panel web (paleta categórica validada para daltonismo: azul, verde agua, naranja)
COLORES = {"Base (FedWatch)": "#257de0", "Alcista (Pausa/Recortes)": "#00b894", "Bajista (Tasas Altas)": "#f47230"}

# Seguimiento: ¿se va cumpliendo la proyección?
SEGUIMIENTO_ANCLAS = 24                                 # meses de backtest (cada cierre de mes, re-estimando)
REGISTRO_CSV = BASE_DIR / "datos" / "seguimiento" / "proyecciones.csv"   # proyecciones guardadas día a día
FIJADA_CSV = BASE_DIR / "datos" / "seguimiento" / "proyeccion_fijada.csv"         # la proyección que se sigue
SEGUIMIENTO_CSV = BASE_DIR / "datos" / "seguimiento" / "seguimiento_fijada.csv"   # real vs. fijada, día a día

VARS_LARGO_PLAZO = ["DGS5", "spread_10_5", "ln_m2", "ln_dxy", "exp_fed"]
# Controles de corto plazo del ECM. La especificación alternativa (sin el ciclo) se estima siempre para
# comparar: la fase bajista del ciclo cambia bastante la relación de largo plazo.
CONTROLES_ECM = ["d_ln_move", "cm_L1", "bajista_cal"]
CONTROLES_ECM_ALT = ["d_ln_move", "cm_L1"]
NOMBRES = {
    "DGS5": "Bono 5Y (nivel, pp)",
    "spread_10_5": "Spread 10Y-5Y (pp)",
    "ln_m2": "Liquidez M2 (log)",
    "ln_dxy": "Dólar DXY (log)",
    "exp_fed": "Expectativas Fed 2Y-FF (pp)",
}


def seccion(titulo):
    print("\n" + "=" * 80 + f"\n{titulo}\n" + "=" * 80)


def pct(x, dec=1):
    return "n/d" if x is None or pd.isna(x) else f"{x:+.{dec}%}"


# ==============================================================================
# 1. FEDWATCH: PARÁMETROS, VALIDACIÓN Y TASA ESPERADA
# ==============================================================================
def parse_args():
    p = argparse.ArgumentParser(description="Modelo econométrico BTC vs. Fed (LongX)")
    p.add_argument("--fedwatch", help='Probabilidades en %% por cambio en pb. Usa "=": --fedwatch="-25:0,0:2,25:93,50:5"')
    p.add_argument("--fecha-fedwatch", help="Fecha (AAAA-MM-DD) en que se tomaron las probabilidades")
    p.add_argument("--prob-alzas-2027", type=float, help="Probabilidad acumulada de alzas en 2027, de 0 a 100")
    p.add_argument("--sin-mostrar", action="store_true", help="Guarda el gráfico sin abrir la ventana")
    return p.parse_args()


def preparar_fedwatch(args, hoy):
    pct_por_pb = dict(FEDWATCH_PCT)
    fecha = FEDWATCH_FECHA
    if args.fedwatch:
        pct_por_pb = {}
        for par in args.fedwatch.split(","):
            pb, prob = par.split(":")
            pct_por_pb[int(pb)] = float(prob)
    if args.fecha_fedwatch:
        fecha = args.fecha_fedwatch
    total = sum(pct_por_pb.values())
    if abs(total - 100) > 0.5:
        sys.exit(f"Las probabilidades FedWatch suman {total:.1f} %; deben sumar 100 %.")
    if any(v < 0 or v > 100 for v in pct_por_pb.values()):
        sys.exit("Cada probabilidad FedWatch debe estar entre 0 % y 100 %.")

    probs = {pb / 100: v / total for pb, v in sorted(pct_por_pb.items())}  # Δr en puntos porcentuales
    e_dr = sum(dr * p for dr, p in probs.items())                          # E[Δr] = Σ P_k · Δr_k

    avisos = []
    antig = (hoy - pd.Timestamp(fecha)).days
    if antig > FEDWATCH_MAX_DIAS:
        avisos.append(f"las probabilidades FedWatch tienen {antig} días; actualízalas desde el CME.")
    futuras = FOMC_FECHAS[FOMC_FECHAS >= hoy]
    proxima = futuras[0] if len(futuras) else None
    if proxima is None:
        avisos.append("no hay reuniones FOMC futuras en FOMC_FECHAS; agrega el calendario del próximo año.")
    elif pd.Timestamp(fecha) > proxima:
        avisos.append("la fecha FedWatch es posterior a la próxima reunión; revisa la configuración.")
    return probs, e_dr, pd.Timestamp(fecha), proxima, avisos


# ==============================================================================
# 2. DESCARGA DE DATOS (SIN API KEYS)
# ==============================================================================
def get_fred(series_id):
    url = f"https://fred.stlouisfed.org/graph/fredgraph.csv?id={series_id}"
    s = pd.read_csv(url, index_col=0, parse_dates=True).iloc[:, 0]
    return pd.to_numeric(s, errors="coerce").rename(series_id)


def get_yf_close(ticker, name, start):
    raw = yf.download(ticker, start=start, progress=False, auto_adjust=True)
    close = raw["Close"]
    if isinstance(close, pd.DataFrame):
        close = close.iloc[:, 0]
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close.rename(name)


def _ultima_obs_ipc(vintage):
    """Último mes con dato de IPC en la vintage de ALFRED vigente en `vintage`."""
    url = ("https://alfred.stlouisfed.org/graph/alfredgraph.csv?id=CPIAUCSL&cosd=2019-01-01"
           f"&vintage_date={vintage:%Y-%m-%d}")
    s = pd.to_numeric(pd.read_csv(url, index_col=0, parse_dates=True).iloc[:, 0], errors="coerce").dropna()
    return s.index.max()


def _fecha_ipc_del_mes(mes, hoy):
    """Día del mes `mes` en que se publicó el IPC del mes anterior (búsqueda binaria en ALFRED)."""
    objetivo = mes - pd.DateOffset(months=1)
    dias = pd.date_range(mes, mes + pd.offsets.MonthEnd(0), freq="D")
    dias = dias[dias < hoy]
    if len(dias) == 0 or _ultima_obs_ipc(dias[-1]) < objetivo:
        return None  # aún no publicado (o no hubo publicación ese mes)
    lo, hi = 0, len(dias) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if _ultima_obs_ipc(dias[mid]) >= objetivo:
            hi = mid
        else:
            lo = mid + 1
    return dias[lo]


def get_fechas_ipc(hoy):
    """Fechas de publicación del IPC desde ALFRED, con caché en datos/cache/fechas_ipc.csv."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / "fechas_ipc.csv"
    guardadas = {}
    if cache.exists():
        c = pd.read_csv(cache, parse_dates=["mes", "fecha"])
        guardadas = dict(zip(c["mes"], c["fecha"]))
    mes_actual = hoy.to_period("M").to_timestamp()
    meses = pd.date_range(START_DATE, mes_actual, freq="MS")
    pendientes = [m for m in meses if m not in guardadas or (m == mes_actual and pd.isna(guardadas[m]))]
    if pendientes:
        print(f"Buscando {len(pendientes)} fechas de publicación del IPC en ALFRED (se guardan en caché)...")
        try:
            with ThreadPoolExecutor(max_workers=4) as ex:
                for m, f in zip(pendientes, ex.map(lambda m: _fecha_ipc_del_mes(m, hoy), pendientes)):
                    guardadas[m] = f
            pd.DataFrame({"mes": list(guardadas), "fecha": list(guardadas.values())}).sort_values("mes").to_csv(cache, index=False)
        except Exception as e:
            print(f"  Aviso: ALFRED no respondió ({e}). Se usa el día 12 de cada mes como aproximación.")
            return pd.DatetimeIndex([m + pd.Timedelta(days=11) for m in meses if m + pd.Timedelta(days=11) < hoy])
    return pd.DatetimeIndex(sorted(pd.Timestamp(f) for f in guardadas.values() if pd.notna(f)))


def get_flujos_etf(hoy):
    """Flujos netos diarios de los ETF de BTC al contado (USD millones) desde Farside, con caché diaria."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache = CACHE_DIR / "flujos_etf_farside.csv"
    if cache.exists() and pd.Timestamp(cache.stat().st_mtime, unit="s").normalize() == hoy:
        return pd.read_csv(cache, index_col=0, parse_dates=True).iloc[:, 0]
    try:
        req = urllib.request.Request("https://farside.co.uk/bitcoin-etf-flow-all-data/", headers={"User-Agent": USER_AGENT})
        html = urllib.request.urlopen(req, timeout=30).read().decode("utf-8", "replace")
        tabla = max(pd.read_html(io.StringIO(html)), key=len)
        fechas = pd.to_datetime(tabla["Date"], format="%d %b %Y", errors="coerce")
        texto = tabla["Total"].astype(str).str.replace(",", "").str.strip()
        valores = pd.to_numeric(texto.str.strip("()").replace("-", "0"), errors="coerce")
        valores = valores.where(~texto.str.startswith("("), -valores)
        flujos = pd.Series(valores.values, index=fechas, name="flujo_etf_mm")[fechas.notna().values].fillna(0)
        flujos.to_csv(cache)
        return flujos
    except Exception as e:
        if cache.exists():
            print(f"  Aviso: Farside no respondió ({e}); uso la copia en caché.")
            return pd.read_csv(cache, index_col=0, parse_dates=True).iloc[:, 0]
        print(f"  Aviso: no hay flujos de ETF disponibles ({e}); se omite ese módulo.")
        return None


def senal_cruces(precio):
    """SMA corta, SMA larga y estado: 1 = cruce de la muerte vigente (SMA corta < larga), 0 = cruce dorado."""
    sma_c = precio.rolling(SMA_CORTA).mean()
    sma_l = precio.rolling(SMA_LARGA).mean()
    estado = (sma_c < sma_l).astype(float).where(sma_l.notna())
    return sma_c, sma_l, estado


def meses_desde_halving(fechas):
    """Meses transcurridos desde el último halving (incluye el próximo estimado para fechas futuras)."""
    fechas = pd.DatetimeIndex(fechas)
    todos = HALVINGS.append(pd.DatetimeIndex([PROXIMO_HALVING_EST]))
    pos = todos.searchsorted(fechas, side="right") - 1
    base = todos[np.clip(pos, 0, None)]
    return pd.Series(np.asarray((fechas - base).days) / 30.44, index=fechas).where(pos >= 0)


def fase_bajista_calendario(fechas):
    """1 si la fecha cae en la ventana bajista típica del ciclo (meses 18-30 desde el halving). Es determinística:
    depende solo del calendario de halvings, así que se puede proyectar sin conocer el precio futuro."""
    mc = meses_desde_halving(fechas)
    return ((mc >= FASE_BAJISTA_MESES[0]) & (mc < FASE_BAJISTA_MESES[1])).astype(float)


def variables_ciclo(btc):
    """Variables del ciclo de 4 años sobre BTC diario: ATH acumulado, caída desde ATH, SMA de 200 semanas,
    distancia a ella, meses desde el halving y ventana bajista por calendario."""
    ath = btc.cummax()
    sma_s = btc.resample("W-SUN").last().rolling(SMA_SEMANAS).mean().reindex(btc.index, method="ffill")
    return pd.DataFrame({
        "ATH": ath,
        "dd_ath": btc / ath - 1,
        "SMA_200S": sma_s,
        "dist_200s": btc / sma_s - 1,
        "mes_ciclo": meses_desde_halving(btc.index).values,
        "bajista_cal": fase_bajista_calendario(btc.index).values,
    }, index=btc.index)


def construir_datos(hoy):
    print("Descargando datos en vivo (Yahoo Finance, FRED, ALFRED y Farside)...")
    btc = get_yf_close("BTC-USD", "BTC", BTC_INICIO_SMA)
    btc = btc[btc.index < hoy]                  # descarta la vela diaria en curso
    ultimo_dia = btc.index.max()
    sma_c, sma_l, estado = senal_cruces(btc)
    tecnico = pd.concat([sma_c.rename("SMA_C"), sma_l.rename("SMA_L"), estado.rename("cruce_muerte")], axis=1)
    ciclo = variables_ciclo(btc)

    dxy = get_yf_close("DX-Y.NYB", "DXY", BTC_INICIO_SMA)   # desde 2014 para el estudio de análogos
    fred = [get_fred(s) for s in ["DGS2", "DGS5", "DGS10", "FEDFUNDS", "DFEDTARU", "M2SL"]]
    # Los modelos usan la ventana 2020-hoy: el DXY se recorta ahí para que su muestra no cambie.
    macro = pd.concat([dxy.loc[START_DATE:], get_yf_close("^MOVE", "MOVE", START_DATE)] + fred, axis=1).sort_index()

    # BTC completo (2014-hoy) para cruces, ciclos, fondo y análogos, con la macro diaria arrastrada al último dato
    macro_hist = pd.concat([dxy] + fred, axis=1).sort_index()
    macro_hist = macro_hist.reindex(macro_hist.index.union(btc.index)).ffill().reindex(btc.index)
    historia = pd.concat([btc, tecnico, ciclo, macro_hist[["DGS2", "DGS10", "DFEDTARU", "DXY"]]], axis=1)

    # Diario en días calendario (BTC opera 7 días); lo macro se arrastra al último dato publicado
    d = pd.concat([btc, tecnico, ciclo, macro.reindex(macro.index.union(btc.index)).ffill().reindex(btc.index)], axis=1)
    d = d.loc[START_DATE:]

    # Mensual (fin de mes); se descarta el mes en curso incompleto
    m = d.resample("ME").last()
    m = m[m.index <= ultimo_dia]
    m["ln_btc"] = np.log(m["BTC"])
    m["ln_m2"] = np.log(m["M2SL"])
    m["ln_dxy"] = np.log(m["DXY"])
    m["ln_move"] = np.log(m["MOVE"])
    m["spread_10_5"] = m["DGS10"] - m["DGS5"]
    m["exp_fed"] = m["DGS2"] - m["FEDFUNDS"]
    m["ret_btc"] = m["ln_btc"].diff()
    m["d10y"] = m["DGS10"].diff()
    m["d5y"] = m["DGS5"].diff()
    m["d_spread"] = m["spread_10_5"].diff()
    m["d_ln_m2"] = m["ln_m2"].diff()
    m["d_ln_dxy"] = m["ln_dxy"].diff()
    m["d_exp_fed"] = m["exp_fed"].diff()
    m["d_ln_move"] = m["ln_move"].diff()
    m["cm_L1"] = m["cruce_muerte"].shift(1)   # estado del cruce al cierre del mes ANTERIOR (evita circularidad)
    m["mes_ciclo"] = meses_desde_halving(m.index).values
    m["bajista_cal"] = fase_bajista_calendario(m.index).values
    m = m.dropna().asfreq("ME")

    fechas_ipc = get_fechas_ipc(hoy)
    flujos = get_flujos_etf(hoy)
    if flujos is not None:
        flujos = flujos[flujos.index <= ultimo_dia]
    return d, m, fechas_ipc, flujos, ultimo_dia, historia


# ==============================================================================
# 3. MÓDULO 1: CORRELACIONES POR HORIZONTE Y CICLOS DE LA FED
# ==============================================================================
def tabla_correlaciones(d, m):
    dh = d[d.index.dayofweek < 5]                     # días hábiles: el lunes incluye el fin de semana
    ret_d = np.log(dh["BTC"]).diff()
    ret_12 = m["ln_btc"].diff(12)
    filas = {
        "Bono 10Y (Δ)": (ret_d.corr(dh["DGS10"].diff()), m["ret_btc"].corr(m["d10y"]), ret_12.corr(m["DGS10"].diff(12))),
        "Bono 5Y (Δ)": (ret_d.corr(dh["DGS5"].diff()), m["ret_btc"].corr(m["d5y"]), ret_12.corr(m["DGS5"].diff(12))),
        "Spread 10Y-5Y (Δ)": (ret_d.corr((dh["DGS10"] - dh["DGS5"]).diff()), m["ret_btc"].corr(m["d_spread"]), ret_12.corr(m["spread_10_5"].diff(12))),
        "Expectativas Fed 2Y-FF (Δ)": (ret_d.corr((dh["DGS2"] - dh["FEDFUNDS"]).diff()), m["ret_btc"].corr(m["d_exp_fed"]), ret_12.corr(m["exp_fed"].diff(12))),
        "Dólar DXY (Δ log)": (ret_d.corr(np.log(dh["DXY"]).diff()), m["ret_btc"].corr(m["d_ln_dxy"]), ret_12.corr(m["ln_dxy"].diff(12))),
        "Liquidez M2 (Δ log)": (np.nan, m["ret_btc"].corr(m["d_ln_m2"]), ret_12.corr(m["ln_m2"].diff(12))),
        "MOVE (Δ log)": (ret_d.corr(np.log(dh["MOVE"]).diff()), m["ret_btc"].corr(m["d_ln_move"]), ret_12.corr(m["ln_move"].diff(12))),
    }
    t = pd.DataFrame(filas, index=["Diaria", "Mensual", "12 meses"]).T
    return t


def tabla_ciclos_fed(d, ultimo_dia):
    """Fases de la política de la Fed (alzas, recortes, pausas) según la tasa objetivo superior (DFEDTARU)."""
    tasa = d["DFEDTARU"].dropna()
    cambios = tasa.diff()
    cambios = cambios[cambios.abs() > 1e-9]
    grupos = []
    for fecha, dc in cambios.items():
        tipo = "Alzas" if dc > 0 else "Recortes"
        if grupos and grupos[-1][0] == tipo and (fecha - grupos[-1][2]).days <= 120:
            grupos[-1][2] = fecha
        else:
            grupos.append([tipo, fecha, fecha])

    fases, cursor = [], tasa.index[0]
    for tipo, ini, fin in grupos:
        antes = ini - pd.Timedelta(days=1)
        if antes > cursor:
            fases.append(("Pausa", cursor, antes))
        fases.append((tipo, antes, fin))
        cursor = fin
    if cursor < ultimo_dia:
        fases.append(("Pausa", cursor, ultimo_dia))

    filas = []
    for tipo, ini, fin in fases:
        filas.append({
            "Fase": tipo,
            "Desde": ini.date(),
            "Hasta": fin.date(),
            "Meses": round((fin - ini).days / 30.44, 1),
            "Tasa techo (%)": f"{tasa.asof(ini):.2f} -> {tasa.asof(fin):.2f}",
            "Δ tasa (pb)": round((tasa.asof(fin) - tasa.asof(ini)) * 100),
            "BTC inicio": round(d["BTC"].asof(ini)),
            "BTC fin": round(d["BTC"].asof(fin)),
            "Retorno BTC": d["BTC"].asof(fin) / d["BTC"].asof(ini) - 1,
            "Δ 10Y (pb)": round((d["DGS10"].asof(fin) - d["DGS10"].asof(ini)) * 100),
            "Δ M2": d["M2SL"].asof(fin) / d["M2SL"].asof(ini) - 1,
        })
    return pd.DataFrame(filas)


# ==============================================================================
# 4. MÓDULO 2: ARDL-ECM EN NIVELES
# ==============================================================================
def estimar_ecm(m, controles=None):
    controles = list(CONTROLES_ECM if controles is None else controles)
    y = m["ln_btc"]
    X = m[VARS_LARGO_PLAZO]
    # Controles de corto plazo: MOVE (volatilidad de bonos), cruce de la muerte del mes anterior y
    # ventana bajista del ciclo de 4 años (por calendario de halvings)
    F = m[controles]

    sel = ardl_select_order(y, maxlag=2, exog=X, maxorder=2, trend="c", fixed=F, ic="bic")
    p = max(sel.model.ar_lags or [1])
    dl = sel.model.dl_lags or {}
    order = {c: max(max(dl.get(c, [0]) or [0]), 1) for c in VARS_LARGO_PLAZO}  # el ECM necesita ≥1 rezago

    ardl = ARDL(y, lags=p, exog=X, order=order, trend="c", fixed=F)
    ardl_res = ardl.fit()
    uecm_res = UECM.from_ardl(ardl).fit()

    prm, cov = uecm_res.params, uecm_res.cov_params()
    y_l1 = "ln_btc.L1"
    alpha = prm[y_l1]
    lp = []
    for c in VARS_LARGO_PLAZO:
        th = prm[f"{c}.L1"]
        beta = -th / alpha
        g = np.array([-1 / alpha, th / alpha**2])               # método delta
        idx = [f"{c}.L1", y_l1]
        se = float(np.sqrt(g @ cov.loc[idx, idx].values @ g))
        z = beta / se
        lp.append({"var": c, "beta": beta, "se": se, "p": 2 * (1 - norm.cdf(abs(z)))})
    lp = pd.DataFrame(lp).set_index("var")

    const_lp = -prm["const"] / alpha
    equilibrio = const_lp + (m[VARS_LARGO_PLAZO] * lp["beta"]).sum(axis=1)
    brecha = m["ln_btc"] - equilibrio

    try:
        bt = uecm_res.bounds_test(case=3)   # se usan sus valores críticos (dependen de k y del caso)
    except Exception as e:
        bt = None
        print(f"  Aviso: no se pudo calcular el bounds test ({e}).")
    # F de Pesaran: test de Wald conjunto de los términos en niveles del modelo COMPLETO. Se calcula aquí
    # porque bounds_test() de statsmodels re-estima sin los regresores fijos (MOVE y cruce de la muerte).
    niveles = [y_l1] + [f"{c}.L1" for c in VARS_LARGO_PLAZO]
    bounds_F = float(np.squeeze(uecm_res.f_test(", ".join(f"{n} = 0" for n in niveles)).fvalue))
    return {"ardl": ardl_res, "uecm": uecm_res, "p": p, "order": order, "alpha": alpha,
            "lp": lp, "equilibrio": equilibrio, "brecha": brecha, "bounds": bt, "bounds_F": bounds_F,
            "controles": controles}


def imprimir_ecm(ecm, m):
    seccion("MÓDULO 2 · ARDL-ECM EN NIVELES (2020-hoy, mensual)")
    print(f"Orden elegido por BIC: ARDL({ecm['p']}, {', '.join(str(ecm['order'][c]) for c in VARS_LARGO_PLAZO)})"
          f" + ΔlnMOVE, cruce de la muerte (t-1) y fase bajista del ciclo como controles | "
          f"{int(ecm['uecm'].nobs)} observaciones")
    print(ecm["uecm"].summary())

    a = ecm["alpha"]
    pa = ecm["uecm"].pvalues["ln_btc.L1"]
    vida_media = np.log(0.5) / np.log(1 + a) if -1 < a < 0 else np.nan
    print(f"\nVelocidad de ajuste α = {a:.3f} (p = {pa:.3f}): cada mes se corrige {abs(a):.1%} de la brecha.")
    print(f"Vida media de un desvío: {vida_media:.1f} meses." if pd.notna(vida_media) else "α fuera de (-1, 0): no hay convergencia estable.")

    bt = ecm["bounds"]
    if bt is not None:
        F = ecm["bounds_F"]
        print(f"\nBounds test de Pesaran (caso 3, modelo completo): F = {F:.2f}")
        print("Valores críticos (lower = todo I(0), upper = todo I(1)):")
        print(bt.critical_values.to_string())
        cv = bt.critical_values
        if 95.0 in cv.index:
            veredicto = "hay cointegración (F > cota superior al 5 %)" if F > cv.loc[95.0, "upper"] else (
                "no hay cointegración (F < cota inferior al 5 %)" if F < cv.loc[95.0, "lower"] else "zona inconclusa al 5 %")
            print(f"Veredicto: {veredicto}.")

    print("\nRelación de largo plazo (ln BTC) y elasticidades:")
    medias = m[VARS_LARGO_PLAZO].mean()
    for c, r in ecm["lp"].iterrows():
        if c.startswith("ln_"):
            elas = r["beta"]
            txt = f"+1 % -> BTC {elas:+.2f} % | {'elástico' if abs(elas) > 1 else 'inelástico'}"
        else:
            txt = f"+25 pb -> BTC {np.exp(0.25 * r['beta']) - 1:+.1%}"
            if c == "DGS5":  # solo el nivel (siempre positivo) admite elasticidad en la media
                elas = r["beta"] * medias[c]
                txt += f" | elasticidad en la media {elas:+.2f} ({'elástico' if abs(elas) > 1 else 'inelástico'})"
        print(f"  {NOMBRES[c]:<30} β = {r['beta']:+8.3f} (ee {r['se']:.3f}, p {r['p']:.3f})  {txt}")
    b, pb = ecm["uecm"].params["cm_L1"], ecm["uecm"].pvalues["cm_L1"]
    print(f"\nCruce de la muerte vigente al cierre del mes anterior: BTC {np.exp(b) - 1:+.1%} en el mes (p {pb:.3f}), "
          "por encima de lo que explican la macro y la corrección al equilibrio.")
    if "bajista_cal" in ecm["controles"]:
        b, pb = ecm["uecm"].params["bajista_cal"], ecm["uecm"].pvalues["bajista_cal"]
        print(f"Ventana bajista del ciclo de 4 años (meses {FASE_BAJISTA_MESES[0]}-{FASE_BAJISTA_MESES[1]} desde el halving): "
              f"BTC {np.exp(b) - 1:+.1%} por mes (p {pb:.3f}).")
    print(f"Brecha actual frente al equilibrio: {np.exp(ecm['brecha'].iloc[-1]) - 1:+.1%} "
          f"({'BTC por encima' if ecm['brecha'].iloc[-1] > 0 else 'BTC por debajo'} de su nivel de equilibrio macro).")


def comparar_ecm(ecm, ecm_alt, proy=None, proy_alt=None):
    """Tabla con el ECM principal (con ciclo) y el alternativo (sin ciclo), lado a lado."""
    filas = []
    for nombre, e, p in (("Con ciclo (principal)", ecm, proy), ("Sin ciclo", ecm_alt, proy_alt)):
        fila = {"Especificación": nombre, "α": e["alpha"], "F bounds": e["bounds_F"],
                "Brecha": np.exp(e["brecha"].iloc[-1]) - 1, "BIC": e["uecm"].bic}
        for c in VARS_LARGO_PLAZO:
            fila[f"β {c}"] = e["lp"].loc[c, "beta"]
        if p is not None:
            ancla = p["Base (FedWatch)"].iloc[0]
            for k, s in p.items():
                fila[k.split(" ")[0] + " 12m"] = s.iloc[-1] / ancla - 1
        filas.append(fila)
    return pd.DataFrame(filas)


def imprimir_comparacion_ecm(tabla):
    seccion("SENSIBILIDAD DEL ECM A LA VARIABLE DE CICLO")
    v = tabla.copy()
    for c in v.columns:
        if c.endswith("12m") or c == "Brecha":
            v[c] = v[c].map(lambda x: f"{x:+.1%}")
        elif c != "Especificación":
            v[c] = v[c].map(lambda x: f"{x:.3f}" if abs(x) < 100 else f"{x:.1f}")
    print(v.T.to_string(header=False))
    print("La ventana bajista vale 0 en los 12 meses proyectados (el ciclo pasa al mes 31+), así que el modelo con ciclo "
          "proyecta más alza. Compara ambas filas antes de usar una cifra.")


# ==============================================================================
# 5. MÓDULO 3: FLUJOS DE ETF (MUESTRA CORTA, MODELO AUXILIAR)
# ==============================================================================
def modelo_etf(flujos, ecm, ultimo_dia):
    """Efecto de los flujos de ETF sobre el residuo del ECM, solo desde 2024 (la muestra con ETF)."""
    if flujos is None or len(flujos) == 0:
        return None
    fm = (flujos.resample("ME").sum() / 1000).rename("flujo_bn")    # USD miles de millones por mes
    fm = fm[fm.index <= ultimo_dia].loc[ETF_INICIO:]
    datos = pd.concat([ecm["ardl"].resid.rename("resid"), fm, fm.shift(1).rename("flujo_bn_L1")], axis=1).dropna()
    if len(datos) < 12:
        return None
    ols = sm.OLS(datos["resid"], sm.add_constant(datos[["flujo_bn", "flujo_bn_L1"]])).fit(cov_type="HC1")
    conjunto = ols.f_test("flujo_bn = 0, flujo_bn_L1 = 0")
    p_conj = float(np.squeeze(conjunto.pvalue))
    base = fm.iloc[-6:].mean()                                   # ritmo de los últimos 6 meses
    medio_iqr = (fm.quantile(0.75) - fm.quantile(0.25)) / 2      # dispersión típica desde 2024
    # Para proyectar solo sirve el efecto rezagado: el contemporáneo mezcla flujos que persiguen al precio.
    usar = ols.pvalues["flujo_bn_L1"] < 0.10
    return {"ols": ols, "p_conjunto": p_conj, "usar": usar, "mensual": fm,
            "base": base, "alto": base + medio_iqr, "bajo": base - medio_iqr}


def imprimir_etf(etf):
    seccion("MÓDULO 3 · FLUJOS DE ETF AL CONTADO (desde enero de 2024)")
    if etf is None:
        print("Sin datos suficientes de flujos de ETF; el módulo se omite.")
        return
    o = etf["ols"]
    print("Residuo del ECM = a + b·flujo_t + c·flujo_(t-1)   [flujos en USD miles de millones por mes, errores HC1]")
    print(f"  b (mismo mes)   = {o.params['flujo_bn']:+.4f} (p {o.pvalues['flujo_bn']:.3f})")
    print(f"  c (mes anterior) = {o.params['flujo_bn_L1']:+.4f} (p {o.pvalues['flujo_bn_L1']:.3f})")
    print(f"  p conjunto = {etf['p_conjunto']:.3f} | R² = {o.rsquared:.3f} | {int(o.nobs)} meses")
    print(f"  Lectura: USD 1.000 millones extra de entradas en el mes se asocian a {np.exp(o.params['flujo_bn']) - 1:+.1%} en BTC "
          "por encima de lo que explica la macro (correlación, no causalidad: los flujos también persiguen al precio).")
    print(f"  Supuestos de flujo mensual: base {etf['base']:+.1f} | alcista {etf['alto']:+.1f} | bajista {etf['bajo']:+.1f} (USD miles de millones)")
    print("  " + ("Se incluye en la proyección el efecto rezagado c (p < 0,10)." if etf["usar"] else
                  "NO se incluye en la proyección: el efecto rezagado c, el único predictivo, no es "
                  "distinguible de cero (p ≥ 0,10). El efecto del mismo mes no sirve para proyectar "
                  "porque refleja en buena parte flujos que siguen al precio."))


# ==============================================================================
# 6. MÓDULO 4: MARKOV-SWITCHING SEMANAL
# ==============================================================================
def _param_beta(res, i):
    """Nombre del coeficiente del bono 10Y en el régimen i (statsmodels lo llama x1[i] o d10y[i])."""
    return next(k for k in res.params.index
                if k.endswith(f"[{i}]") and not k.startswith(("const", "sigma2", "p[")))


def modelo_markov(m):
    # Mensual, con constante y beta conmutadas y varianza común: así los regímenes se separan por el
    # SIGNO de la sensibilidad al 10Y. (Con datos semanales y varianza conmutada, los regímenes solo
    # separan calma y estrés; con varianza conmutada mensual, un régimen dura un mes.)
    mod = MarkovRegression(m["ret_btc"], k_regimes=2, exog=m[["d10y"]], switching_variance=False)
    # Ajuste por defecto + búsqueda con arranques aleatorios (semilla fija para que sea reproducible);
    # se queda con el de mayor verosimilitud válido. Con ~80 meses hay varios óptimos locales.
    np.random.seed(20200101)
    candidatos = []
    for kwargs in [{}, {"search_reps": 50}, {"search_reps": 200}]:
        try:
            r = mod.fit(disp=False, **kwargs)
            if np.isfinite(r.llf):
                candidatos.append(r)
        except Exception:
            continue
    if not candidatos:
        raise RuntimeError("El Markov-Switching no convergió con ningún punto de partida.")
    res = max(candidatos, key=lambda r: r.llf)
    nombres_beta = [_param_beta(res, i) for i in range(2)]
    betas = np.array([res.params[n] for n in nombres_beta])
    i_neg, i_pos = int(np.argmin(betas)), int(np.argmax(betas))
    prob = res.smoothed_marginal_probabilities
    return {"res": res, "betas": betas, "i_neg": i_neg, "i_pos": i_pos,
            "prob_pos": prob[i_pos], "duraciones": res.expected_durations}


def imprimir_markov(mk):
    seccion("MÓDULO 4 · MARKOV-SWITCHING MENSUAL (retorno BTC vs. Δ bono 10Y)")
    res = mk["res"]
    print(res.summary())
    for i, nombre in [(mk["i_neg"], "Tasa libre de riesgo"), (mk["i_pos"], "Cobertura fiscal")]:
        b, pb = res.params[_param_beta(res, i)], res.pvalues[_param_beta(res, i)]
        print(f"Régimen {i} · {nombre:<20} β10Y = {b:+.3f} (p {pb:.3f}): +25 pb en el 10Y -> BTC "
              f"{np.exp(0.25 * b) - 1:+.1%} en el mes | duración esperada {mk['duraciones'][i]:.1f} meses")
    if min(mk["duraciones"]) < 3:
        print("Aviso: un régimen dura menos de 3 meses en promedio; no es un estado persistente.")
    if np.sign(mk["betas"][0]) == np.sign(mk["betas"][1]):
        print("Aviso: las dos betas tienen el mismo signo; los regímenes difieren en volatilidad, no en el signo frente al 10Y.")
    dentro = mk["prob_pos"] > 0.5
    tramos = (dentro != dentro.shift()).cumsum()[dentro]
    periodos = [f"{g.index[0]:%m-%Y} a {g.index[-1]:%m-%Y}" for _, g in dentro[dentro].groupby(tramos)]
    print(f"Periodos en régimen 'Cobertura fiscal' (prob. > 50 %): {', '.join(periodos) if periodos else 'ninguno'}")
    print(f"Probabilidad actual del régimen 'Cobertura fiscal': {mk['prob_pos'].iloc[-1]:.1%}")


# ==============================================================================
# 7. MÓDULO 5: ARX-GARCH(1,1) DIARIO CON FOMC E IPC
# ==============================================================================
def modelo_garch(d, fechas_ipc):
    g = pd.DataFrame(index=d.index)
    g["ret"] = 100 * np.log(d["BTC"]).diff()
    g["d10y"] = d["DGS10"].diff()                      # pp; 0 en fines de semana
    g["d_dxy"] = 100 * np.log(d["DXY"]).diff()
    g["d_move"] = 100 * np.log(d["MOVE"]).diff()
    g["fomc"] = g.index.isin(FOMC_FECHAS).astype(float)
    g["ipc"] = g.index.isin(fechas_ipc).astype(float)
    g["cruce_muerte"] = d["cruce_muerte"].shift(1)        # estado del día anterior
    g = g.dropna()
    x_cols = ["d10y", "d_dxy", "d_move", "fomc", "ipc", "cruce_muerte"]
    am = arch_model(g["ret"], x=g[x_cols], mean="ARX", lags=1, vol="GARCH", p=1, q=1, dist="t")
    res = am.fit(disp="off")

    z2 = res.std_resid.reindex(g.index) ** 2
    normal = z2[(g["fomc"] == 0) & (g["ipc"] == 0)].mean()
    mult = {"fomc": z2[g["fomc"] == 1].mean() / normal, "ipc": z2[g["ipc"] == 1].mean() / normal,
            # Varianza extra (sobre lo que ya capta el GARCH) en cada régimen técnico, relativa al promedio
            "muerte": z2[g["cruce_muerte"] == 1].mean() / z2.mean(),
            "dorado": z2[g["cruce_muerte"] == 0].mean() / z2.mean()}
    return {"res": res, "datos": g, "x_cols": x_cols, "mult": mult}


def bandas_garch(gm, fechas_futuras, estado_mes=None):
    """Desviación acumulada (en log) por mes futuro: varianza GARCH diaria + recargo en días de evento
    + ajuste por el régimen técnico proyectado (cruce de la muerte o dorado) si se entrega `estado_mes`."""
    res = gm["res"]
    inicio = fechas_futuras[0] + pd.Timedelta(days=1)
    dias = pd.date_range(inicio, fechas_futuras[-1], freq="D")
    H = len(dias)
    # Variance targeting: la varianza converge a la muestral de los residuos a ritmo φ = α+β.
    # En BTC φ ≈ 1 y, sin este ancla, la constante omega hace crecer la varianza sin límite a 12 meses.
    x_fut = {c: np.zeros((1, 1)) for c in gm["x_cols"]}
    var_1 = float(res.forecast(horizon=1, x=x_fut, reindex=False).variance.values[-1, 0])
    var_lp = float(np.nanvar(res.resid))
    phi = min(res.params["alpha[1]"] + res.params["beta[1]"], 0.9999)
    var_d = pd.Series(var_lp + phi ** np.arange(H) * (var_1 - var_lp), index=dias)

    var_mes = var_d.resample("ME").sum()
    media_d = var_d.resample("ME").mean()
    ultimo_fomc = FOMC_FECHAS.max()
    for mes in var_mes.index:
        n_fomc = ((FOMC_FECHAS.to_period("M") == mes.to_period("M")).sum()
                  if mes <= ultimo_fomc + pd.offsets.MonthEnd(0) else 8 / 12)
        extra = (max(gm["mult"]["ipc"], 1) - 1) * 1 + (max(gm["mult"]["fomc"], 1) - 1) * n_fomc
        var_mes[mes] += extra * media_d[mes]
        if estado_mes is not None:
            # régimen vigente al inicio del mes (cierre del mes anterior)
            previo = estado_mes[estado_mes.index < mes]
            if len(previo):
                var_mes[mes] *= gm["mult"]["muerte"] if previo.iloc[-1] == 1 else gm["mult"]["dorado"]
    sigma_acum = np.sqrt(var_mes.cumsum()) / 100
    return pd.concat([pd.Series([0.0], index=[fechas_futuras[0]]), sigma_acum]), np.sqrt(var_mes.iloc[0]) / 100


def imprimir_garch(gm, vol_mes1):
    seccion("MÓDULO 5 · ARX-GARCH(1,1) DIARIO (t de Student) CON FOMC E IPC")
    res = gm["res"]
    print(res.summary())
    print(f"\nRetorno medio extra en día FOMC: {res.params['fomc']:+.2f} % (p {res.pvalues['fomc']:.3f}) | "
          f"día IPC: {res.params['ipc']:+.2f} % (p {res.pvalues['ipc']:.3f})")
    print(f"Varianza en día FOMC = {gm['mult']['fomc']:.2f}× un día normal | día IPC = {gm['mult']['ipc']:.2f}×")
    print(f"Cruce de la muerte vigente (día anterior): retorno diario extra {res.params['cruce_muerte']:+.3f} % "
          f"(p {res.pvalues['cruce_muerte']:.3f}) | varianza {gm['mult']['muerte']:.2f}× el promedio "
          f"(cruce dorado: {gm['mult']['dorado']:.2f}×)")
    print(f"Volatilidad condicional proyectada para el próximo mes (1σ, con eventos): ±{vol_mes1:.2%}")


# ==============================================================================
# 8. MÓDULO 6: ANTICIPACIÓN VS. SORPRESA EN REUNIONES FOMC
# ==============================================================================
def estudio_eventos(d, ultimo_dia, ventana=20):
    dh = d[d.index.dayofweek < 5].dropna(subset=["DGS2"])
    ln_btc = np.log(d["BTC"])
    filas = []
    for f in FOMC_FECHAS[FOMC_FECHAS <= ultimo_dia]:
        pos_b = dh.index.searchsorted(f)            # primer día hábil >= reunión
        if pos_b >= len(dh) or pos_b - 1 - ventana < 0:
            continue
        b, a, a0 = dh.index[pos_b], dh.index[pos_b - 1], dh.index[pos_b - 1 - ventana]
        filas.append({
            "fecha": f,
            "sorpresa": dh["DGS2"].iloc[pos_b] - dh["DGS2"].iloc[pos_b - 1],
            "ret_dia": ln_btc.asof(b) - ln_btc.asof(a),
            "anticipacion": dh["DGS2"].iloc[pos_b - 1] - dh["DGS2"].iloc[pos_b - 1 - ventana],
            "ret_previo": ln_btc.asof(a) - ln_btc.asof(a0),
        })
    ev = pd.DataFrame(filas).set_index("fecha")
    sorp = sm.OLS(ev["ret_dia"], sm.add_constant(ev["sorpresa"])).fit(cov_type="HC1")
    antic = sm.OLS(ev["ret_previo"], sm.add_constant(ev["anticipacion"])).fit(cov_type="HC1")
    return {"eventos": ev, "sorpresa": sorp, "anticipacion": antic, "ventana": ventana}


def imprimir_eventos(es, probs, e_dr, proxima):
    seccion("MÓDULO 6 · FOMC: EFECTO ANTICIPACIÓN VS. EFECTO SORPRESA")
    s, a = es["sorpresa"], es["anticipacion"]
    print(f"{len(es['eventos'])} reuniones. Sorpresa = Δ bono 2Y el día de la decisión; anticipación = Δ bono 2Y "
          f"en los {es['ventana']} días hábiles previos.")
    print(f"  Sorpresa:     +1 pp en el 2Y el día -> BTC {np.exp(s.params['sorpresa']) - 1:+.1%} ese día "
          f"(p {s.pvalues['sorpresa']:.3f}, R² {s.rsquared:.2f})")
    print(f"  Anticipación: +1 pp en el 2Y antes  -> BTC {np.exp(a.params['anticipacion']) - 1:+.1%} en la ventana previa "
          f"(p {a.pvalues['anticipacion']:.3f}, R² {a.rsquared:.2f})")
    print(f"\nFedWatch para la reunión del {proxima:%d-%m-%Y}: E[Δr] = Σ P_k·Δr_k = {e_dr:+.4f} pp (ya descontado)."
          if proxima is not None else f"\nFedWatch: E[Δr] = {e_dr:+.4f} pp.")
    print("Reacción estimada de BTC el día de la decisión, según el resultado (sorpresa = Δr_k - E[Δr]):")
    for dr, p in probs.items():
        sorpresa = dr - e_dr
        print(f"  {dr * 100:+4.0f} pb (prob. {p:5.1%}): sorpresa {sorpresa * 100:+6.1f} pb -> BTC "
              f"{np.exp(s.params['sorpresa'] * sorpresa) - 1:+.2%}")
    print("  Nota: el 2Y reacciona menos que 1 a 1 a la tasa; tomar la escala como aproximación.")


# ==============================================================================
# 8b. MÓDULO 7: CRUCE DE LA MUERTE (SMA50 VS. SMA200)
# ==============================================================================
def ciclos_halving(precio, ultimo_dia):
    """Ciclos de 4 años: halving -> máximo del ciclo -> mínimo posterior -> siguiente halving."""
    filas = []
    for i, h in enumerate(HALVINGS):
        sig = HALVINGS[i + 1] if i + 1 < len(HALVINGS) else PROXIMO_HALVING_EST
        ventana = precio.loc[h:min(sig, ultimo_dia)]
        if h in PICOS_FUERA_DE_DATOS:
            pico, p_pico = PICOS_FUERA_DE_DATOS[h]
        else:
            # El techo del ciclo se busca en los 24 meses posteriores al halving (históricamente llega a
            # los 12-18 meses); si no, un repunte previo al siguiente halving (p. ej. mar-2024) lo confunde.
            v_pico = ventana.loc[:h + pd.DateOffset(months=24)]
            pico, p_pico = v_pico.idxmax(), v_pico.max()
        despues = ventana.loc[pico:]
        piso, p_piso = despues.idxmin(), despues.min()
        vigente = sig > ultimo_dia
        # En el ciclo en curso el mínimo no está confirmado mientras el precio siga cerca de él
        piso_confirmado = not vigente or precio.loc[piso:].max() / p_piso > 1.5
        filas.append({
            "Halving": h, "Máximo": pico, "BTC máximo": p_pico,
            "Meses halving→máximo": (pico - h).days / 30.44,
            "Mínimo": piso, "BTC mínimo": p_piso,
            "Caída máx→mín": p_piso / p_pico - 1 if pd.notna(p_pico) else np.nan,
            "Meses máximo→mínimo": (piso - pico).days / 30.44,
            "Siguiente halving": sig,
            "Meses mínimo→halving": (sig - piso).days / 30.44,
            "Vigente": vigente, "Mínimo confirmado": piso_confirmado,
        })
    return pd.DataFrame(filas)


def fase_ciclo(fecha, ciclos):
    """Fase del ciclo de 4 años en `fecha` y meses transcurridos desde el último halving."""
    previos = ciclos[ciclos["Halving"] <= fecha]
    if previos.empty:
        return "Antes del primer halving", np.nan
    c = previos.iloc[-1]
    meses = (fecha - c["Halving"]).days / 30.44
    if fecha <= c["Máximo"]:
        fase = "Alcista post-halving"
    elif fecha <= c["Mínimo"] or not c["Mínimo confirmado"]:
        fase = "Bajista (máximo→mínimo)" if c["Mínimo confirmado"] else "Bajista (mínimo sin confirmar)"
    else:
        fase = "Recuperación pre-halving"
    return fase, meses


def estudio_cruces(historia, m, ultimo_dia):
    """Todos los cruces SMA corta/larga de la historia de BTC y lo que hizo el precio después."""
    precio = historia["BTC"]
    ciclos = ciclos_halving(precio, ultimo_dia)
    est = historia["cruce_muerte"].dropna()
    cambios = est.diff()
    cambios = cambios[cambios.abs() > 0]
    filas = []
    for i, (f, c) in enumerate(cambios.items()):
        p0 = precio[f]
        fase, meses = fase_ciclo(f, ciclos)
        fila = {"Fecha": f.date(), "Tipo": "Muerte" if c > 0 else "Dorado", "BTC": round(p0),
                "Fase ciclo 4 años": fase, "Mes del ciclo": round(meses),
                "Desde máx. 12m": p0 / precio.loc[f - pd.Timedelta(days=365):f].max() - 1}
        for h in HORIZONTES_CRUCE:
            fh = f + pd.Timedelta(days=h)
            fila[f"{h} días"] = precio.asof(fh) / p0 - 1 if fh <= ultimo_dia else np.nan
        # Peor y mejor punto en los 180 días siguientes
        ventana = precio.loc[f:f + pd.Timedelta(days=180)]
        fila["Caída máx. 180d"] = ventana.min() / p0 - 1
        fila["Días al mínimo"] = (ventana.idxmin() - f).days
        fila["Subida máx. 180d"] = ventana.max() / p0 - 1
        fin = cambios.index[i + 1] if i + 1 < len(cambios) else ultimo_dia
        fila["Duró (días)"] = (fin - f).days
        fila["Vigente"] = i + 1 == len(cambios)
        filas.append(fila)
    tabla = pd.DataFrame(filas)
    r = m[["ret_btc", "cm_L1"]].dropna()
    por_regimen = r.groupby("cm_L1")["ret_btc"].agg(["mean", "std", "count"]).rename(index={0.0: "Dorado", 1.0: "Muerte"})
    ult = historia.iloc[-1]
    actual = {
        "estado": "Muerte" if ult["cruce_muerte"] == 1 else "Dorado",
        "desde": cambios.index[-1] if len(cambios) else None,
        "distancia": ult["SMA_C"] / ult["SMA_L"] - 1,
        "sma_c": ult["SMA_C"], "sma_l": ult["SMA_L"],
    }
    fase_hoy, meses_hoy = fase_ciclo(ultimo_dia, ciclos)
    actual.update({"fase_ciclo": fase_hoy, "mes_ciclo": meses_hoy})
    return {"tabla": tabla, "por_regimen": por_regimen, "actual": actual, "resumen": resumen_cruces(tabla),
            "ciclos": ciclos}


def resumen_cruces(tabla, tipo="Muerte"):
    """Estadística de lo que hizo BTC después de cada cruce de un tipo: media, mediana y % de veces al alza."""
    t = tabla[tabla["Tipo"] == tipo]
    filas = {}
    for h in HORIZONTES_CRUCE:
        s = t[f"{h} días"].dropna()
        filas[f"{h} días"] = {"Casos": len(s), "Media": s.mean(), "Mediana": s.median(),
                              "% al alza": (s > 0).mean() if len(s) else np.nan,
                              "Peor": s.min(), "Mejor": s.max()}
    s = t["Caída máx. 180d"]
    filas["Caída máx. 180d"] = {"Casos": len(s), "Media": s.mean(), "Mediana": s.median(),
                                "% al alza": np.nan, "Peor": s.min(), "Mejor": s.max()}
    return pd.DataFrame(filas).T


def vista_ciclos(ciclos):
    """Tabla de ciclos de 4 años lista para mostrar."""
    v = pd.DataFrame({
        "Halving": ciclos["Halving"].dt.strftime("%d-%m-%Y"),
        "Máximo del ciclo": [f"{f:%d-%m-%Y}" + ("" if pd.isna(p) else f" (${p:,.0f})")
                             for f, p in zip(ciclos["Máximo"], ciclos["BTC máximo"])],
        "Meses halving→máx.": ciclos["Meses halving→máximo"].round(1),
        "Mínimo posterior": [f"{f:%d-%m-%Y} (${p:,.0f})" + ("" if ok else " *")
                             for f, p, ok in zip(ciclos["Mínimo"], ciclos["BTC mínimo"], ciclos["Mínimo confirmado"])],
        "Caída máx.→mín.": ciclos["Caída máx→mín"].map(pct),
        "Meses bajando": ciclos["Meses máximo→mínimo"].round(1),
        "Meses mín.→halving": ciclos["Meses mínimo→halving"].round(1),
    })
    return v


def imprimir_ciclos(cz):
    seccion("CICLO DE 4 AÑOS (HALVING A HALVING)")
    print(vista_ciclos(cz["ciclos"]).to_string(index=False))
    print("* mínimo del ciclo en curso aún no confirmado. El máximo de dic-2013 es anterior a los datos de Yahoo.")
    c = cz["ciclos"]
    completos = c[c["Mínimo confirmado"] & c["BTC máximo"].notna()]
    if len(completos):
        print(f"Promedio de ciclos completos: {completos['Meses halving→máximo'].mean():.0f} meses del halving al máximo, "
              f"{completos['Meses máximo→mínimo'].mean():.0f} meses de caída ({completos['Caída máx→mín'].mean():+.0%}), "
              f"{completos['Meses mínimo→halving'].mean():.0f} meses del mínimo al siguiente halving.")
    a = cz["actual"]
    print(f"Hoy: {a['fase_ciclo']}, mes {a['mes_ciclo']:.0f} desde el halving de abril de 2024.")


def estimar_fondo(historia, ciclos, ultimo_dia, proy=None, sigma_acum=None):
    """Niveles de referencia para el mínimo del ciclo en curso, según cómo terminaron los ciclos anteriores."""
    p = historia["BTC"]
    hoy_p = p.iloc[-1]
    act = ciclos.iloc[-1]
    ath, f_ath = act["BTC máximo"], act["Máximo"]
    previos = ciclos.iloc[:-1]
    completos = previos[previos["Caída máx→mín"].notna()]
    sma_s = historia["SMA_200S"].iloc[-1]
    filas = []

    def agregar(grupo, metodo, referencia, precio):
        filas.append({"Grupo": grupo, "Método": metodo, "Referencia histórica": referencia, "Precio": precio,
                      "Desde ATH": precio / ath - 1, "Vs. hoy": precio / hoy_p - 1})

    agregar("Precio", "Mínimo del ciclo hasta ahora", f"{act['Mínimo']:%d-%m-%Y}", act["BTC mínimo"])
    # 1) Caída desde el ATH como en los ciclos anteriores, y su tendencia decreciente
    for _, r in completos.iterrows():
        agregar("Caída desde ATH", f"Caída como el ciclo {r['Halving'].year}", f"{r['Caída máx→mín']:+.1%}",
                ath * (1 + r["Caída máx→mín"]))
    if len(completos) >= 2:
        dd = completos["Caída máx→mín"].values
        extrap = dd[-1] + (dd[-1] - dd[-2])
        agregar("Caída desde ATH", "Caídas cada vez menores (extrapolación lineal)", f"{extrap:+.1%}", ath * (1 + extrap))
    # 2) SMA de 200 semanas: tocada o perforada en los mínimos anteriores
    agregar("SMA 200 semanas", f"Tocar la SMA {SMA_SEMANAS} semanas", "0 %", sma_s)
    for _, r in previos[previos["Mínimo confirmado"]].iterrows():
        s = historia["SMA_200S"].asof(r["Mínimo"])
        if pd.notna(s):
            ratio = p.asof(r["Mínimo"]) / s - 1
            agregar("SMA 200 semanas", f"Perforarla como en {r['Mínimo']:%m-%Y}", f"{ratio:+.0%} vs. SMA", sma_s * (1 + ratio))
    # 3) ATH del ciclo anterior como soporte (en 2022 el mínimo quedó 19 % bajo el ATH de 2017)
    prev = previos.iloc[-1]
    agregar("ATH ciclo anterior", f"ATH del ciclo anterior ({prev['Máximo']:%m-%Y})", "soporte", prev["BTC máximo"])
    for i in range(1, len(previos)):
        a, b = previos.iloc[i - 1], previos.iloc[i]
        if pd.notna(a["BTC máximo"]):
            ratio = b["BTC mínimo"] / a["BTC máximo"] - 1
            agregar("ATH ciclo anterior", f"Mínimo vs. ATH previo como en {b['Mínimo']:%Y}", f"{ratio:+.0%}",
                    prev["BTC máximo"] * (1 + ratio))
    # 4) Modelo: mínimo de cada trayectoria proyectada (sin contar el ancla) y banda -1σ del escenario base
    if proy is not None:
        for nombre, s in proy.items():
            fut = s.iloc[1:]
            agregar("Modelo ECM", f"{nombre}: mínimo de la trayectoria", f"{fut.idxmin():%m-%Y}", fut.min())
        if sigma_acum is not None:
            base = proy["Base (FedWatch)"]
            banda = (base * np.exp(-sigma_acum.values)).iloc[1:]
            agregar("Modelo ECM", "Base: mínimo de la banda -1σ (GARCH)", f"{banda.idxmin():%m-%Y}", banda.min())

    tabla = pd.DataFrame(filas).sort_values("Precio", ascending=False).reset_index(drop=True)
    metodos = tabla[tabla["Grupo"] != "Modelo ECM"]["Precio"]
    meses = previos[previos["Mínimo confirmado"]]["Meses máximo→mínimo"]
    ventana = (f_ath + pd.Timedelta(days=meses.min() * 30.44), f_ath + pd.Timedelta(days=meses.max() * 30.44))
    return {"tabla": tabla, "ath": ath, "f_ath": f_ath, "hoy": hoy_p, "sma_200s": sma_s,
            "zona": (metodos.quantile(0.25), metodos.median(), metodos.quantile(0.75)),
            "ventana": ventana, "meses_desde_ath": (ultimo_dia - f_ath).days / 30.44, "minimo_actual": act["BTC mínimo"],
            "f_minimo_actual": act["Mínimo"]}


def vista_fondo(fz):
    t = fz["tabla"].copy()
    t["Precio"] = t["Precio"].map(lambda x: f"${x:,.0f}")
    t["Desde ATH"] = t["Desde ATH"].map(lambda x: f"{x:+.0%}")
    t["Vs. hoy"] = t["Vs. hoy"].map(lambda x: f"{x:+.0%}")
    return t


def imprimir_fondo(fz):
    seccion("FONDO DEL CICLO: ¿HASTA DÓNDE PODRÍA CAER BTC?")
    print(f"ATH del ciclo: ${fz['ath']:,.0f} ({fz['f_ath']:%d-%m-%Y}) | hoy ${fz['hoy']:,.0f} "
          f"({fz['hoy'] / fz['ath'] - 1:+.0%}) | SMA {SMA_SEMANAS} semanas ${fz['sma_200s']:,.0f} | "
          f"{fz['meses_desde_ath']:.1f} meses desde el ATH")
    print(vista_fondo(fz).to_string(index=False))
    q1, med, q3 = fz["zona"]
    print(f"\nRango central de los métodos históricos (cuartiles): ${q1:,.0f} – ${q3:,.0f} (mediana ${med:,.0f}).")
    v0, v1 = fz["ventana"]
    print(f"Por calendario, los mínimos llegaron entre {((v0 - fz['f_ath']).days / 30.44):.0f} y "
          f"{((v1 - fz['f_ath']).days / 30.44):.0f} meses después del ATH: ventana {v0:%m-%Y} a {v1:%m-%Y}.")
    print("Son niveles de referencia por analogía con 2-3 ciclos, no predicciones: el fondo real puede quedar fuera de todos.")


# ==============================================================================
# 8c. MÓDULO 10: ANÁLOGOS HISTÓRICOS ("LA HISTORIA NO SE REPITE, PERO RIMA")
# ==============================================================================
def variables_estado(historia):
    """Estado del mercado en cada día: ciclo, técnico, momentum, volatilidad y macro (Fed, curva y dólar)."""
    h = historia.asfreq("D").ffill()
    p = h["BTC"]
    r = np.log(p).diff()
    return pd.DataFrame({
        "dd_2a": p / p.rolling(730).max() - 1,   # 2 años: el ATH de 2013 es anterior a los datos de Yahoo
        "vs_sma200": p / p.rolling(SMA_LARGA).mean() - 1,
        "sma50_200": p.rolling(SMA_CORTA).mean() / p.rolling(SMA_LARGA).mean() - 1,
        "ret_30": p / p.shift(30) - 1,
        "ret_180": p / p.shift(180) - 1,
        "vol_30": r.rolling(30).std() * np.sqrt(365),
        "mes_ciclo": h["mes_ciclo"],
        "fed_12m": h["DFEDTARU"] - h["DFEDTARU"].shift(365),
        "exp_fed": h["DGS2"] - (h["DFEDTARU"] - 0.125),   # 2Y menos el punto medio del rango objetivo
        "d10y_6m": h["DGS10"] - h["DGS10"].shift(182),
        "dxy_6m": h["DXY"] / h["DXY"].shift(182) - 1,
    })


def _transformar_estado(X):
    Z = X.copy()
    for c, (_, tipo) in VARS_ANALOGOS.items():
        if tipo == "pct":
            Z[c] = np.log1p(X[c])
        elif tipo == "vol":
            Z[c] = np.log(X[c])
    return Z


def _elegir_separados(dist, k, sep):
    """Las k fechas más cercanas, separadas al menos `sep` días entre sí (un análogo por episodio)."""
    elegidos = []
    for f in dist.sort_values().index:
        if all(abs((f - e).days) > sep for e in elegidos):
            elegidos.append(f)
            if len(elegidos) == k:
                break
    return elegidos


def _despues(p, fed, f, ultimo_dia):
    """Lo que hizo BTC (y la Fed) después de la fecha `f`."""
    p0 = p.asof(f)
    fila = {}
    for hz in HORIZONTES_CRUCE:
        fh = f + pd.Timedelta(days=hz)
        fila[f"{hz} días"] = p.asof(fh) / p0 - 1 if fh <= ultimo_dia else np.nan
    v = p.loc[f:f + pd.Timedelta(days=180)]
    fila["Caída máx. 180d"] = v.min() / p0 - 1
    fila["Subida máx. 180d"] = v.max() / p0 - 1
    f6 = f + pd.Timedelta(days=182)
    fila["Fed 6m después"] = fed.asof(f6) - fed.asof(f) if f6 <= ultimo_dia else np.nan
    return fila


def estudio_analogos(historia, ciclos, ultimo_dia, k=ANALOGOS_K, sep=ANALOGOS_SEPARACION, ventana=ANALOGOS_VENTANA):
    """Momentos de la historia de BTC más parecidos a hoy, con tres criterios, y lo que pasó después:
    1) estado del mercado (11 variables estandarizadas: ciclo, técnico, momentum, volatilidad y macro);
    2) forma de la trayectoria del último año (log-precio alineado en el último día);
    3) mismo punto del reloj del ciclo: días desde el ATH y días desde el halving.
    Solo se buscan análogos ANTES del ATH del ciclo en curso: el mercado bajista actual no cuenta como su propio análogo."""
    h = historia.asfreq("D").ffill()
    p, fed = h["BTC"], h["DFEDTARU"]
    act = ciclos.iloc[-1]
    hasta = act["Máximo"]
    hoy_p = p.iloc[-1]

    offs = np.arange(-(ventana - 1), 366)

    def camino(f):
        """Precio desde `ventana` días antes hasta 365 días después de `f`, reescalado al precio de hoy en el día 0."""
        return pd.Series(p.reindex(f + pd.to_timedelta(offs, unit="D")).values / p[f] * hoy_p, index=offs)

    # 1) Estado del mercado: distancia euclidiana (media de cuadrados) entre variables estandarizadas
    X = variables_estado(historia)
    Z = _transformar_estado(X)
    cand = Z[Z.index < hasta].dropna()
    mu, sd = cand.mean(), cand.std()
    z0 = (Z.loc[ultimo_dia] - mu) / sd
    dz = (cand - mu) / sd - z0
    dist = np.sqrt((dz ** 2).mean(axis=1))
    filas, caminos_estado = [], {}
    for f in _elegir_separados(dist, k, sep):
        fase, meses = fase_ciclo(f, ciclos)
        fila = {"Fecha": f, "Distancia": dist[f], "Más distinta": VARS_ANALOGOS[dz.loc[f].abs().idxmax()][0],
                "Fase ciclo 4 años": fase, "Mes del ciclo": meses, "BTC": p[f]}
        fila.update(_despues(p, fed, f, ultimo_dia))
        filas.append(fila)
        caminos_estado[f"{f:%d-%m-%Y}"] = camino(f)
    estado = pd.DataFrame(filas)
    comparacion = pd.DataFrame({"Hoy": X.loc[ultimo_dia], **{f"{f:%d-%m-%Y}": X.loc[f] for f in estado["Fecha"]}})

    # 2) Forma de la trayectoria: RMSE entre log-precios alineados en el último día, entre tramos con la misma forma
    #    (correlación >= ANALOGOS_CORR_MIN). "Ajuste" compara con un camino plano: 0 % = no mejor que plano.
    W = np.lib.stride_tricks.sliding_window_view(np.log(p.values), ventana)
    R = W - W[:, -1:]
    a = R[-1]
    rmse = pd.Series(np.sqrt(((R - a) ** 2).mean(axis=1)), index=p.index[ventana - 1:])
    Rc, ac = R - R.mean(axis=1, keepdims=True), a - a.mean()
    corr = pd.Series((Rc @ ac) / np.sqrt((Rc ** 2).sum(axis=1) * (ac ** 2).sum()), index=rmse.index)
    rmse_plano = np.sqrt(np.mean(a ** 2))
    filas, caminos = [], {}
    validos = rmse[(rmse.index < hasta) & (corr >= ANALOGOS_CORR_MIN).values]
    for f in _elegir_separados(validos, k, sep):
        fase, meses = fase_ciclo(f, ciclos)
        fila = {"Fecha": f, "Ajuste vs. camino plano": 1 - rmse[f] / rmse_plano, "Correlación": corr[f],
                "Fase ciclo 4 años": fase, "Mes del ciclo": meses, "BTC": p[f],
                f"Retorno {ventana}d previos": p[f] / p[f - pd.Timedelta(days=ventana - 1)] - 1}
        fila.update(_despues(p, fed, f, ultimo_dia))
        filas.append(fila)
        caminos[f"{f:%d-%m-%Y}"] = camino(f)
    trayectoria = pd.DataFrame(filas)
    camino_hoy = pd.Series(p.iloc[-ventana:].values, index=np.arange(-(ventana - 1), 1))

    # 3) Reloj del ciclo: misma distancia (en días) desde el ATH y desde el halving en los ciclos anteriores
    relojes, curvas, dias, marcas = [], {"ATH": {}, "Halving": {}}, {}, {"ATH": {}, "Halving": {}}
    for reloj, col in (("ATH", "Máximo"), ("Halving", "Halving")):
        dias[reloj] = (ultimo_dia - act[col]).days
        ref_act = act["BTC máximo"] if reloj == "ATH" else p.asof(act[col])
        tray_act = np.log(p.loc[act[col]:ultimo_dia].values / ref_act)
        clave = f"{act['Halving'].year} (actual)"
        curvas[reloj][clave] = pd.Series(tray_act, index=np.arange(len(tray_act)))
        # Mínimo de cada ciclo en el reloj: (días desde la base, precio relativo, confirmado)
        marcas[reloj][clave] = ((act["Mínimo"] - act[col]).days, act["BTC mínimo"] / ref_act, False)
        for _, c in ciclos.iloc[:-1].iterrows():
            b = c[col]
            t = b + pd.Timedelta(days=dias[reloj])
            if t < p.index[0]:
                continue
            ref = c["BTC máximo"] if reloj == "ATH" else (p.asof(b) if b >= p.index[0] else np.nan)
            corr_c = rmse_c = np.nan
            if pd.notna(ref) and b >= p.index[0]:
                tray = np.log(p.loc[b:b + pd.Timedelta(days=dias[reloj] + 365)].values / ref)
                curvas[reloj][str(c["Halving"].year)] = pd.Series(tray, index=np.arange(len(tray)))
                marcas[reloj][str(c["Halving"].year)] = ((c["Mínimo"] - b).days, c["BTC mínimo"] / ref, True)
                x, y = tray[:len(tray_act)], tray_act[:len(tray)]
                corr_c, rmse_c = np.corrcoef(x, y)[0, 1], np.sqrt(np.mean((x - y) ** 2))
            p0 = p.asof(t)
            fila = {"Reloj": f"Días desde el {reloj}", "Ciclo (halving)": c["Halving"].year, "Fecha equivalente": t,
                    "BTC": p0, "Desde ATH": p0 / c["BTC máximo"] - 1, "Vs. mínimo del ciclo": p0 / c["BTC mínimo"] - 1,
                    "Meses desde el mínimo": (t - c["Mínimo"]).days / 30.44,
                    "Correlación del ciclo": corr_c, "RMSE del ciclo": rmse_c}
            fila.update(_despues(p, fed, t, ultimo_dia))
            relojes.append(fila)
    relojes = pd.DataFrame(relojes)

    def _votos(df, metodo):
        r365 = df["365 días"].dropna()
        return {"Método": metodo, "Casos": len(df), "Mediana 90 días": df["90 días"].median(),
                "Mediana 180 días": df["180 días"].median(), "Mediana 365 días": r365.median(),
                "% al alza a 365 días": (r365 > 0).mean() if len(r365) else np.nan,
                "Mediana caída máx. 180d": df["Caída máx. 180d"].median()}
    resumen = pd.DataFrame([
        _votos(estado, "Estado del mercado"), _votos(trayectoria, f"Forma de los últimos {ventana} días"),
        _votos(relojes[relojes["Reloj"] == "Días desde el ATH"], "Mismos días desde el ATH"),
        _votos(relojes[relojes["Reloj"] == "Días desde el Halving"], "Mismos días desde el halving"),
    ])
    return {"estado": estado, "comparacion": comparacion, "dist_tipica": dist.median(), "trayectoria": trayectoria,
            "caminos": pd.DataFrame(caminos), "caminos_estado": pd.DataFrame(caminos_estado), "camino_hoy": camino_hoy,
            "ventana": ventana, "relojes": relojes, "curvas": curvas, "marcas": marcas,
            "dias": dias, "resumen": resumen, "hoy": X.loc[ultimo_dia], "hoy_p": hoy_p, "ultimo_dia": ultimo_dia,
            "minimo_actual": act["BTC mínimo"], "f_minimo_actual": act["Mínimo"], "ath": act["BTC máximo"],
            "f_ath": act["Máximo"], "halving": act["Halving"]}


def _fmt_estado(c, x):
    if pd.isna(x):
        return "n/d"
    tipo = VARS_ANALOGOS[c][1]
    return {"pct": f"{x:+.0%}", "vol": f"{x:.0%}", "meses": f"{x:.1f}"}.get(tipo, f"{x:+.2f} pp")


def vista_comparacion(an):
    """Variables de estado de hoy frente a cada análogo, en unidades legibles."""
    c = an["comparacion"]
    v = pd.DataFrame({col: [_fmt_estado(i, x) for i, x in c[col].items()] for col in c.columns}, index=c.index)
    v.index = [VARS_ANALOGOS[i][0] for i in c.index]
    return v


def vista_analogos(df):
    """Tabla de análogos (estado o trayectoria) lista para mostrar."""
    v = df.copy()
    for col in v.columns:
        if col in ("Fecha", "Fecha equivalente"):
            v[col] = v[col].dt.strftime("%d-%m-%Y")
        elif col == "BTC":
            v[col] = v[col].map(lambda x: f"${x:,.0f}")
        elif col in ("Distancia", "Correlación", "Correlación del ciclo"):
            v[col] = v[col].map(lambda x: "n/d" if pd.isna(x) else f"{x:.2f}")
        elif col in ("Error (RMSE log)", "RMSE del ciclo"):
            v[col] = v[col].map(lambda x: "n/d" if pd.isna(x) else f"{x:.3f}")
        elif col in ("Mes del ciclo", "Meses desde el mínimo"):
            v[col] = v[col].map(lambda x: f"{x:+.1f}" if col == "Meses desde el mínimo" else f"{x:.0f}")
        elif col == "Fed 6m después":
            v[col] = v[col].map(lambda x: "n/d" if pd.isna(x) else f"{x:+.2f} pp")
        elif col == "Ajuste vs. camino plano":
            v[col] = v[col].map(lambda x: f"{x:.0%}")
        elif col not in ("Fase ciclo 4 años", "Reloj", "Ciclo (halving)", "Método", "Casos", "Más distinta"):
            v[col] = v[col].map(lambda x: pct(x, 0))
    return v


def imprimir_analogos(an):
    seccion("ANÁLOGOS HISTÓRICOS: ¿A QUÉ MOMENTOS ANTERIORES SE PARECE HOY? (la historia no se repite, pero rima)")
    print(f"Hoy ({an['ultimo_dia']:%d-%m-%Y}): BTC ${an['hoy_p']:,.0f} | {an['dias']['ATH']} días desde el ATH "
          f"(${an['ath']:,.0f}, {an['f_ath']:%d-%m-%Y}) | {an['dias']['Halving']} días ({an['dias']['Halving'] / 30.44:.1f} meses) "
          f"desde el halving | mínimo del ciclo ${an['minimo_actual']:,.0f} ({an['f_minimo_actual']:%d-%m-%Y}, sin confirmar)")
    print("Solo se buscan análogos antes del ATH del ciclo en curso, con un análogo por episodio "
          f"(separación mínima de {ANALOGOS_SEPARACION} días).")
    print(f"\n1) POR ESTADO DEL MERCADO ({len(VARS_ANALOGOS)} variables estandarizadas). Distancia: 0 = idéntico; "
          f"la mediana de todos los días es {an['dist_tipica']:.2f}.")
    print(vista_comparacion(an).to_string())
    print()
    print(vista_analogos(an["estado"]).to_string(index=False))
    print(f"\n2) POR FORMA DE LA TRAYECTORIA (últimos {an['ventana']} días de log-precio alineados en el último día; "
          f"solo tramos con correlación >= {ANALOGOS_CORR_MIN}. Ajuste: cuánto menor es el error que el de un camino plano):")
    print(vista_analogos(an["trayectoria"]).to_string(index=False))
    print("\n3) MISMO PUNTO DEL RELOJ DEL CICLO (correlación y RMSE comparan el ciclo completo hasta ese punto):")
    print(vista_analogos(an["relojes"]).to_string(index=False))
    print("\nResumen: lo que hizo BTC después de los análogos de cada método")
    r = an["resumen"].copy()
    for col in r.columns[2:]:
        r[col] = r[col].map(lambda x: "n/d" if pd.isna(x) else (f"{x:.0%}" if col.startswith("%") else f"{x:+.0%}"))
    print(r.to_string(index=False))
    print("Son pocos episodios (3 ciclos completos) y se solapan entre métodos: sirven para encuadrar escenarios, "
          "no como probabilidades.")


def graficar_analogos(an, guardar=True):
    """2x2: análogos por estado y por forma (trayectorias reescaladas al precio de hoy) y los dos relojes del ciclo."""
    tinta, tinta2, rejilla, eje = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
    fig, axs = plt.subplots(2, 2, figsize=(16, 12.5), layout="constrained")
    (a_est, a_tray), (a_ath, a_halv) = axs

    def estilo(ax, titulo, xlab, ylab):
        ax.set_title(titulo, loc="left", color=tinta, fontsize=12)
        ax.set_xlabel(xlab, color=tinta2)
        ax.set_ylabel(ylab, color=tinta2)
        ax.grid(True, color=rejilla, lw=0.6)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(eje)
        ax.tick_params(colors=tinta2, labelsize=9)

    # Arriba: trayectorias de los análogos, reescaladas para que el día 0 coincida con el precio de hoy
    hoy_p, piso = an["hoy_p"], an["minimo_actual"]
    for ax, cam, titulo in ((a_est, an["caminos_estado"], "1 · Por estado del mercado (ciclo, técnico y macro)"),
                            (a_tray, an["caminos"], f"2 · Por forma de los últimos {an['ventana']} días")):
        for i, col in enumerate(cam.columns):
            ax.plot(cam.index, cam[col], color=ANALOGOS_COLORES[i], lw=1.3, label=col)
        ax.plot(an["camino_hoy"].index, an["camino_hoy"], color=tinta, lw=2.8, label=f"BTC, últimos {an['ventana']} días")
        ax.axhline(piso, color=tinta2, lw=0.8, label=f"Mínimo del ciclo ${piso:,.0f} ({an['f_minimo_actual']:%d-%m-%Y})")
        ax.axvline(0, color=eje, lw=1)
        ax.annotate(f"Hoy · ${hoy_p:,.0f}", (0, 1), xycoords=("data", "axes fraction"), xytext=(4, -12),
                    textcoords="offset points", fontsize=9, color=tinta, fontweight="bold")
        # Resumen en un solo punto: la mediana de los análogos a 365 días (una mediana punto a punto salta entre líneas)
        med = float(np.exp(np.log(cam.iloc[-1]).median()))
        ax.scatter([cam.index.max()], [med], color=tinta, s=45, zorder=6)
        ax.annotate(f"Mediana a\n365 días\n${med:,.0f}\n({med / hoy_p - 1:+.0%})", (cam.index.max(), med), xytext=(8, 0),
                    textcoords="offset points", va="center", fontsize=8.5, color=tinta)
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(mticker.LogLocator(base=10, subs=(1, 1.5, 2, 3, 5, 7)))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda v, _: f"${v / 1000:,.0f}k"))
        ax.yaxis.set_minor_formatter(mticker.NullFormatter())
        ax.set_xlim(cam.index.min(), cam.index.max() + 85)
        ax.legend(loc="upper left", bbox_to_anchor=(0, -0.11), frameon=False, fontsize=8.5, ncol=4)
        estilo(ax, titulo, "Días desde la fecha análoga (0 = hoy)", "USD, reescalado al precio de hoy (escala log)")

    # Abajo: relojes del ciclo. Color por ciclo (igual en ambos paneles); el ciclo en curso en tinta
    for ax, reloj, escala, xlab, ylab, ticks, fmt in (
        (a_ath, "ATH", 1, "Días desde el máximo del ciclo (ATH)", "Precio vs. ATH del ciclo (escala log)",
         [1, 0.8, 0.6, 0.4, 0.3, 0.2, 0.15], lambda v, _: f"{v - 1:+.0%}"),
        (a_halv, "Halving", 30.44, "Meses desde el halving", "Precio vs. día del halving (escala log)",
         [0.5, 1, 2, 4, 8, 16, 32], lambda v, _: f"×{v:g}"),
    ):
        for nombre, s in an["curvas"][reloj].items():
            actual = "actual" in nombre
            color = tinta if actual else CICLOS_COLORES.get(int(nombre[:4]), tinta2)
            x = s.index / escala
            ax.plot(x, np.exp(s.values), color=color, lw=2.8 if actual else 1.5,
                    label=f"Ciclo del halving {nombre}")
            ax.annotate(nombre.replace(" (actual)", "\n(en curso)"), (x[-1], np.exp(s.values[-1])), xytext=(4, 0),
                        textcoords="offset points", va="center", fontsize=8.5, color=tinta2)
            xm, ym, ok = an["marcas"][reloj][nombre]
            ax.scatter([xm / escala], [ym], marker="^", s=70, zorder=5, color=color if ok else "white",
                       edgecolor=color, linewidth=1.5)
        xh = an["dias"][reloj] / escala
        ax.axvline(xh, color=eje, lw=1)
        etiqueta = f"Hoy: día {an['dias'][reloj]}" if reloj == "ATH" else f"Hoy: mes {xh:.1f}"
        ax.annotate(etiqueta, (xh, 1), xycoords=("data", "axes fraction"), xytext=(-4, -12), textcoords="offset points",
                    ha="right", fontsize=9, color=tinta, fontweight="bold")
        ax.set_yscale("log")
        ax.yaxis.set_major_locator(mticker.FixedLocator(ticks))
        ax.yaxis.set_major_formatter(mticker.FuncFormatter(fmt))
        ax.yaxis.set_minor_locator(mticker.NullLocator())
        ax.scatter([], [], marker="^", s=60, color="white", edgecolor=tinta2, label="Mínimo del ciclo (hueco = sin confirmar)")
        ax.legend(loc="upper right" if reloj == "ATH" else "upper left", frameon=False, fontsize=8.5)
        x_max = max(len(s) for s in an["curvas"][reloj].values()) / escala
        ax.set_xlim(0, x_max * 1.1)
        titulo = ("3 · Reloj del ATH: misma distancia desde el máximo" if reloj == "ATH"
                  else "4 · Reloj del halving: misma distancia desde el halving")
        estilo(ax, titulo, xlab, ylab)

    fig.suptitle(f"BTC: ¿a qué momentos anteriores se parece hoy? ({an['ultimo_dia']:%d-%m-%Y}, ${hoy_p:,.0f})",
                 x=0.01, ha="left", fontsize=14, color=tinta)
    if guardar:
        SALIDAS_DIR.mkdir(exist_ok=True)
        ruta = SALIDAS_DIR / "analogos.png"
        fig.savefig(ruta, dpi=150)
        print(f"Gráfico de análogos guardado en {ruta}")
    return fig


def imprimir_cruces(cz, ecm, gm, ultimo_dia):
    seccion(f"MÓDULO 7 · CRUCE DE LA MUERTE (SMA{SMA_CORTA} vs. SMA{SMA_LARGA})")
    a = cz["actual"]
    dias = (ultimo_dia - a["desde"]).days if a["desde"] is not None else None
    print(f"Estado actual: CRUCE {'DE LA MUERTE' if a['estado'] == 'Muerte' else 'DORADO'}"
          + (f" desde el {a['desde']:%d-%m-%Y} ({dias} días)" if dias is not None else ""))
    print(f"SMA{SMA_CORTA} = ${a['sma_c']:,.0f} | SMA{SMA_LARGA} = ${a['sma_l']:,.0f} | distancia {a['distancia']:+.1%}")
    t = cz["tabla"].copy()
    for c in ["Desde máx. 12m"] + [f"{h} días" for h in HORIZONTES_CRUCE] + ["Caída máx. 180d", "Subida máx. 180d"]:
        t[c] = t[c].map(pct)
    t["Vigente"] = t["Vigente"].map({True: "<- actual", False: ""})
    print(f"\nTodos los cruces desde {cz['tabla']['Fecha'].iloc[0]:%m-%Y} ({len(t)}) y lo que hizo BTC después:")
    print(t.to_string(index=False))
    for tipo in ("Muerte", "Dorado"):
        r = resumen_cruces(cz["tabla"], tipo).copy()
        for c in ("Media", "Mediana", "Peor", "Mejor"):
            r[c] = r[c].map(pct)
        r["% al alza"] = r["% al alza"].map(lambda x: "" if pd.isna(x) else f"{x:.0%}")
        r["Casos"] = r["Casos"].astype(int)
        print(f"\nDespués de un cruce {'DE LA MUERTE' if tipo == 'Muerte' else 'DORADO'}:")
        print(r.to_string())
    pr = cz["por_regimen"]
    print("\nRetorno mensual de BTC según el régimen al inicio del mes:")
    for reg, fila in pr.iterrows():
        print(f"  {reg:<7} media {fila['mean']:+.1%} | desv. {fila['std']:.1%} | {int(fila['count'])} meses")
    b, pb = ecm["uecm"].params["cm_L1"], ecm["uecm"].pvalues["cm_L1"]
    print(f"\nEn el ECM (controlando macro y equilibrio): {np.exp(b) - 1:+.1%} por mes con cruce de la muerte (p {pb:.3f}).")
    print(f"En el GARCH diario: {gm['res'].params['cruce_muerte']:+.3f} % por día (p {gm['res'].pvalues['cruce_muerte']:.3f}); "
          f"varianza {gm['mult']['muerte']:.2f}× (muerte) vs. {gm['mult']['dorado']:.2f}× (dorado).")
    print("Nota: es una señal técnica construida con el propio precio; se usa rezagada para no explicar el precio con sí mismo.")


# ==============================================================================
# 8d. COMPARACIÓN CON UN CICLO ANTERIOR (p. ej., EL MERCADO BAJISTA DE 2022)
# ==============================================================================
COMPARACION_VENTANA = 90         # días de trayectoria reciente que compara la lectura "por forma"
COMPARACION_UMBRAL = 0.15        # caída mínima para marcar un tramo (y rebote mínimo que separa dos caídas)
COMPARACION_DESPUES_MIN = 120    # días del ciclo de referencia que se usan después de su mínimo (el giro)


def tramos_zigzag(s, umbral):
    """Tramos entre giros de al menos `umbral` en ambos sentidos: (inicio, fin, precio inicio, precio fin).
    El último tramo termina en el extremo más reciente, aunque todavía no haya un giro que lo confirme."""
    piv = [(s.index[0], s.iloc[0])]
    tend, ext_f, ext_v = -1, s.index[0], s.iloc[0]
    for f, v in s.items():
        if tend < 0:
            if v < ext_v:
                ext_f, ext_v = f, v
            elif v / ext_v - 1 >= umbral:
                piv.append((ext_f, ext_v))
                tend, ext_f, ext_v = 1, f, v
        else:
            if v > ext_v:
                ext_f, ext_v = f, v
            elif v / ext_v - 1 <= -umbral:
                piv.append((ext_f, ext_v))
                tend, ext_f, ext_v = -1, f, v
    piv.append((ext_f, ext_v))
    return [(a[0], b[0], a[1], b[1]) for a, b in zip(piv, piv[1:]) if b[0] > a[0]]


def precio_en_vivo():
    """Precio de BTC casi en tiempo real: velas de 1 minuto de Yahoo Finance de las últimas 24 horas (índice en UTC,
    sin zona). None si Yahoo no responde."""
    try:
        raw = yf.download("BTC-USD", period="2d", interval="1m", progress=False, auto_adjust=True)
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = close.dropna()
        if close.empty:
            return None
        idx = pd.DatetimeIndex(close.index)
        close.index = idx.tz_convert("UTC").tz_localize(None) if idx.tz is not None else idx
        return close.loc[close.index[-1] - pd.Timedelta(hours=24):].rename("BTC")
    except Exception:
        return None


def precio_exchange(timeout=4):
    """Precio de BTC en tiempo real en un exchange, sin API key: Coinbase (BTC-USD) y, si no responde, Binance
    (BTC-USDT). Devuelve {"precio", "momento" (UTC, sin zona), "apertura_24h", "max_24h", "min_24h", "fuente"} con el
    último precio y el rango de las últimas 24 horas, o None si ninguno responde."""
    fuentes = (
        ("Coinbase", "https://api.exchange.coinbase.com/products/BTC-USD/stats",
         lambda j: (j["last"], j["open"], j["high"], j["low"], None)),
        ("Binance", "https://api.binance.com/api/v3/ticker/24hr?symbol=BTCUSDT",
         lambda j: (j["lastPrice"], j["openPrice"], j["highPrice"], j["lowPrice"], j["closeTime"])),
    )
    for fuente, url, leer in fuentes:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                ultimo, apertura, maximo, minimo, ms = leer(json.loads(r.read()))
            momento = pd.Timestamp(int(ms), unit="ms") if ms else pd.Timestamp.now(tz="UTC").tz_localize(None)
            return {"precio": float(ultimo), "momento": momento, "apertura_24h": float(apertura),
                    "max_24h": float(maximo), "min_24h": float(minimo), "fuente": fuente}
        except Exception:
            continue
    return None


def _serie_con_vivo(precio, precio_hoy, hoy):
    """Cierres diarios hasta ayer + el precio en vivo como dato de hoy (días calendario, sin huecos)."""
    p = precio.asfreq("D").ffill()
    return pd.concat([p[p.index < hoy], pd.Series([float(precio_hoy)], index=[hoy])]).asfreq("D").ffill()


def precio_intradia(intervalo="4h"):
    """Cierres de BTC en velas de `intervalo` (Yahoo Finance, últimos 730 días; velas alineadas en UTC y marcadas por
    su hora de apertura, como en TradingView). Índice en UTC, sin zona. None si Yahoo no responde."""
    try:
        raw = yf.download("BTC-USD", period="730d", interval=intervalo, progress=False, auto_adjust=True)
        close = raw["Close"]
        if isinstance(close, pd.DataFrame):
            close = close.iloc[:, 0]
        close = close.dropna()
        if close.empty:
            return None
        idx = pd.DatetimeIndex(close.index)
        close.index = idx.tz_convert("UTC").tz_localize(None) if idx.tz is not None else idx
        return close.rename("BTC")
    except Exception:
        return None


def con_precio_vivo(serie, precio_hoy, momento):
    """Serie intradía + el precio en vivo como último punto (descarta lo posterior a `momento`)."""
    momento = pd.Timestamp(momento)
    s = serie[serie.index < momento]
    return pd.concat([s, pd.Series([float(precio_hoy)], index=[momento])])


def comparar_con_ciclo(precio, ciclos, precio_hoy, momento, halving_ref=2020, velocidad=1.0, intensidad=1.0,
                       ventana=COMPARACION_VENTANA, umbral=COMPARACION_UMBRAL, corrimiento=0):
    """BTC del ciclo en curso frente a un ciclo anterior (por defecto el del halving de 2020, cuyo mercado bajista
    fue 2022), con el precio de `momento` (en vivo) como último dato. Tres lecturas:
      - alineado por ATH: el ciclo anterior día por día desde su ATH, reescalado al ATH actual (contexto);
      - misma caída: desde hoy, el camino que siguió el ciclo anterior desde el primer día en que había caído lo
        mismo que hoy desde su ATH;
      - forma: desde hoy, el camino que siguió desde el día cuyos `ventana` días previos más se parecen a los de hoy
        (buscado entre su ATH y su mínimo).
    `velocidad` estira el tiempo de los caminos proyectados (1,5 = cada caída dura 1,5 veces lo que duró entonces) e
    `intensidad` escala sus variaciones en logaritmo (0,5 = la mitad de profundas). `corrimiento` mueve BTC en el
    tiempo frente al ciclo de referencia, en días: con -10, BTC queda 10 días más atrás, así que la línea alineada y
    los dos caminos se corren 10 días hacia adelante (hoy equivale a 10 días antes en el ciclo de referencia). Las
    fechas siguen siendo las reales. Son analogías, no pronósticos."""
    momento = pd.Timestamp(momento)
    hoy = momento.normalize()
    p = _serie_con_vivo(precio, precio_hoy, hoy)
    act = ciclos.iloc[-1]
    ref = ciclos[ciclos["Halving"].dt.year == halving_ref].iloc[0]
    ath_a, p_ath_a = act["Máximo"], act["BTC máximo"]
    ath_r, p_ath_r, min_r = ref["Máximo"], ref["BTC máximo"], ref["Mínimo"]
    etiqueta = str(min_r.year)
    dd_hoy = precio_hoy / p_ath_a - 1
    dia_hoy = (hoy - ath_a).days

    pr = p.loc[ath_r:min(min_r + pd.Timedelta(days=COMPARACION_DESPUES_MIN), p.index[-1])]
    dd_r = pr.loc[:min_r] / p_ath_r - 1
    alineado = pd.Series(p_ath_a * pr.values / p_ath_r,
                         index=ath_a + pd.to_timedelta(np.arange(len(pr)) - corrimiento, unit="D"))

    # Ritmo medido: cuánto tardó cada ciclo en caer lo que cayó el ciclo en curso, y cuánto cayó cada uno al mismo día
    pa = p.loc[ath_a:]
    dd_a = pa / p_ath_a - 1
    prof = dd_a.min()
    d_act = (dd_a[dd_a <= prof].index[0] - ath_a).days
    alc = dd_r[dd_r <= prof]
    d_ref = (alc.index[0] - ath_r).days if len(alc) else np.nan
    prof_ref = dd_r.loc[:ath_r + pd.Timedelta(days=dia_hoy)].min()
    vel_medida = d_act / d_ref if d_ref and pd.notna(d_ref) else np.nan
    int_medida = np.log1p(prof) / np.log1p(prof_ref) if prof_ref < 0 else np.nan

    def camino_desde(t0):
        seg = pr.loc[t0:]
        dias = np.round(np.asarray((seg.index - t0).days) * velocidad).astype(int)
        ln = pd.Series(np.log(float(precio_hoy)) + intensidad * np.log(seg.values / seg.iloc[0]),
                       index=hoy + pd.to_timedelta(dias, unit="D")).groupby(level=0).mean()
        diario = pd.date_range(hoy, ln.index[-1], freq="D")
        return np.exp(ln.reindex(ln.index.union(diario)).interpolate(method="time").loc[diario])

    # Punto de partida 1: primer día en que el ciclo anterior había caído lo mismo que hoy
    alc = dd_r[dd_r <= dd_hoy]
    t_caida = alc.index[0] if len(alc) else min_r
    # Punto de partida 2: el día cuyos `ventana` días previos más se parecen a los de hoy (log-precio alineado en el
    # último día; solo tramos con correlación >= ANALOGOS_CORR_MIN, como en los análogos)
    a = np.log(p.iloc[-ventana:].values)
    a = a - a[-1]
    s = np.log(p.loc[ath_r:min_r])
    W = np.lib.stride_tricks.sliding_window_view(s.values, ventana)
    R = W - W[:, -1:]
    rmse = np.sqrt(((R - a) ** 2).mean(axis=1))
    Rc, ac = R - R.mean(axis=1, keepdims=True), a - a.mean()
    corr = (Rc @ ac) / np.sqrt((Rc ** 2).sum(axis=1) * (ac ** 2).sum())
    validos = corr >= ANALOGOS_CORR_MIN
    i = int(np.argmin(np.where(validos, rmse, np.inf))) if validos.any() else int(np.argmin(rmse))
    t_forma = s.index[ventana - 1 + i]

    def correr(t):
        """El día del ciclo de referencia que equivale a hoy, con BTC corrido `corrimiento` días (dentro del tramo)."""
        return min(max(t + pd.Timedelta(days=corrimiento), pr.index[0]), pr.index[-2])

    def calce(t):
        """Parecido entre los `ventana` días previos a `t` en el ciclo de referencia y los últimos días de BTC."""
        w = np.log(p.loc[t - pd.Timedelta(days=ventana - 1):t].values)
        w = w - w[-1]
        return float(np.corrcoef(w, a)[0, 1]), float(1 - np.sqrt(np.mean((w - a) ** 2)) / np.sqrt(np.mean(a ** 2)))

    lecturas, filas_tramos = {}, []
    for clave, nombre, t_auto in (("caida", f"Si repite {etiqueta} desde la misma caída", t_caida),
                                  ("forma", f"Si repite {etiqueta} desde la forma más parecida", t_forma)):
        t0 = correr(t_auto)
        cam = camino_desde(t0)
        caidas = [(i0, i1, v0, v1) for i0, i1, v0, v1 in tramos_zigzag(cam, umbral) if v1 / v0 - 1 <= -umbral]
        c0, aj0 = calce(t0)
        lecturas[clave] = {"nombre": nombre, "t0": t0, "t0_auto": t_auto, "dia_ref": (t0 - ath_r).days,
                           "camino": cam, "minimo": cam.min(), "f_minimo": cam.idxmin(), "caidas": caidas,
                           "correlacion": c0, "ajuste": aj0}
        for i0, i1, v0, v1 in caidas:
            filas_tramos.append({"Lectura": nombre, "Empieza": i0, "Termina": i1, "Precio al empezar": v0,
                                 "Precio al terminar": v1, "Caída": v1 / v0 - 1, "Días": (i1 - i0).days})

    min_al = p_ath_a * pr.loc[min_r] / p_ath_r
    minimos = [("Mínimo del ciclo en curso (hasta ahora)", pa.min(), pa.idxmin()),
               (f"{etiqueta} alineado por ATH (su caída máxima)", min_al,
                ath_a + (min_r - ath_r) - pd.Timedelta(days=corrimiento))]
    minimos += [(l["nombre"], l["minimo"], l["f_minimo"]) for l in lecturas.values()]
    minimos = pd.DataFrame([{"Lectura": n, "Precio mínimo": v, "Fecha": f, "Vs. ahora": v / precio_hoy - 1,
                             "Desde el ATH": v / p_ath_a - 1} for n, v, f in minimos])
    columnas = ["Lectura", "Empieza", "Termina", "Precio al empezar", "Precio al terminar", "Caída", "Días"]
    return {"etiqueta": etiqueta, "precio": p, "precio_hoy": float(precio_hoy), "momento": momento, "hoy": hoy,
            "ath": ath_a, "p_ath": p_ath_a, "ath_ref": ath_r, "min_ref": min_r, "dd_hoy": dd_hoy, "dia_hoy": dia_hoy,
            "min_actual": pa.min(), "f_min_actual": pa.idxmin(), "alineado": alineado, "lecturas": lecturas,
            "tramos": pd.DataFrame(filas_tramos, columns=columnas), "minimos": minimos,
            "prof": prof, "d_act": d_act, "d_ref": d_ref, "prof_ref": prof_ref,
            "vel_medida": vel_medida, "int_medida": int_medida, "velocidad": velocidad, "intensidad": intensidad,
            "corrimiento": int(corrimiento)}


CAPITULACION_DESFASE_MAX = 21   # días: cuánto antes de hoy puede quedar la capitulación del ciclo de referencia
CAPITULACION_N = 4              # capitulaciones candidatas (los peores días, una por episodio)
CAPITULACION_SEPARACION = 30    # días mínimos entre dos capitulaciones candidatas


def capitulaciones_ciclo(precio, ciclos, halving_ref=2020, n=CAPITULACION_N, separacion=CAPITULACION_SEPARACION):
    """Capitulaciones del mercado bajista del ciclo de referencia (de su ATH a su mínimo): sus peores días, uno por
    episodio. Devuelve [(fecha, retorno del día)] en orden cronológico."""
    ref = ciclos[ciclos["Halving"].dt.year == halving_ref].iloc[0]
    p = precio.asfreq("D").ffill().loc[ref["Máximo"]:ref["Mínimo"] + pd.Timedelta(days=1)]
    elegidos = []
    for f, v in p.pct_change().dropna().sort_values().items():
        if all(abs((f - e).days) > separacion for e, _ in elegidos):
            elegidos.append((f, float(v)))
            if len(elegidos) == n:
                break
    return sorted(elegidos)


def alinear_capitulacion(precio, ciclos, precio_hoy, momento, halving_ref=2020, capitulacion=None, desfase=None,
                         ventana=COMPARACION_VENTANA, umbral=COMPARACION_UMBRAL, horizonte=365):
    """v2 de la comparación: el ciclo de referencia desplazado en el tiempo para que una de sus capitulaciones quede
    `desfase` días antes de hoy (0 = hoy es el día de la capitulación), y reescalado para coincidir con el precio de
    ahora. Lo anterior a hoy muestra si su caída previa calza con la de este ciclo; lo posterior es el camino que
    seguiría BTC durante `horizonte` días si lo repitiera. Con `capitulacion` o `desfase` en None se elige lo que mejor
    calza: menor error entre los `ventana` días previos de log-precio, alineados en el último día. Es una analogía."""
    momento = pd.Timestamp(momento)
    hoy = momento.normalize()
    p = _serie_con_vivo(precio, precio_hoy, hoy)
    ref = ciclos[ciclos["Halving"].dt.year == halving_ref].iloc[0]
    ath_r = ref["Máximo"]
    a = np.log(p.iloc[-ventana:].values)
    a = a - a[-1]
    rmse_plano = np.sqrt(np.mean(a ** 2))

    def calce(t_eq):
        w = np.log(p.loc[t_eq - pd.Timedelta(days=ventana - 1):t_eq].values)
        w = w - w[-1]
        return float(np.sqrt(np.mean((w - a) ** 2))), float(np.corrcoef(w, a)[0, 1])

    def futuro_desde(t_eq):
        tramo = p.loc[t_eq:min(t_eq + pd.Timedelta(days=horizonte), p.index[-1])]
        return pd.Series(precio_hoy * tramo.values / tramo.iloc[0], index=hoy + (tramo.index - t_eq))

    filas = []
    for f_cap, r_cap in capitulaciones_ciclo(precio, ciclos, halving_ref):
        opciones = range(CAPITULACION_DESFASE_MAX + 1) if desfase is None else [int(desfase)]
        (rmse, corr), dd = min(((calce(f_cap + pd.Timedelta(days=x)), x) for x in opciones), key=lambda z: z[0][0])
        fut = futuro_desde(f_cap + pd.Timedelta(days=dd))
        filas.append({"Capitulación": f_cap, "Caída ese día": r_cap, "Desfase (días)": dd, "Correlación": corr,
                      "Ajuste vs. camino plano": 1 - rmse / rmse_plano, "Mínimo si sigue igual": fut.min(),
                      "Fecha del mínimo": fut.idxmin(), "Vs. ahora": fut.min() / precio_hoy - 1, "_rmse": rmse})
    cand = pd.DataFrame(filas)
    auto = capitulacion is None or not (cand["Capitulación"] == pd.Timestamp(capitulacion)).any()
    el = cand.loc[cand["_rmse"].idxmin()] if auto else cand[cand["Capitulación"] == pd.Timestamp(capitulacion)].iloc[0]
    f_cap, dd = el["Capitulación"], int(el["Desfase (días)"])
    t_eq = f_cap + pd.Timedelta(days=dd)        # el día del ciclo de referencia que equivale a hoy
    desplaz = hoy - t_eq
    escala = precio_hoy / p[t_eq]
    serie = p.loc[ath_r:min(t_eq + pd.Timedelta(days=horizonte), p.index[-1])] * escala
    serie.index = serie.index + desplaz
    futuro = serie.loc[hoy:]
    caidas = [(i0, i1, v0, v1) for i0, i1, v0, v1 in tramos_zigzag(futuro, umbral) if v1 / v0 - 1 <= -umbral]
    columnas = ["Empieza", "Termina", "Precio al empezar", "Precio al terminar", "Caída", "Días"]
    tramos = pd.DataFrame([{"Empieza": i0, "Termina": i1, "Precio al empezar": v0, "Precio al terminar": v1,
                            "Caída": v1 / v0 - 1, "Días": (i1 - i0).days} for i0, i1, v0, v1 in caidas], columns=columnas)
    marcas = [(f + desplaz, p[f] * escala, f, r) for f, r in zip(cand["Capitulación"], cand["Caída ese día"])]
    act = ciclos.iloc[-1]
    pa = p.loc[act["Máximo"]:]
    return {"etiqueta": str(ref["Mínimo"].year), "precio": p, "precio_hoy": float(precio_hoy), "momento": momento,
            "hoy": hoy, "ath": act["Máximo"], "min_actual": pa.min(), "f_min_actual": pa.idxmin(),
            "mejor": cand.loc[cand["_rmse"].idxmin(), ["Capitulación", "Desfase (días)", "Correlación"]].to_dict(),
            "capitulacion": f_cap, "caida_capitulacion": float(el["Caída ese día"]), "desfase": dd,
            "auto": auto, "correlacion": float(el["Correlación"]), "ajuste": float(el["Ajuste vs. camino plano"]),
            "t_eq": t_eq, "desplazamiento": desplaz, "escala": escala, "serie": serie, "pasado": serie.loc[:hoy],
            "futuro": futuro, "minimo": futuro.min(), "f_minimo": futuro.idxmin(), "caidas": caidas, "tramos": tramos,
            "candidatos": cand.drop(columns="_rmse"), "marcas": marcas, "ventana": ventana}


REBOTE_OBJETIVO = 56_500   # US$: hasta dónde rebota BTC en la v3 (el medio de 56-57k)
REBOTE_DIAS = 14           # días tras el fondo del ciclo de referencia en los que se busca su primer rebote
REBOTE_VUELTA_DIAS = 30    # días tras ese rebote en los que se busca la vuelta hacia abajo
REBOTE_UMBRAL = 0.10       # giro mínimo entre los puntos clave del camino (en el ciclo de referencia)
FONDO_DIAS = 10            # días tras cada capitulación en los que se busca su fondo (el cierre más bajo)
PISO_DIAS = 14             # días hacia atrás en los que se busca el piso actual (el precio más bajo)


def fondos_capitulacion(precio, ciclos, halving_ref=2020, dias=FONDO_DIAS):
    """Fondo de cada capitulación del ciclo de referencia: su cierre más bajo en los `dias` siguientes.
    Devuelve [(capitulación, retorno de ese día, fecha del fondo, precio del fondo)]."""
    p = precio.asfreq("D").ffill()
    fondos = []
    for f, r in capitulaciones_ciclo(precio, ciclos, halving_ref):
        tramo = p.loc[f:f + pd.Timedelta(days=dias)]
        fondos.append((f, r, tramo.idxmin(), float(tramo.min())))
    return fondos


def minimo_intradia(dias=PISO_DIAS, intervalo="1h"):
    """Precio más bajo de BTC en los últimos `dias` días, con el mínimo de cada vela de `intervalo` (no su cierre):
    (momento en UTC sin zona, precio). None si Yahoo no responde."""
    try:
        raw = yf.download("BTC-USD", period=f"{dias + 1}d", interval=intervalo, progress=False, auto_adjust=True)
        bajo = raw["Low"]
        if isinstance(bajo, pd.DataFrame):
            bajo = bajo.iloc[:, 0]
        bajo = bajo.dropna()
        if bajo.empty:
            return None
        idx = pd.DatetimeIndex(bajo.index)
        bajo.index = idx.tz_convert("UTC").tz_localize(None) if idx.tz is not None else idx
        bajo = bajo.loc[bajo.index[-1] - pd.Timedelta(days=dias):]
        return bajo.idxmin(), float(bajo.min())
    except Exception:
        return None


def rebote_desde_piso(precio, ciclos, precio_hoy, momento, piso, f_piso, objetivo=REBOTE_OBJETIVO, halving_ref=2020,
                      fondo=None, duracion=1.0, horizonte=365, umbral=COMPARACION_UMBRAL):
    """v3 de la comparación: supone que BTC ya tocó su piso (`piso`, en `f_piso`) en una capitulación y que desde ahí
    rebota hasta `objetivo`. Alinea con ese piso el fondo de una capitulación del ciclo de referencia (`fondo`, una
    fecha de fondos_capitulacion; None = el de la capitulación más fuerte) y escala sus variaciones en logaritmo para
    que su primer rebote (el máximo de los REBOTE_DIAS días siguientes) llegue justo a `objetivo`. Lo posterior es el
    camino que haría BTC durante `horizonte` días si repitiera lo que vino después de ese fondo; lo anterior, cómo se
    ve la caída que llevó a ese fondo. `duracion` estira el tiempo (0,5 = todo pasa en la mitad de días). Es una
    analogía, no un pronóstico."""
    if objetivo <= piso:
        raise ValueError("El rebote tiene que quedar sobre el piso.")
    momento = pd.Timestamp(momento)
    hoy = momento.normalize()
    p = _serie_con_vivo(precio, precio_hoy, hoy)
    ref = ciclos[ciclos["Halving"].dt.year == halving_ref].iloc[0]
    ath_r, etiqueta = ref["Máximo"], str(ref["Mínimo"].year)
    dia0 = pd.Timestamp(f_piso).normalize()     # el día del piso equivale al día del fondo de referencia

    def armar(f_cap, r_cap, f_fondo, p_fondo):
        ventana = p.loc[f_fondo:f_fondo + pd.Timedelta(days=REBOTE_DIAS)]
        f_top, p_top = ventana.idxmax(), float(ventana.max())
        k = np.log(objetivo / piso) / np.log(p_top / p_fondo)

        def al_actual(f):
            return dia0 + pd.Timedelta(days=(pd.Timestamp(f) - f_fondo).days * duracion).round("h")

        def precio_actual(v):
            return piso * (v / p_fondo) ** k

        def mapear(seg):
            dias = pd.to_timedelta(np.asarray((seg.index - f_fondo).days) * duracion, unit="D").round("h")
            return pd.Series(precio_actual(seg.values), index=dia0 + dias)

        fin = min(f_fondo + pd.Timedelta(days=horizonte / duracion), p.index[-1])
        futuro = mapear(p.loc[f_fondo:fin])
        tras = p.loc[f_top + pd.Timedelta(days=1):f_top + pd.Timedelta(days=REBOTE_VUELTA_DIAS)]
        debajo = futuro[futuro < piso]
        return {"capitulacion": f_cap, "caida_capitulacion": r_cap, "fondo": f_fondo, "p_fondo": p_fondo,
                "k": float(k), "f_top_ref": f_top, "rebote_ref": p_top / p_fondo - 1, "f_rebote": al_actual(f_top),
                "f_vuelta_ref": tras.idxmin() if len(tras) else None,
                "vuelta": precio_actual(tras.min()) if len(tras) else np.nan,
                "f_vuelta": al_actual(tras.idxmin()) if len(tras) else None,
                "rompe": debajo.index[0] if len(debajo) else None,
                "futuro": futuro, "minimo": futuro.min(), "f_minimo": futuro.idxmin(),
                "pasado": mapear(p.loc[ath_r:f_fondo]), "fin_ref": fin,
                "al_actual": al_actual, "precio_actual": precio_actual}

    fondos = fondos_capitulacion(precio, ciclos, halving_ref)
    lecturas = [armar(*f) for f in fondos]
    elegida = next((l for l in lecturas if fondo is not None and l["fondo"] == pd.Timestamp(fondo)),
                   min(lecturas, key=lambda l: l["caida_capitulacion"]))

    futuro = elegida["futuro"]
    caidas = [(i0, i1, v0, v1) for i0, i1, v0, v1 in tramos_zigzag(futuro, umbral) if v1 / v0 - 1 <= -umbral]
    columnas = ["Empieza", "Termina", "Precio al empezar", "Precio al terminar", "Caída", "Días"]
    tramos = pd.DataFrame([{"Empieza": i0, "Termina": i1, "Precio al empezar": v0, "Precio al terminar": v1,
                            "Caída": v1 / v0 - 1, "Días": (i1 - i0).days} for i0, i1, v0, v1 in caidas], columns=columnas)
    # Puntos clave: los giros de al menos REBOTE_UMBRAL del ciclo de referencia después de su fondo, llevados a hoy
    al_actual, precio_actual = elegida["al_actual"], elegida["precio_actual"]
    puntos = pd.DataFrame([{
        "Fecha": al_actual(b), "Precio": precio_actual(vb), "Movimiento": "Rebote" if vb > va else "Caída",
        "Cambio": (vb / va) ** elegida["k"] - 1, "Vs. piso": precio_actual(vb) / piso - 1,
        "Vs. ahora": precio_actual(vb) / precio_hoy - 1, f"Fecha en {etiqueta}": b, f"Precio en {etiqueta}": vb}
        for _, b, va, vb in tramos_zigzag(p.loc[elegida["fondo"]:elegida["fin_ref"]], REBOTE_UMBRAL)])
    candidatos = pd.DataFrame([{
        f"Fondo de {etiqueta}": l["fondo"], "Capitulación": l["capitulacion"], f"Primer rebote en {etiqueta}":
        l["rebote_ref"], "Escala": l["k"], "Vuelta abajo": l["vuelta"], "Rompe el piso": l["rompe"],
        "Mínimo 12 meses": l["minimo"], "Fecha del mínimo": l["f_minimo"], "Vs. piso": l["minimo"] / piso - 1}
        for l in lecturas])
    marca_cap = (al_actual(elegida["capitulacion"]), precio_actual(p[elegida["capitulacion"]]))
    act = ciclos.iloc[-1]
    pa = p.loc[act["Máximo"]:]
    sin_funciones = {k: v for k, v in elegida.items() if k not in ("al_actual", "precio_actual", "fin_ref")}
    return {**sin_funciones, "etiqueta": etiqueta, "precio": p, "precio_hoy": float(precio_hoy), "momento": momento,
            "hoy": hoy, "ath": act["Máximo"], "min_actual": pa.min(), "f_min_actual": pa.idxmin(), "piso": float(piso),
            "f_piso": pd.Timestamp(f_piso), "dia0": dia0, "objetivo": float(objetivo), "duracion": float(duracion),
            "caidas": caidas, "tramos": tramos, "puntos": puntos, "candidatos": candidatos, "marca_cap": marca_cap,
            "fondos": fondos}


# ==============================================================================
# 9. PROYECCIÓN A 12 MESES
# ==============================================================================
def preparar_escenarios(e_dr, prob27):
    esc = {k: dict(v) for k, v in ESCENARIOS.items()}
    base = esc["Base (FedWatch)"]
    base["DGS5"] = 0.02 * prob27
    base["ln_dxy"] = 0.002 * prob27
    base["exp_fed"] = e_dr / HORIZONTE_MESES
    return esc


def estado_cruce_proyectado(hist_btc, trayectoria):
    """Estado del cruce (1 = muerte) al cierre de cada mes de `trayectoria` (precios de fin de mes,
    el primero es el ancla), recalculando las SMA sobre el histórico diario + la trayectoria
    interpolada día a día (interpolación lineal en logaritmo)."""
    dias = pd.date_range(trayectoria.index[0] + pd.Timedelta(days=1), trayectoria.index[-1], freq="D")
    ln_tr = np.log(trayectoria)
    ln_dias = ln_tr.reindex(ln_tr.index.union(dias)).interpolate(method="time").loc[dias]
    serie = pd.concat([hist_btc.loc[:trayectoria.index[0]], np.exp(ln_dias)])
    _, _, estado = senal_cruces(serie)
    return estado.reindex(trayectoria.index)


def proyectar(m, d, ecm, etf, escenarios, fechas_futuras, max_iter=6):
    """Proyección ARDL-ECM por escenario. El cruce de la muerte es endógeno: depende del precio proyectado,
    así que se itera (punto fijo) hasta que el estado mensual proyectado deja de cambiar."""
    H = HORIZONTE_MESES
    n = len(m)
    pasos = np.arange(1, H + 1)
    idx = fechas_futuras[1:]
    claves_etf = {"Base (FedWatch)": "base", "Alcista (Pausa/Recortes)": "alto", "Bajista (Tasas Altas)": "bajo"}
    hist_btc = d["BTC"].loc[:m.index[-1]]
    proy, estados = {}, {}
    for nombre, sup in escenarios.items():
        exog_oos = pd.DataFrame({c: m[c].iloc[-1] + sup[c] * pasos for c in VARS_LARGO_PLAZO}, index=idx)
        estado = pd.Series(m["cruce_muerte"].iloc[-1], index=fechas_futuras)  # punto de partida: estado actual
        for _ in range(max_iter):
            futuros = {"d_ln_move": [sup["d_ln_move"]] * H,
                       "cm_L1": estado.iloc[:-1].values,
                       "bajista_cal": fase_bajista_calendario(idx).values}
            fixed_oos = pd.DataFrame({c: futuros[c] for c in ecm["controles"]}, index=idx)
            ln_pred = np.asarray(ecm["ardl"].predict(start=n, end=n + H - 1, exog_oos=exog_oos, fixed_oos=fixed_oos))
            if etf is not None and etf["usar"]:
                ln_pred = ln_pred + etf["ols"].params["flujo_bn_L1"] * etf[claves_etf[nombre]] * pasos
            serie = pd.Series(np.concatenate([[m["BTC"].iloc[-1]], np.exp(ln_pred)]), index=fechas_futuras)
            nuevo = estado_cruce_proyectado(hist_btc, serie)
            if nuevo.equals(estado):
                break
            estado = nuevo
        proy[nombre] = serie
        estados[nombre] = estado
    return proy, estados


# ==============================================================================
# 10. PANEL GRÁFICO
# ==============================================================================
def describir_estado(estado):
    """Texto con el primer cruce proyectado (si lo hay) y el estado final."""
    cambios = estado.diff().fillna(0)
    cambios = cambios[cambios != 0]
    fin = "cruce de la muerte" if estado.iloc[-1] == 1 else "cruce dorado"
    if len(cambios):
        tipo = "cruce dorado" if cambios.iloc[0] < 0 else "cruce de la muerte"
        return f"{tipo} en {cambios.index[0]:%m-%Y}; termina en {fin}"
    return f"sin cruces; sigue en {fin}"


def graficar(d, m, proy, sigma_acum, mk, etf, e_dr, ultimo_dia, mostrar, guardar=True, estados=None,
             historia=None, ciclos=None, fondo=None):
    fig, axes = plt.subplots(6, 1, figsize=(13, 25), gridspec_kw={"height_ratios": [2.2, 1.3, 1.6, 1, 1, 1]})
    ax1, ax_t, ax_c, ax2, ax3, ax4 = axes

    # Panel del ciclo de 4 años (escala log): BTC, ATH, SMA 200 semanas, halvings, mínimos y zona de fondo
    if historia is not None:
        hst = historia
        ax_c.semilogy(hst.index, hst["BTC"], color="#111827", lw=1, label="BTC diario")
        ax_c.semilogy(hst.index, hst["ATH"], color="#16a34a", lw=1.2, ls="--", label="ATH acumulado")
        ax_c.semilogy(hst.index, hst["SMA_200S"], color="#7c3aed", lw=1.8, label=f"SMA {SMA_SEMANAS} semanas")
        if ciclos is not None:
            for _, c in ciclos.iterrows():
                if c["Halving"] >= hst.index[0]:
                    ax_c.axvline(c["Halving"], color="#e8892b", ls=":", lw=1.3)
                    ax_c.annotate("Halving", (c["Halving"], hst["BTC"].min()), rotation=90, fontsize=8,
                                  xytext=(3, 5), textcoords="offset points", color="#e8892b")
                if pd.notna(c["BTC máximo"]):
                    ax_c.scatter([c["Máximo"]], [c["BTC máximo"]], marker="v", s=70, color="#16a34a", edgecolor="black", zorder=5)
                    ax_c.annotate(f"${c['BTC máximo']:,.0f}", (c["Máximo"], c["BTC máximo"]), xytext=(0, 8),
                                  textcoords="offset points", ha="center", fontsize=8)
                ax_c.scatter([c["Mínimo"]], [c["BTC mínimo"]], marker="^", s=70,
                             color="#dc2626" if c["Mínimo confirmado"] else "white", edgecolor="#dc2626", zorder=5)
                ax_c.annotate(f"${c['BTC mínimo']:,.0f}" + ("" if c["Mínimo confirmado"] else "?"), (c["Mínimo"], c["BTC mínimo"]),
                              xytext=(0, -16), textcoords="offset points", ha="center", fontsize=8)
        if fondo is not None:
            q1, _, q3 = fondo["zona"]
            ax_c.axhspan(q1, q3, xmin=0.85, color="#dc2626", alpha=0.15,
                         label=f"Zona central de fondo \\${q1:,.0f}–\\${q3:,.0f}")
        ax_c.set_title("Ciclo de 4 años: halvings, ATH de cada ciclo (▼), mínimos (▲, hueco = sin confirmar) y SMA 200 semanas")
        ax_c.set_ylabel("USD (escala log)")
        ax_c.grid(True, alpha=0.3, which="both")
        ax_c.legend(loc="upper left")
    else:
        ax_c.set_visible(False)

    hist = m["BTC"].iloc[-24:]
    ax1.plot(hist.index, hist.values, label="BTC real (cierre mensual)", color="#111827", lw=2.5)
    ax1.scatter([ultimo_dia], [d["BTC"].iloc[-1]], color="#111827", zorder=5, s=30,
                label=f"Último cierre diario: ${d['BTC'].iloc[-1]:,.0f}")
    for nombre, serie in proy.items():
        ax1.plot(serie.index, serie.values, label=f"{nombre}: ${serie.iloc[-1]:,.0f}", color=COLORES[nombre], ls="--", lw=2)
        if estados is not None:
            cambios = estados[nombre].diff().fillna(0)
            for f, c in cambios[cambios != 0].items():
                ax1.scatter([f], [serie[f]], marker="^" if c < 0 else "v", s=90, color=COLORES[nombre],
                            edgecolor="black", zorder=6)
    if estados is not None:
        ax1.scatter([], [], marker="^", color="white", edgecolor="black", label="Cruce dorado proyectado")
        ax1.scatter([], [], marker="v", color="white", edgecolor="black", label="Cruce de la muerte proyectado")
    base = proy["Base (FedWatch)"]
    ax1.fill_between(base.index, base * np.exp(-sigma_acum.values), base * np.exp(sigma_acum.values),
                     color="#2563eb", alpha=0.12, label="Banda GARCH + eventos (±1σ)")
    ax1.axvline(m.index[-1], color="gray", ls=":", alpha=0.8)
    ax1.set_title(f"BTC: ARDL-ECM en niveles | Ancla ${m['BTC'].iloc[-1]:,.0f} ({m.index[-1]:%b %Y}) | "
                  f"10Y {m['DGS10'].iloc[-1]:.2f}% | E[Δr] {e_dr:+.2f} pp")
    ax1.set_ylabel("Precio BTC (USD)")
    ax1.grid(True, alpha=0.3)
    ax1.legend(loc="upper left")

    # Panel técnico: BTC diario con SMA corta y larga, régimen sombreado y cruces marcados
    t = d[["BTC", "SMA_C", "SMA_L", "cruce_muerte"]].iloc[-730:]
    ax_t.plot(t.index, t["BTC"], color="#111827", lw=1, label="BTC diario")
    ax_t.plot(t.index, t["SMA_C"], color="#e8892b", lw=1.8, label=f"SMA{SMA_CORTA}")
    ax_t.plot(t.index, t["SMA_L"], color="#2563eb", lw=1.8, label=f"SMA{SMA_LARGA}")
    ax_t.fill_between(t.index, t["BTC"].min() * 0.95, t["BTC"].max() * 1.05, where=t["cruce_muerte"] == 1,
                      color="#dc2626", alpha=0.08, label="Régimen cruce de la muerte")
    cambios = t["cruce_muerte"].diff()
    for f, c in cambios[cambios.abs() > 0].items():
        ax_t.scatter([f], [t["SMA_L"][f]], marker="v" if c > 0 else "^", s=110,
                     color="#dc2626" if c > 0 else "#16a34a", edgecolor="black", zorder=5)
        ax_t.annotate(f"{'Muerte' if c > 0 else 'Dorado'}\n{f:%d-%m-%Y}", (f, t["SMA_L"][f]),
                      textcoords="offset points", xytext=(0, -34 if c > 0 else 14), ha="center", fontsize=8)
    ax_t.set_ylim(t["BTC"].min() * 0.95, t["BTC"].max() * 1.05)
    ax_t.set_title(f"Cruce de la muerte / dorado: SMA{SMA_CORTA} vs. SMA{SMA_LARGA} (últimos 2 años)")
    ax_t.set_ylabel("USD")
    ax_t.grid(True, alpha=0.3)
    ax_t.legend(loc="upper left")

    corr = m["ret_btc"].rolling(12).corr(m["d10y"])
    ax2.plot(corr.index, corr, color="#7c3aed", lw=1.8)
    ax2.axhline(0, color="black", lw=1, ls="--")
    ax2.fill_between(corr.index, corr, 0, where=(corr >= 0), color="#16a34a", alpha=0.2, label="Cobertura fiscal (+)")
    ax2.fill_between(corr.index, corr, 0, where=(corr < 0), color="#dc2626", alpha=0.2, label="Tasa libre de riesgo (-)")
    ax2.set_title("Correlación móvil 12 meses: retorno BTC vs. cambio en bono 10Y")
    ax2.set_ylabel("Correlación")
    ax2.grid(True, alpha=0.3)
    ax2.legend(loc="upper left")

    ax3.plot(mk["prob_pos"].index, mk["prob_pos"].values, color="#d97706", lw=1.2)
    ax3.fill_between(mk["prob_pos"].index, mk["prob_pos"].values, 0, color="#d97706", alpha=0.2)
    ax3.set_title(f"Markov-Switching mensual: probabilidad del régimen 'Cobertura fiscal' "
                  f"(β10Y = {mk['betas'][mk['i_pos']]:+.2f} vs. {mk['betas'][mk['i_neg']]:+.2f})")
    ax3.set_ylabel("Probabilidad")
    ax3.set_ylim(-0.05, 1.05)
    ax3.grid(True, alpha=0.3)

    if etf is not None:
        fm = etf["mensual"]
        ax4.bar(fm.index, fm.where(fm >= 0, 0), width=20, color="#2563eb", label="Entradas netas")
        ax4.bar(fm.index, fm.where(fm < 0, 0), width=20, color="#e8892b", label="Salidas netas")
        ax4.axhline(0, color="black", lw=1)
        ax4.legend(loc="upper left")
    ax4.set_title("Flujos netos mensuales de ETF de BTC al contado (Farside)")
    ax4.set_ylabel("USD miles de millones")
    ax4.grid(True, alpha=0.3)

    fig.tight_layout()
    if guardar:
        SALIDAS_DIR.mkdir(exist_ok=True)
        ruta = SALIDAS_DIR / "modelo_btc_macro.png"
        fig.savefig(ruta, dpi=150)
        print(f"\nGráfico guardado en {ruta}")
    if mostrar and matplotlib.get_backend().lower() != "agg":
        plt.show()
    return fig


# ==============================================================================
# 11. SEGUIMIENTO: ¿SE VA CUMPLIENDO LA PROYECCIÓN?
# ==============================================================================
def clave_base(proy):
    """Nombre del escenario base en un diccionario de trayectorias (su rótulo cambia según el origen)."""
    return next(k for k in proy if k.startswith("Base"))


def a_diario(serie):
    """Trayectoria mensual -> diaria, interpolando en logaritmo (crecimiento constante dentro de cada mes)."""
    dias = pd.date_range(serie.index[0], serie.index[-1], freq="D")
    ln = np.log(serie.astype(float))
    return np.exp(ln.reindex(ln.index.union(dias)).interpolate(method="time").loc[dias])


def sigma_diaria(sigma):
    """Desviación acumulada mensual -> diaria, interpolando la varianza (crece lineal con los días)."""
    dias = pd.date_range(sigma.index[0], sigma.index[-1], freq="D")
    var = (sigma.astype(float) ** 2)
    return np.sqrt(var.reindex(var.index.union(dias)).interpolate(method="time").loc[dias])


def proyectar_macro_real(m_hasta, m, d, ecm, etf, fm, max_iter=6):
    """Proyección desde el último mes de `m_hasta` con la macro que realmente ocurrió en los meses ya observados.
    Separa el error del modelo del error de los supuestos de cada escenario."""
    ancla = m_hasta.index[-1]
    reales = m.loc[m.index > ancla].iloc[:HORIZONTE_MESES]
    H = len(reales)
    if H == 0:
        return None
    n = len(m_hasta)
    fechas = pd.DatetimeIndex([ancla]).append(reales.index)
    hist_btc = d["BTC"].loc[:ancla]
    estado = pd.Series(m_hasta["cruce_muerte"].iloc[-1], index=fechas)
    for _ in range(max_iter):
        futuros = {"d_ln_move": reales["d_ln_move"].values, "cm_L1": estado.iloc[:-1].values,
                   "bajista_cal": fase_bajista_calendario(reales.index).values}
        fixed_oos = pd.DataFrame({c: futuros[c] for c in ecm["controles"]}, index=reales.index)
        ln_pred = np.asarray(ecm["ardl"].predict(start=n, end=n + H - 1, exog_oos=reales[VARS_LARGO_PLAZO],
                                                 fixed_oos=fixed_oos))
        if etf is not None and etf["usar"] and fm is not None:
            flujo_l1 = fm.shift(1).reindex(reales.index).fillna(etf["base"]).values
            ln_pred = ln_pred + etf["ols"].params["flujo_bn_L1"] * np.cumsum(flujo_l1)
        serie = pd.Series(np.concatenate([[m_hasta["BTC"].iloc[-1]], np.exp(ln_pred)]), index=fechas)
        nuevo = estado_cruce_proyectado(hist_btc, serie)
        if nuevo.equals(estado):
            break
        estado = nuevo
    return serie


def backtest(m, d, flujos, fechas_ipc, n_anclas=SEGUIMIENTO_ANCLAS):
    """Proyecciones que el modelo habría hecho al cierre de cada uno de los últimos `n_anclas` meses, re-estimando
    el ECM, el modelo de ETF y el GARCH solo con los datos disponibles entonces. No hay FedWatch histórico, así que
    el escenario base supone la macro sin cambios (tasas, curva y dólar estables; M2 con su tendencia)."""
    esc = preparar_escenarios(0.0, 0.0)
    fm = None if flujos is None else flujos.resample("ME").sum() / 1000
    salida = {}
    for ancla in m.index[-(n_anclas + 1):-1]:
        mh, dh = m.loc[:ancla], d.loc[:ancla]
        try:
            ecm = estimar_ecm(mh)
            etf = modelo_etf(None if flujos is None else flujos[flujos.index <= ancla], ecm, ancla)
            fechas = pd.date_range(start=ancla, periods=HORIZONTE_MESES + 1, freq="ME")
            proy, estados = proyectar(mh, dh, ecm, etf, esc, fechas)
            gm = modelo_garch(dh, fechas_ipc[fechas_ipc <= ancla])
            sigma, _ = bandas_garch(gm, fechas, estados["Base (FedWatch)"])
            real = proyectar_macro_real(mh, m, d, ecm, etf, fm)
        except Exception as e:
            print(f"  Aviso: el backtest con ancla {ancla:%m-%Y} falló ({e}).")
            continue
        renombrar = {"Base (FedWatch)": "Base (macro sin cambios)"}
        salida[ancla] = {"proy": {renombrar.get(k, k): v for k, v in proy.items()},
                         "estados": {renombrar.get(k, k): v for k, v in estados.items()},
                         "sigma": sigma, "macro_real": real}
    return salida


def precision_backtest(bt, m):
    """Error de cada proyección del backtest frente al cierre mensual real, por mes de inicio (ancla) y horizonte."""
    filas = []
    for ancla, r in bt.items():
        base = r["proy"][clave_base(r["proy"])]
        p0 = base.iloc[0]
        for h, (f, v) in enumerate(base.iloc[1:].items(), start=1):
            if f not in m.index:          # ese mes aún no cerró
                break
            real = m.at[f, "BTC"]
            s = r["sigma"].loc[f]
            cercano = min(r["proy"], key=lambda k: abs(np.log(real / r["proy"][k].loc[f])))
            mr = r["macro_real"]
            filas.append({"Ancla": ancla, "Horizonte": h, "Fecha": f, "Real": real, "Base": v,
                          "Error": real / v - 1, "z": np.log(real / v) / s,
                          "Dentro ±1σ": abs(np.log(real / v)) <= s,
                          "Dirección": np.sign(real - p0) == np.sign(v - p0),
                          "Escenario más cercano": cercano.split(" ")[0],
                          "Error macro real": real / mr.loc[f] - 1 if mr is not None and f in mr.index else np.nan})
    return pd.DataFrame(filas)


def resumen_precision(prec, horizontes=(1, 3, 6, 12)):
    """Precisión del backtest por horizonte: error típico, aciertos de la banda ±1σ y de la dirección."""
    filas = []
    for h in horizontes:
        p = prec[prec["Horizonte"] == h] if len(prec) else prec
        if p.empty:
            continue
        filas.append({"Horizonte": f"{h} {'mes' if h == 1 else 'meses'}", "Casos": len(p),
                      "Error típico": p["Error"].abs().median(),
                      "Dentro de ±1σ": p["Dentro ±1σ"].mean(),
                      "Dirección acertada": p["Dirección"].mean(),
                      "Error típico con la macro real": p["Error macro real"].abs().median(),
                      "Escenario más cercano (más frecuente)": p["Escenario más cercano"].mode().iat[0]})
    return pd.DataFrame(filas)


def evaluar_seguimiento(proy, sigma, btc, ultimo_dia):
    """Compara una proyección (trayectorias mensuales desde el ancla) con el precio real día a día."""
    kb = clave_base(proy)
    base = proy[kb]
    ancla, fin = base.index[0], base.index[-1]
    corte = min(ultimo_dia, fin)
    real = btc.loc[ancla:corte].dropna()
    if corte <= ancla or len(real) < 2:
        return None
    f, p = real.index[-1], real.iloc[-1]
    b = a_diario(base).loc[f]
    s = sigma_diaria(sigma).loc[f]
    err = np.log(p / b)
    distancias = {k: np.log(p / a_diario(v).loc[f]) for k, v in proy.items()}
    cercano = min(distancias, key=lambda k: abs(distancias[k]))
    meses = [x for x in base.index[1:] if x <= ultimo_dia]
    dentro_meses = int(sum(abs(np.log(btc.asof(x) / base[x])) <= sigma[x] for x in meses))
    return {"fecha": f, "real": p, "base": b, "error": p / b - 1, "z": err / s if s > 0 else np.nan,
            "dentro": abs(err) <= s, "cercano": cercano, "dist_cercano": np.exp(distancias[cercano]) - 1,
            "dias": (f - ancla).days, "meses_cerrados": len(meses), "meses_dentro": dentro_meses,
            "terminada": ultimo_dia >= fin}


def _filas_proyeccion(fecha_calculo, proy, sigma, fedwatch, prob27, fecha_fedwatch):
    """Trayectorias de una proyección como filas de CSV (una por escenario y mes)."""
    return [{"fecha_calculo": f"{fecha_calculo:%Y-%m-%d}", "ancla": f"{s.index[0]:%Y-%m-%d}", "escenario": k,
             "fecha": f"{f:%Y-%m-%d}", "precio": round(float(v), 2), "sigma": round(float(sigma.loc[f]), 5),
             "fedwatch": fedwatch, "fecha_fedwatch": f"{fecha_fedwatch:%Y-%m-%d}", "prob_alzas_2027": prob27}
            for k, s in proy.items() for f, v in s.items()]


def _proyeccion_desde_filas(r):
    """Filas de CSV de UNA proyección -> (trayectorias por escenario en orden fijo, sigma del escenario base)."""
    proy = {k: g.set_index("fecha")["precio"].sort_index() for k, g in r.groupby("escenario", sort=False)}
    orden = [k for k in ESCENARIOS if k in proy] + [k for k in proy if k not in ESCENARIOS]
    sigma = r[r["escenario"] == orden[0]].set_index("fecha")["sigma"].sort_index()
    return {k: proy[k] for k in orden}, sigma


def guardar_registro(fecha_calculo, proy, sigma, fedwatch, prob27, fecha_fedwatch):
    """Guarda la proyección del día en datos/seguimiento/proyecciones.csv (una por día: la última reemplaza a las
    anteriores del mismo día). Así se puede seguir después si cada proyección se cumplió."""
    filas = _filas_proyeccion(fecha_calculo, proy, sigma, fedwatch, prob27, fecha_fedwatch)
    nuevo = pd.DataFrame(filas)
    REGISTRO_CSV.parent.mkdir(parents=True, exist_ok=True)
    if REGISTRO_CSV.exists():
        viejo = pd.read_csv(REGISTRO_CSV, dtype=str)
        nuevo = pd.concat([viejo[viejo["fecha_calculo"] != filas[0]["fecha_calculo"]], nuevo.astype(str)])
    nuevo.sort_values(["fecha_calculo", "escenario", "fecha"]).to_csv(REGISTRO_CSV, index=False)


def leer_registro():
    if not REGISTRO_CSV.exists():
        return None
    r = pd.read_csv(REGISTRO_CSV, parse_dates=["fecha_calculo", "ancla", "fecha"])
    return r if len(r) else None


def proyeccion_registrada(registro, ancla):
    """La primera proyección guardada con ese ancla (la que se vio entonces): trayectorias, sigma y fecha."""
    if registro is None:
        return None
    r = registro[registro["ancla"] == ancla]
    if r.empty:
        return None
    primera = r["fecha_calculo"].min()
    proy, sigma = _proyeccion_desde_filas(r[r["fecha_calculo"] == primera])
    return proy, sigma, primera


def fijar_proyeccion(fecha_calculo, proy, sigma, fedwatch, prob27, fecha_fedwatch):
    """Fija una proyección para seguirla durante sus 12 meses (datos/seguimiento/proyeccion_fijada.csv). No cambia
    cuando cierra un mes ni cuando se mueven los controles: solo se reemplaza al fijar otra."""
    FIJADA_CSV.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(_filas_proyeccion(fecha_calculo, proy, sigma, fedwatch, prob27, fecha_fedwatch)).to_csv(
        FIJADA_CSV, index=False)


def leer_fijada():
    """La proyección fijada: trayectorias, sigma, fecha en que se fijó y probabilidades FedWatch usadas."""
    if not FIJADA_CSV.exists():
        return None
    r = pd.read_csv(FIJADA_CSV, parse_dates=["fecha_calculo", "ancla", "fecha"])
    if r.empty:
        return None
    proy, sigma = _proyeccion_desde_filas(r)
    return {"proy": proy, "sigma": sigma, "fecha_calculo": r["fecha_calculo"].iat[0], "ancla": r["ancla"].iat[0],
            "fedwatch": r["fedwatch"].iat[0]}


def seguimiento_diario(proy, sigma, btc, ultimo_dia):
    """Precio real de cada día desde el ancla frente a cada trayectoria (interpolada día a día) y la banda ±1σ
    del escenario base. Crece un día con cada día nuevo de datos, hasta el final de la proyección."""
    kb = clave_base(proy)
    base = proy[kb]
    ancla, fin = base.index[0], base.index[-1]
    real = btc.loc[ancla + pd.Timedelta(days=1):min(ultimo_dia, fin)].dropna()
    if real.empty:
        return None
    t = pd.DataFrame({"BTC real": real})
    for k, s in proy.items():
        t[k] = a_diario(s).reindex(real.index)
    sd = sigma_diaria(sigma.reindex(base.index)).reindex(real.index)
    err = np.log(real / t[kb])
    t["Banda inferior"] = t[kb] * np.exp(-sd)
    t["Banda superior"] = t[kb] * np.exp(sd)
    t["Real vs. Base"] = real / t[kb] - 1
    t["Desvío (σ)"] = err / sd
    t["Dentro ±1σ"] = err.abs() <= sd
    dist = pd.DataFrame({k: np.log(real / t[k]).abs() for k in proy})
    t["Escenario más cercano"] = dist.idxmin(axis=1).str.split(" ").str[0]
    return t.rename_axis("Fecha")


def imprimir_seguimiento(prec):
    seccion(f"SEGUIMIENTO · BACKTEST DE LOS ÚLTIMOS {SEGUIMIENTO_ANCLAS} MESES (re-estimando con los datos de cada mes)")
    r = resumen_precision(prec)
    if r.empty:
        print("Sin meses suficientes para evaluar.")
        return
    v = r.copy()
    for c in ("Error típico", "Dentro de ±1σ", "Dirección acertada", "Error típico con la macro real"):
        v[c] = v[c].map(lambda x: "n/d" if pd.isna(x) else f"{x:.0%}")
    print(v.to_string(index=False))
    print("Con una banda ±1σ bien calibrada, cerca del 68 % de los cierres caería dentro. El escenario base del backtest "
          "supone la macro sin cambios; 'con la macro real' usa la macro que efectivamente ocurrió.")


# ==============================================================================
# 12. PROGRAMA PRINCIPAL
# ==============================================================================
def main():
    args = parse_args()
    hoy = pd.Timestamp.now(tz="UTC").tz_localize(None).normalize()
    prob27 = args.prob_alzas_2027 / 100 if args.prob_alzas_2027 is not None else PROB_ALZAS_ADICIONALES_2027

    probs, e_dr, fecha_fw, proxima, avisos = preparar_fedwatch(args, hoy)
    seccion("FEDWATCH")
    print(f"Probabilidades del {fecha_fw:%d-%m-%Y}: " + ", ".join(f"{dr * 100:+.0f} pb: {p:.0%}" for dr, p in probs.items()))
    print(f"Tasa esperada ponderada E[Δr] = Σ P_k·Δr_k = {e_dr:+.4f} pp")
    for a in avisos:
        print(f"AVISO: {a}")

    d, m, fechas_ipc, flujos, ultimo_dia, historia = construir_datos(hoy)
    seccion("DATOS")
    print(f"Último día completo: {ultimo_dia:%d-%m-%Y} | último mes completo: {m.index[-1]:%m-%Y} ({len(m)} meses) | "
          f"{len(fechas_ipc)} publicaciones de IPC")
    print(f"BTC: ${d['BTC'].iloc[-1]:,.0f} | 5Y {d['DGS5'].iloc[-1]:.2f}% | 10Y {d['DGS10'].iloc[-1]:.2f}% | "
          f"Fed (techo) {d['DFEDTARU'].iloc[-1]:.2f}% | MOVE {d['MOVE'].iloc[-1]:.1f}")

    seccion("MÓDULO 1 · CORRELACIÓN CON BTC POR HORIZONTE (2020-hoy)")
    print(tabla_correlaciones(d, m).map(lambda x: "n/d" if pd.isna(x) else f"{x:+.1%}").to_string())
    print("\nCiclos de la Fed desde 2020 (tasa objetivo, techo del rango):")
    ciclos = tabla_ciclos_fed(d, ultimo_dia)
    vista = ciclos.copy()
    vista["Retorno BTC"] = vista["Retorno BTC"].map(pct)
    vista["Δ M2"] = vista["Δ M2"].map(pct)
    print(vista.to_string(index=False))
    SALIDAS_DIR.mkdir(exist_ok=True)
    ciclos.to_csv(SALIDAS_DIR / "ciclos_fed.csv", index=False)

    ecm = estimar_ecm(m)
    imprimir_ecm(ecm, m)

    etf = modelo_etf(flujos, ecm, ultimo_dia)
    imprimir_etf(etf)

    mk = modelo_markov(m)
    imprimir_markov(mk)

    fechas_futuras = pd.date_range(start=m.index[-1], periods=HORIZONTE_MESES + 1, freq="ME")
    gm = modelo_garch(d, fechas_ipc)
    es = estudio_eventos(d, ultimo_dia)
    cz = estudio_cruces(historia, m, ultimo_dia)

    escenarios = preparar_escenarios(e_dr, prob27)
    proy, estados = proyectar(m, d, ecm, etf, escenarios, fechas_futuras)
    sigma_acum, vol_mes1 = bandas_garch(gm, fechas_futuras, estados["Base (FedWatch)"])

    imprimir_garch(gm, vol_mes1)
    imprimir_eventos(es, probs, e_dr, proxima)
    imprimir_cruces(cz, ecm, gm, ultimo_dia)
    imprimir_ciclos(cz)
    ecm_alt = estimar_ecm(m, CONTROLES_ECM_ALT)
    proy_alt, _ = proyectar(m, d, ecm_alt, etf, escenarios, fechas_futuras)
    comp = comparar_ecm(ecm, ecm_alt, proy, proy_alt)
    imprimir_comparacion_ecm(comp)
    comp.to_csv(SALIDAS_DIR / "ecm_sensibilidad_ciclo.csv", index=False)

    fz = estimar_fondo(historia, cz["ciclos"], ultimo_dia, proy, sigma_acum)
    imprimir_fondo(fz)
    vista_fondo(fz).to_csv(SALIDAS_DIR / "fondo_ciclo.csv", index=False)

    an = estudio_analogos(historia, cz["ciclos"], ultimo_dia)
    imprimir_analogos(an)
    pd.concat([an["estado"].assign(Método="Estado del mercado"),
               an["trayectoria"].assign(Método=f"Forma de los últimos {an['ventana']} días"),
               an["relojes"].rename(columns={"Fecha equivalente": "Fecha"}).assign(Método=an["relojes"]["Reloj"])],
              ignore_index=True).to_csv(SALIDAS_DIR / "analogos.csv", index=False)
    graficar_analogos(an)

    seccion("PROYECCIÓN BTC A 12 MESES (ARDL-ECM en niveles, cruce de la muerte endógeno)")
    ancla = m["BTC"].iloc[-1]
    print(f"Ancla: cierre de {m.index[-1]:%m-%Y} = ${ancla:,.0f}")
    for nombre, serie in proy.items():
        print(f"{nombre:<26} ${serie.iloc[-1]:>12,.0f}  ({serie.iloc[-1] / ancla - 1:+.1%})   "
              f"banda ±1σ: ${serie.iloc[-1] * np.exp(-sigma_acum.iloc[-1]):,.0f} - ${serie.iloc[-1] * np.exp(sigma_acum.iloc[-1]):,.0f}"
              f"   | {describir_estado(estados[nombre])}")
    ciclos_cz = cz["tabla"].copy()
    ciclos_cz.to_csv(SALIDAS_DIR / "cruces_sma.csv", index=False)

    prec = precision_backtest(backtest(m, d, flujos, fechas_ipc), m)
    imprimir_seguimiento(prec)
    prec.to_csv(SALIDAS_DIR / "seguimiento_backtest.csv", index=False)

    resumen = {
        "fecha_corrida": f"{hoy:%Y-%m-%d}",
        "ultimo_dia": f"{ultimo_dia:%Y-%m-%d}",
        "btc_ultimo": float(d["BTC"].iloc[-1]),
        "ancla_mes": f"{m.index[-1]:%Y-%m}",
        "ancla_precio": float(ancla),
        "fedwatch": {"fecha": f"{fecha_fw:%Y-%m-%d}", "e_dr_pp": e_dr, "probs": {f"{k * 100:+.0f}pb": v for k, v in probs.items()}},
        "ecm": {"alpha": float(ecm["alpha"]), "p_alpha": float(ecm["uecm"].pvalues["ln_btc.L1"]),
                "bounds_F": ecm["bounds_F"],
                "largo_plazo": ecm["lp"].round(4).to_dict(orient="index"),
                "brecha": float(np.exp(ecm["brecha"].iloc[-1]) - 1)},
        "etf": None if etf is None else {"b": float(etf["ols"].params["flujo_bn"]), "c": float(etf["ols"].params["flujo_bn_L1"]),
                                          "p_conjunto": etf["p_conjunto"], "usado": bool(etf["usar"])},
        "markov": {"beta_neg": float(mk["betas"][mk["i_neg"]]), "beta_pos": float(mk["betas"][mk["i_pos"]]),
                   "duraciones_semanas": [float(x) for x in mk["duraciones"]], "prob_fiscal_actual": float(mk["prob_pos"].iloc[-1])},
        "garch": {"vol_mes1": float(vol_mes1), "mult_fomc": float(gm["mult"]["fomc"]), "mult_ipc": float(gm["mult"]["ipc"])},
        "eventos": {"beta_sorpresa": float(es["sorpresa"].params["sorpresa"]), "p_sorpresa": float(es["sorpresa"].pvalues["sorpresa"]),
                    "beta_anticipacion": float(es["anticipacion"].params["anticipacion"]),
                    "p_anticipacion": float(es["anticipacion"].pvalues["anticipacion"]), "n": int(len(es["eventos"]))},
        "cruce": {"estado": cz["actual"]["estado"],
                  "desde": f"{cz['actual']['desde']:%Y-%m-%d}" if cz["actual"]["desde"] is not None else None,
                  "distancia_sma": float(cz["actual"]["distancia"]),
                  "beta_ecm": float(ecm["uecm"].params["cm_L1"]), "p_ecm": float(ecm["uecm"].pvalues["cm_L1"]),
                  "beta_garch": float(gm["res"].params["cruce_muerte"]), "p_garch": float(gm["res"].pvalues["cruce_muerte"]),
                  "proyectado": {k: describir_estado(v) for k, v in estados.items()}},
        "ciclo": {"fase": cz["actual"]["fase_ciclo"], "mes_desde_halving": float(cz["actual"]["mes_ciclo"]),
                  "ath": float(fz["ath"]), "fecha_ath": f"{fz['f_ath']:%Y-%m-%d}",
                  "beta_bajista_cal": float(ecm["uecm"].params["bajista_cal"]),
                  "p_bajista_cal": float(ecm["uecm"].pvalues["bajista_cal"])},
        "fondo": {"minimo_actual": float(fz["minimo_actual"]), "fecha_minimo_actual": f"{fz['f_minimo_actual']:%Y-%m-%d}",
                  "zona_q1": float(fz["zona"][0]), "zona_mediana": float(fz["zona"][1]), "zona_q3": float(fz["zona"][2]),
                  "ventana": [f"{fz['ventana'][0]:%Y-%m}", f"{fz['ventana'][1]:%Y-%m}"],
                  "sma_200_semanas": float(fz["sma_200s"])},
        "proyeccion": {k: float(v.iloc[-1]) for k, v in proy.items()},
        "ecm_sin_ciclo": {"alpha": float(ecm_alt["alpha"]), "bounds_F": ecm_alt["bounds_F"],
                          "proyeccion": {k: float(v.iloc[-1]) for k, v in proy_alt.items()}},
        "analogos": {
            "estado": [{"fecha": f"{r['Fecha']:%Y-%m-%d}", "distancia": float(r["Distancia"]),
                        "ret_180d": float(r["180 días"]), "ret_365d": float(r["365 días"])} for _, r in an["estado"].iterrows()],
            "trayectoria": [{"fecha": f"{r['Fecha']:%Y-%m-%d}", "ajuste": float(r["Ajuste vs. camino plano"]),
                             "correlacion": float(r["Correlación"]), "ret_180d": float(r["180 días"]),
                             "ret_365d": float(r["365 días"])} for _, r in an["trayectoria"].iterrows()],
            "resumen": {r["Método"]: {"mediana_365d": float(r["Mediana 365 días"]),
                                      "al_alza_365d": float(r["% al alza a 365 días"]),
                                      "mediana_caida_max_180d": float(r["Mediana caída máx. 180d"])}
                        for _, r in an["resumen"].iterrows()},
        },
        "banda_sigma_12m": float(sigma_acum.iloc[-1]),
    }
    with open(SALIDAS_DIR / "resumen.json", "w", encoding="utf-8") as f:
        json.dump(resumen, f, ensure_ascii=False, indent=2)
    print(f"Resumen guardado en {SALIDAS_DIR / 'resumen.json'}")

    graficar(d, m, proy, sigma_acum, mk, etf, e_dr, ultimo_dia, mostrar=not args.sin_mostrar, estados=estados,
             historia=historia, ciclos=cz["ciclos"], fondo=fz)


if __name__ == "__main__":
    main()
