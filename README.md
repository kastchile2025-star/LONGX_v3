# LongX — Modelo econométrico BTC vs. Fed, Tesoro y liquidez

**Rol:** econometrista financiero y analista cuantitativo (Quant) especializado en activos digitales y macroeconomía de EE. UU.

**Objetivo:** hacer un análisis integral y construir un modelo econométrico en vivo en Python para estudiar y proyectar el precio de Bitcoin (BTC) en función de:

- la política monetaria de la Reserva Federal (Fed),
- la curva de bonos del Tesoro de EE. UU.,
- la liquidez global.

El trabajo se organiza en los 6 módulos siguientes.

---

## 1. Relación macroeconómica, correlación (%) y elasticidad

- Analizar la relación estructural entre BTC y las subidas y bajadas de tasas de la Fed.
- Distinguir la correlación lineal de corto plazo (diaria/mensual) de la correlación en ciclos de mediano y largo plazo, y explicar el papel de las expectativas ya descontadas frente a las sorpresas monetarias.
- Determinar y justificar si BTC es elástico o inelástico frente a los movimientos de tasas y liquidez, incluido el efecto amplificador de los ETF al contado.
- Presentar una tabla histórica con la respuesta de BTC en los principales ciclos de la Fed desde 2020 hasta hoy.

## 2. Curva de bonos del Tesoro (5 años y 10 años)

- Incorporar los rendimientos de los bonos de EE. UU. a 5 años (5Y) y 10 años (10Y).
- Explicar los dos regímenes de correlación entre BTC y el bono a 10 años:
  1. **Régimen de tasa libre de riesgo / liquidez:** correlación negativa o freno estructural.
  2. **Régimen de riesgo fiscal / cobertura frente a deuda soberana:** correlación positiva.
- Para evitar multicolinealidad, descomponer la curva en:
  - **nivel** de mediano plazo: 5Y,
  - **pendiente / prima por plazo:** spread 10Y − 5Y,
  - y usar la volatilidad de bonos (**índice MOVE**) como variable de control.

## 3. Expectativas del mercado (CME FedWatch Tool)

- Presentar el cuadro actualizado de probabilidades implícitas del CME FedWatch Tool para las próximas reuniones del FOMC (probabilidad de −25 pb, 0 pb, +25 pb, +50 pb).
- Integrar esas probabilidades en el modelo mediante la tasa esperada ponderada por probabilidad:

  $$E[\Delta r_t] = \sum_k P_{k,t}\,\Delta r_k$$

  separando el **efecto anticipación** del **efecto sorpresa** del día del anuncio.

## 4. Arquitectura de 3 modelos econométricos complementarios

Formular matemáticamente cada modelo y explicar para qué sirve:

1. **ARDL-ECM (log-lineal):** elasticidades de largo plazo, efectos rezagados (lags) y velocidad de convergencia al equilibrio. Variables: BTC, bono 5Y, spread 10Y−5Y, liquidez M2, DXY, flujos ETF y expectativas de la Fed.
2. **ARIMAX-GARCH(1,1):** retornos de corto plazo y bandas de volatilidad condicional (±1σ) alrededor de las reuniones del FOMC y de los datos de inflación.
3. **Markov-Switching (2 regímenes):** el cambio de signo en la sensibilidad de BTC a las tasas según el estado del mercado.

## 5. Ventana histórica y criterios metodológicos

- Ventana principal de calibración: **2020 – actualidad** (era institucional de BTC).
- Explicar por qué los datos previos a 2020 distorsionan la elasticidad frente a la Fed.
- Explicar cómo tratar la muestra más corta de los ETF al contado (desde enero de 2024).

## 6. Implementación en Python con datos en vivo

Script completo, limpio y ejecutable (`yfinance`, `pandas`, `numpy`, `statsmodels`, `matplotlib`) que:

- Descargue datos **en vivo** sin API keys:
  - `BTC-USD` desde Yahoo Finance,
  - `DGS5`, `DGS10`, `DGS2`, `FEDFUNDS` y `M2SL` desde los CSV públicos de FRED.
- Use el diferencial `DGS2 − FEDFUNDS` como proxy en vivo de las expectativas de la Fed, y permita ingresar a mano un parámetro de probabilidad FedWatch (0 % a 100 %).
- Estime el modelo ARDL sobre la ventana 2020–actualidad e imprima el resumen estadístico.
- Proyecte el precio de BTC a 12 meses en 3 escenarios:
  - **Base:** FedWatch actual,
  - **Alcista:** pausa o recortes,
  - **Bajista:** endurecimiento prolongado,
- y genere un gráfico claro con el histórico reciente y las tres curvas proyectadas.

---

## Uso

Script: [modelo_btc_macro.py](modelo_btc_macro.py).

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe modelo_btc_macro.py
# Con probabilidades FedWatch del día (en %, por cambio en pb; el "=" es obligatorio):
.\.venv\Scripts\python.exe modelo_btc_macro.py --fedwatch="-25:0,0:2,25:93,50:5" --fecha-fedwatch=2026-12-02
```

**Panel web local** ([app.py](app.py)): muestra los mismos resultados en el navegador, con las probabilidades FedWatch editables en la barra lateral. Abre http://localhost:8501.

- **Arriba**, los indicadores del día (con la tendencia de los últimos meses), las tarjetas de los 3 escenarios y el gráfico principal de la proyección.
- **¿Se va cumpliendo?** El control sobre el gráfico elige el mes desde el que se proyectó. Con el mes actual, el gráfico compara el precio diario con la trayectoria y su banda ±1σ. Con un mes anterior, muestra qué proyectaba el modelo entonces frente a lo que pasó, más una línea con la macro que realmente ocurrió.
- **Pestañas**: Seguimiento (precisión del backtest), Macro y Fed, Modelos, Técnico y ciclo, y Análogos. La salida de texto completa está al final, en una sección desplegable.

Todos los gráficos son interactivos (Apache ECharts, en [graficos_interactivos.py](graficos_interactivos.py)):

- al pasar el cursor se lee cada línea en ese día;
- un clic en la leyenda muestra u oculta cada serie;
- con la rueda del mouse o la barra inferior se acerca un tramo;
- el botón "Show data" de la barra del gráfico muestra los datos como tabla.

El panel guarda la proyección de cada día en `datos/seguimiento/proyecciones.csv`. Si recalculas varias veces el mismo día, queda la última. Cuando ese mes de ancla pasa a ser un mes anterior, el control muestra la proyección guardada en lugar de la del backtest.

**Proyección fijada:** la primera vez que se abre el panel, fija la proyección de ese día en `datos/seguimiento/proyeccion_fijada.csv`. La sección "Seguimiento diario de la proyección fijada" compara cada cierre diario de BTC con esa proyección: trayectorias, banda ±1σ, error frente a la Base y escenario más cercano. Suma una fila por día durante los 12 meses y guarda la tabla en `datos/seguimiento/seguimiento_fijada.csv`. La proyección no cambia cuando cierra un mes ni al mover los controles; para reemplazarla, usa el botón "Fijar la proyección de hoy".

**BTC actual vs. el mercado bajista de 2022:** sección con el precio en tiempo real. Arriba, un ticker de Coinbase (BTC-USD; si no responde, Binance BTC-USDT) se renueva cada 3 segundos. Muestra el cambio y el rango de 24 h y la distancia al piso y al rebote del v3. Bajo el ticker, el botón **Alerta** fija una zona de precio (por defecto $56.000 – $57.000). Mientras BTC esté dentro de esa zona aparece un aviso amarillo sobre el ticker. Al entrar en ella sale también una notificación en la esquina, como mucho una cada 15 minutos. Si BTC pasa por encima de la zona, aparece un aviso azul. La alerta solo funciona con la página abierta. Los gráficos y los cálculos se renuevan cada 60 segundos con ese mismo precio. Las velas de 1 minuto de Yahoo dan el minigráfico de 24 h y el respaldo si los exchanges no responden. BTC actual se dibuja en velas de 4 h (UTC, con el precio en vivo al final); 2022 y los caminos proyectados, en cierres diarios. Los cálculos usan cierres diarios en los dos ciclos. El gráfico, en escala logarítmica, muestra BTC desde el ATH del ciclo, 2022 alineado por su ATH y dos caminos que seguiría BTC desde hoy si repitiera 2022:
- **Misma caída:** parte del primer día en que 2022 había caído lo mismo que hoy desde su ATH.
- **Forma más parecida:** parte del día cuyos 90 días previos más se parecen a los últimos 90 días de hoy.

Cada camino marca las fechas de sus caídas de 15 % o más y su mínimo. Las tablas listan los precios mínimos y las fechas posibles de caídas. Se puede comparar con 2018 y ajustar la duración y la profundidad de las caídas: como en 2022, al ritmo medido de este ciclo o a mano. Son analogías con un solo ciclo, no pronósticos (`comparar_con_ciclo` en el modelo).

Debajo, el **v2** desplaza 2022 en el tiempo para que una de sus capitulaciones quede unos días antes de hoy. Las capitulaciones son sus peores días, una por episodio: LUNA, 3AC/Celsius, FTX… 2022 se reescala para coincidir con el precio de ahora:
- Antes de hoy, su camino se superpone al de BTC, para ver si la caída previa calza.
- Después de hoy, es lo que seguiría si se repitiera, con las caídas, el mínimo y su fecha.

Por defecto usa la capitulación más fuerte y el desfase (0 a 21 días) que mejor calza con los últimos 90 días. Se puede elegir otra capitulación, "Mejor calce" o un desfase fijo. Una tabla compara el calce de todas las capitulaciones candidatas (`alinear_capitulacion` en el modelo).

El **v3** supone que la caída de estos días fue una capitulación: el piso ya está y BTC rebota hasta un objetivo (por defecto $56.500, el medio de 56-57k). El fondo de una capitulación de 2022 se pone sobre el piso de BTC: por defecto el del 18-06-2022, tras la caída más fuerte. Las variaciones de 2022 se escalan, en logaritmo, para que su primer rebote llegue justo al objetivo. Desde ahí, la línea sigue lo que hizo 2022 después de ese fondo:
- El piso automático es el precio más bajo de los últimos 14 días: mínimos de las velas de 1 h de Yahoo y precio minuto a minuto.
- El piso, el objetivo, el fondo de 2022 y la duración (× la de 2022) se pueden cambiar.
- Muestra el rebote, la vuelta hacia abajo, si el camino rompe el piso y cuándo, y el mínimo en 12 meses.
- Una tabla compara qué fondo de 2022 sostiene el piso y cuál no (`rebote_desde_piso` en el modelo).

El color principal y la paleta de los gráficos, una para el modo claro y otra para el oscuro, están en [.streamlit/config.toml](.streamlit/config.toml). Si los cambias, reinicia el panel.

```powershell
.\.venv\Scripts\streamlit.exe run app.py --server.port 8501
```

Antes de cada corrida, actualiza las probabilidades FedWatch, con `--fedwatch` o con `FEDWATCH_PCT` y `FEDWATCH_FECHA` al inicio del script. El script avisa si tienen más de 7 días y se detiene si no suman 100 %. Cuando la Fed publique el calendario de 2027, agrega esas fechas a `FOMC_FECHAS`.

### Fuentes de datos (sin API keys)

| Fuente | Series |
|---|---|
| Yahoo Finance | `BTC-USD`, `DX-Y.NYB` (DXY), `^MOVE` |
| FRED (CSV público) | `DGS2`, `DGS5`, `DGS10`, `FEDFUNDS`, `DFEDTARU` (techo de la tasa objetivo), `M2SL` |
| ALFRED (vintages de `CPIAUCSL`) | Fechas de publicación del IPC, con caché en `datos/cache/fechas_ipc.csv`. La primera corrida tarda unos minutos. |
| Farside (página pública) | Flujos netos diarios de los ETF de BTC al contado, con caché diaria en `datos/cache/` |

### Qué calcula

| Módulo | Implementación |
|---|---|
| 1 · Correlación y ciclos | Correlación con BTC a 3 horizontes (diaria, mensual y 12 meses) y tabla de ciclos de la Fed desde 2020, armada a partir de `DFEDTARU` (`salidas/ciclos_fed.csv`) |
| 2 · Curva y MOVE | Nivel 5Y + spread 10Y−5Y en el largo plazo; Δ log MOVE como control de corto plazo |
| 3 · FedWatch | E[Δr] = Σ P·Δr; estudio de eventos FOMC que separa anticipación (Δ 2Y en los 20 días previos) de sorpresa (Δ 2Y el día de la decisión), y reacción esperada de BTC para cada resultado posible |
| 4a · ARDL-ECM | Rezagos elegidos por BIC; velocidad de ajuste α, vida media, bounds test de Pesaran, elasticidades de largo plazo (método delta) y brecha frente al equilibrio |
| 4b · ARX-GARCH(1,1) | Diario, t de Student, con exógenas (Δ10Y, DXY, MOVE) y variables ficticias de FOMC e IPC. *Variance targeting* en la proyección y recargo de varianza en los días de evento |
| 4c · Markov-Switching | Mensual, con constante y beta frente al 10Y conmutadas y varianza común. Semilla fija para que sea reproducible |
| 5 · Muestra ETF | Los flujos de ETF van en un modelo auxiliar sobre el residuo del ECM, solo desde 2024. En la proyección se usa solo el efecto rezagado y solo si es significativo |
| 6 · Proyección | 12 meses, 3 escenarios, anclada en el último mes completo; se descartan el día y el mes en curso |
| 7 · Cruce de la muerte | SMA50 < SMA200. Entra en el ECM (estado al cierre del mes anterior) y en el GARCH (estado del día anterior, en la media), y ajusta las bandas según el régimen. En la proyección es **endógeno**: se recalcula sobre la trayectoria de cada escenario hasta que converge. Incluye un estudio de todos los cruces desde 2015 (`salidas/cruces_sma.csv`), cada uno etiquetado con su fase del ciclo de 4 años |
| 8 · Ciclo de 4 años | Ciclos de halving a halving, con el máximo (buscado en los 24 meses posteriores al halving), el mínimo posterior (confirmado cuando BTC sube más de 50 % desde él) y la duración de cada fase. Variables: ATH acumulado, caída desde el ATH, SMA de 200 semanas, mes del ciclo y `bajista_cal` (1 en los meses 18-30 desde el halving, por calendario). `bajista_cal` entra en el ECM como control y en la proyección; el script también estima el ECM **sin** ella y muestra las dos proyecciones (`salidas/ecm_sensibilidad_ciclo.csv`) |
| 9 · Fondo del ciclo | Niveles de referencia para el mínimo del ciclo en curso: caída desde el ATH como en 2016 y 2020 y su extrapolación, SMA de 200 semanas (tocarla o perforarla como en mínimos anteriores), ATH del ciclo anterior como soporte, mínimos de las trayectorias del ECM y banda −1σ. Da la zona central (cuartiles de los métodos históricos) y la ventana por calendario (meses del ATH al mínimo en ciclos anteriores) (`salidas/fondo_ciclo.csv`) |
| 10 · Análogos históricos | "La historia no se repite, pero rima": busca los momentos anteriores más parecidos a hoy y muestra qué hizo BTC después (30 a 365 días, caída y subida máximas, y qué hizo la Fed en los 6 meses siguientes). Usa tres criterios: (1) **estado del mercado**, con 11 variables estandarizadas (caída desde el máximo de 2 años, BTC vs. SMA200, SMA50 vs. SMA200, retornos a 30 y 180 días, volatilidad, mes del ciclo, cambio de la Fed en 12 meses, 2Y menos la Fed, cambio del 10Y y del DXY en 6 meses); (2) **forma de los últimos 180 días** de log-precio, solo con tramos de correlación ≥ 0,5 y comparada con un camino plano; (3) **reloj del ciclo**, es decir, la misma distancia desde el ATH y desde el halving. Solo busca antes del ATH del ciclo en curso y toma un análogo por episodio (`salidas/analogos.csv`, `salidas/analogos.png`) |
| 11 · Seguimiento | ¿Se va cumpliendo la proyección? Backtest de los últimos 24 meses: al cierre de cada mes se re-estiman el ECM, el modelo de ETF y el GARCH solo con los datos de entonces y se proyecta 12 meses (base con la macro sin cambios, porque no hay FedWatch histórico). Mide el error típico, cuántos cierres caen dentro de la banda ±1σ (lo esperable es ~68 %) y cuántas veces acierta la dirección, y repite la proyección con la macro que realmente ocurrió para separar el error del modelo del de los supuestos (`salidas/seguimiento_backtest.csv`) |

Salidas en `salidas/`: `modelo_btc_macro.png` (panel de 6 gráficos), `analogos.png` (análogos, 4 paneles), `ciclos_fed.csv`, `cruces_sma.csv`, `fondo_ciclo.csv`, `ecm_sensibilidad_ciclo.csv`, `seguimiento_backtest.csv`, `analogos.csv` y `resumen.json` (cifras clave de la corrida).

### Limitaciones conocidas

- **Muestra corta:** 2020–hoy da unas 80 observaciones mensuales. Varios coeficientes de largo plazo (M2, DXY, 5Y) tienen errores grandes, y los escenarios extremos dependen de ellos.
- **Supuestos de escenario:** los cambios mensuales de cada escenario (`ESCENARIOS`) son supuestos fijados a mano, no salen del modelo.
- **Flujos ETF:** el efecto del mismo mes es fuerte, pero también refleja flujos que siguen al precio; no es causal.
- **Markov-Switching:** con esta muestra solo identifica un régimen de beta positiva (2020–2021). No clasifica 2025–2026 como régimen aparte, aunque la correlación móvil sea positiva.
- **Cruce de la muerte:** es una señal construida con el propio precio. En el ECM y el GARCH su efecto no es significativo, y en el historial desde 2015 los resultados posteriores son mixtos.
- **Bounds test:** el `bounds_test()` de statsmodels ignora los regresores fijos (MOVE, cruce), así que el F de Pesaran se calcula como test de Wald sobre el modelo completo.
- **Variable de ciclo:** con `bajista_cal` el F de Pesaran baja a la zona inconclusa (≈3,1 frente a ≈4,7 sin ella), la elasticidad a M2 sube mucho y la proyección base cambia de signo (≈+29 % con ciclo frente a ≈−15 % sin él a 12 meses, corrida del 02-12-2026), porque la ventana bajista vale 0 en los meses proyectados. Usar las dos filas de la tabla de sensibilidad, no una sola cifra.
- **Fondo del ciclo:** son analogías con 2-3 ciclos completos; las caídas decrecientes y la SMA de 200 semanas son regularidades empíricas, no leyes.
- **Análogos:** con 3 ciclos completos hay pocos episodios independientes, y los métodos se solapan (el mismo episodio puede aparecer en varios). Los análogos por estado del mercado empiezan en sep-2016, porque la caída desde el máximo de 2 años necesita 2 años de datos y Yahoo arranca en sep-2014. Con una ventana de 365 días casi ningún tramo supera a un camino plano; por eso la forma se compara en 180 días. Sirven para encuadrar escenarios, no como probabilidades.
- **Sorpresa monetaria:** se mide con el bono a 2 años, que reacciona menos que 1 a 1 a la tasa de la Fed. La escala es aproximada.
