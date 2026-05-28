# =============================================================================
#  FONDO CRIPTO DEFENSIVO  -  VII Concurso de Analítica Financiera ITM 2026
#  The Trading Floor Experience
# -----------------------------------------------------------------------------
#  Esqueleto de la app en Streamlit.
#
#  CÓMO USAR ESTE ARCHIVO:
#  -----------------------
#  Las secciones marcadas con  >>> PEGA AQUÍ TU LÓGICA DE COLAB <<<
#  son donde deben conectar las funciones que ya tienen probadas.
#  Mientras tanto, el archivo funciona "de fábrica" porque incluye
#  versiones mínimas de cada cálculo (volatilidad, drawdown, backtest, etc.).
#
#  Para correr local:   streamlit run app.py
# =============================================================================

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
import plotly.express as px
from datetime import date, datetime, timedelta
import yfinance as yf

# -----------------------------------------------------------------------------
# 0. CONFIGURACIÓN GENERAL DE LA PÁGINA
# -----------------------------------------------------------------------------
st.set_page_config(
    page_title="Crypto Fund · ITM 2026",
    page_icon="🪙",
    layout="wide",                 # ancho completo: mejor para monitor externo
    initial_sidebar_state="expanded",
)

# Diccionario de criptos disponibles según la guía del concurso
CRIPTOS = {
    "Bitcoin (BTC)":  "BTC-USD",
    "Ethereum (ETH)": "ETH-USD",
    "Solana (SOL)":   "SOL-USD",
    "Cardano (ADA)":  "ADA-USD",
    "Litecoin (LTC)": "LTC-USD",
}

# =============================================================================
# 1. DESCARGA DE DATOS EN VIVO  (con cache + fallback honesto)
# =============================================================================
# @st.cache_data evita redescargar cada vez que se mueve un slider.
# ttl=3600 -> refresca como mucho cada hora. En el stand esto hace la app
# rápida y reduce el riesgo de rate-limit de Yahoo Finance.
@st.cache_data(ttl=3600, show_spinner="Descargando datos en vivo de Yahoo Finance...")
def descargar_datos(simbolos, fecha_inicio, fecha_fin):
    """
    Descarga precios de cierre desde Yahoo Finance.
    Devuelve un DataFrame con una columna por cripto (Adj Close).

    >>> Si en Colab ya tienen su propia función de descarga, péguenla aquí
        respetando que devuelva un DataFrame indexado por fecha. <<<
    """
    data = yf.download(
        simbolos,
        start=fecha_inicio,
        end=fecha_fin,
        progress=False,
        auto_adjust=True,          # usa precios ajustados
    )
    # yfinance devuelve estructura distinta para 1 vs varios símbolos
    if isinstance(data.columns, pd.MultiIndex):
        precios = data["Close"].copy()
    else:
        precios = data[["Close"]].copy()
        precios.columns = simbolos

    precios = precios.dropna(how="all")
    return precios


def cargar_datos_con_fallback(simbolos, fecha_inicio, fecha_fin):
    """
    Intenta descargar en vivo. Si falla, avisa al usuario.
    (Opcional: aquí pueden agregar la carga de un snapshot del mismo día
     con timestamp visible, como respaldo transparente.)
    """
    try:
        precios = descargar_datos(simbolos, fecha_inicio, fecha_fin)
        if precios.empty:
            raise ValueError("Yahoo Finance devolvió datos vacíos.")
        fuente = f"🟢 Datos en vivo · Yahoo Finance · {datetime.now():%d/%m/%Y %H:%M}"
        return precios, fuente
    except Exception as e:
        st.error(
            f"⚠️ No se pudo descargar en vivo ({e}). "
            "Verifiquen la conexión a internet. "
            "Si tienen snapshot de respaldo, cárguenlo aquí."
        )
        return pd.DataFrame(), "🔴 Sin datos"


# =============================================================================
# 2. MÉTRICAS BASE (elementos 1 a 6 de la guía)
# -----------------------------------------------------------------------------
#  >>> REEMPLAZA EL CUERPO DE ESTAS FUNCIONES POR EL DE TU COLAB <<<
#  Las que están aquí son versiones mínimas correctas para que la app
#  funcione desde ya.
# =============================================================================

def calcular_rendimientos(precios, frecuencia="D"):
    """Retornos porcentuales según frecuencia: D=diaria, W=semanal, M=mensual."""
    if frecuencia != "D":
        precios = precios.resample(frecuencia).last()
    return precios.pct_change().dropna(how="all")


def rendimiento_acumulado(rendimientos, monto_inicial):
    """Valor de una inversión hipotética a lo largo del tiempo (elemento 3)."""
    curva = (1 + rendimientos).cumprod() * monto_inicial
    return curva


def volatilidad(rendimientos, periodos_por_anio=365):
    """Volatilidad anualizada (elemento 4). Cripto = 365 días (mercado 24/7)."""
    return rendimientos.std() * np.sqrt(periodos_por_anio)


def maximo_drawdown(curva_precios):
    """Peor caída desde pico a valle, en % (elemento 5)."""
    pico = curva_precios.cummax()
    drawdown = (curva_precios - pico) / pico
    return drawdown  # serie completa; el mínimo es el MDD


def pct_dias_negativos(rendimientos):
    """Frecuencia de días con pérdida (elemento 6)."""
    return (rendimientos < 0).mean() * 100


# =============================================================================
# 3. ESTRATEGIA DE TRADING + BACKTESTING (elementos 7 y 8)
# -----------------------------------------------------------------------------
#  Regla: invertido si (precio > media móvil) Y (volatilidad < umbral).
#  Si no, en cash.
#  >>> Si tu estrategia de Colab es distinta, reemplaza esta función entera.
#      Lo importante: que devuelva la curva de la estrategia y la señal. <<<
# =============================================================================

def backtest_estrategia(precios_activo, ventana_ma=50, ventana_vol=30, umbral_vol=None):
    """
    Backtest simple y SIN look-ahead bias.
    - La señal de HOY se aplica al retorno de MAÑANA (shift(1)).
    Devuelve un DataFrame con la curva de la estrategia y de buy-and-hold.
    """
    df = pd.DataFrame(index=precios_activo.index)
    df["precio"] = precios_activo
    df["retorno"] = precios_activo.pct_change()

    # Indicadores
    df["ma"] = precios_activo.rolling(ventana_ma).mean()
    df["vol"] = df["retorno"].rolling(ventana_vol).std()

    # Umbral de volatilidad: si no se da, usa la mediana histórica
    if umbral_vol is None:
        umbral_vol = df["vol"].median()

    # SEÑAL: 1 = invertido, 0 = cash
    df["senal"] = ((df["precio"] > df["ma"]) & (df["vol"] < umbral_vol)).astype(int)

    # CLAVE anti-look-ahead: la señal de hoy decide el retorno de mañana
    df["retorno_estrategia"] = df["senal"].shift(1) * df["retorno"]

    # Curvas de crecimiento de $1
    df["curva_estrategia"] = (1 + df["retorno_estrategia"].fillna(0)).cumprod()
    df["curva_buyhold"]    = (1 + df["retorno"].fillna(0)).cumprod()

    return df, umbral_vol


def tabla_comparativa(df, periodos_por_anio=365):
    """Tabla resumen estrategia vs buy-and-hold para el pitch."""
    def metricas(retornos, curva):
        ret_total = curva.iloc[-1] - 1
        vol_anual = retornos.std() * np.sqrt(periodos_por_anio)
        dd = ((curva - curva.cummax()) / curva.cummax()).min()
        sharpe = (retornos.mean() * periodos_por_anio) / vol_anual if vol_anual > 0 else 0
        return ret_total, vol_anual, dd, sharpe

    e = metricas(df["retorno_estrategia"].fillna(0), df["curva_estrategia"])
    b = metricas(df["retorno"].fillna(0), df["curva_buyhold"])
    pct_mercado = df["senal"].mean() * 100

    tabla = pd.DataFrame({
        "Métrica": ["Retorno total", "Volatilidad anual", "Máximo drawdown",
                    "Sharpe ratio", "% tiempo en mercado"],
        "Estrategia": [f"{e[0]*100:.1f}%", f"{e[1]*100:.1f}%", f"{e[2]*100:.1f}%",
                       f"{e[3]:.2f}", f"{pct_mercado:.0f}%"],
        "Buy & Hold": [f"{b[0]*100:.1f}%", f"{b[1]*100:.1f}%", f"{b[2]*100:.1f}%",
                       f"{b[3]:.2f}", "100%"],
    })
    return tabla


# =============================================================================
# 4. ELEMENTO PROPIO CRIPTO (elemento 9): análisis 24/7 + correlaciones
# =============================================================================

def analisis_findesemana(rendimientos_diarios):
    """Compara retornos de fin de semana vs días hábiles (mercado 24/7)."""
    r = rendimientos_diarios.copy()
    r.index = pd.to_datetime(r.index)
    dia_semana = r.index.dayofweek            # 0=lun ... 5=sáb, 6=dom
    finde = dia_semana >= 5
    resumen = pd.DataFrame({
        "Periodo": ["Días hábiles", "Fin de semana"],
        "Retorno medio (%)": [r[~finde].mean() * 100, r[finde].mean() * 100],
        "Volatilidad (%)":   [r[~finde].std() * 100,  r[finde].std() * 100],
    })
    return resumen


def matriz_correlacion(rendimientos):
    """Correlación entre criptos: ¿se mueven juntas?"""
    return rendimientos.corr()


# =============================================================================
# 4b. VEREDICTO DEL FONDO  (la recomendación directa, de gran impacto)
# -----------------------------------------------------------------------------
#  Calcula, para CADA cripto seleccionada y con los datos en vivo:
#    - Sharpe ratio (retorno ajustado por riesgo)  -> criterio base
#    - Retorno total
#    - Máximo drawdown
#    - Señal de la estrategia HOY (invertido / cash)
#  Luego elige UNA ganadora según el perfil del inversionista.
#
#  Regla explicable ante el jurado:
#    "Elegimos por Sharpe (retorno por unidad de riesgo). Para perfiles
#     conservadores penalizamos el drawdown; para agresivos premiamos el
#     retorno. La señal en vivo dice si HOY conviene entrar o esperar."
# =============================================================================

def calcular_veredicto(precios, rend, perfil="Equilibrado",
                        ventana_ma=50, ventana_vol=30, periodos_por_anio=365):
    """Devuelve un DataFrame ranking + el dict de la cripto ganadora."""
    filas = []
    for s in precios.columns:
        r = rend[s].dropna()
        if len(r) < 5:
            continue
        ret_total = (1 + r).prod() - 1
        vol_anual = r.std() * np.sqrt(periodos_por_anio)
        sharpe = (r.mean() * periodos_por_anio) / vol_anual if vol_anual > 0 else 0
        dd = ((precios[s] - precios[s].cummax()) / precios[s].cummax()).min()

        # Señal de la estrategia HOY (último dato disponible)
        df_bt, _ = backtest_estrategia(precios[s], ventana_ma, ventana_vol)
        senal_hoy = int(df_bt["senal"].iloc[-1]) if len(df_bt) else 0

        filas.append({
            "Cripto": s,
            "Sharpe": sharpe,
            "Retorno": ret_total,
            "Drawdown": dd,           # negativo
            "Volatilidad": vol_anual,
            "Señal hoy": "🟢 INVERTIDO" if senal_hoy else "🔴 EN CASH",
            "_senal": senal_hoy,
        })

    ranking = pd.DataFrame(filas)
    if ranking.empty:
        return ranking, None

    # SCORE según perfil: combinamos Sharpe con un ajuste por riesgo/retorno.
    # Normalizamos cada métrica 0-1 para poder combinarlas de forma justa.
    def norm(col, invertir=False):
        x = ranking[col]
        if x.max() == x.min():
            base = pd.Series(0.5, index=x.index)
        else:
            base = (x - x.min()) / (x.max() - x.min())
        return 1 - base if invertir else base

    sharpe_n   = norm("Sharpe")
    retorno_n  = norm("Retorno")
    drawdown_n = norm("Drawdown", invertir=True)   # menos drawdown = mejor

    if perfil == "Conservador":
        # prioriza protección: pesa fuerte el bajo drawdown
        ranking["Score"] = 0.4*sharpe_n + 0.5*drawdown_n + 0.1*retorno_n
    elif perfil == "Agresivo":
        # prioriza crecimiento: pesa fuerte el retorno
        ranking["Score"] = 0.4*sharpe_n + 0.1*drawdown_n + 0.5*retorno_n
    else:  # Equilibrado
        ranking["Score"] = 0.6*sharpe_n + 0.2*drawdown_n + 0.2*retorno_n

    # Salvaguarda: penalizar fuerte las criptos con retorno negativo cuando
    # existe al menos una con retorno positivo. Evita recomendar un activo
    # que perdió dinero solo porque "cayó menos" — algo difícil de defender.
    if (ranking["Retorno"] > 0).any():
        ranking.loc[ranking["Retorno"] <= 0, "Score"] *= 0.3

    ranking = ranking.sort_values("Score", ascending=False).reset_index(drop=True)
    ganadora = ranking.iloc[0].to_dict()
    return ranking, ganadora


# =============================================================================
# 5. INTERFAZ  -  SIDEBAR (controles interactivos requeridos por la guía)
# =============================================================================
st.sidebar.title("🎛️ Controles del Fondo")

# Control 1: criptos a analizar
nombres_sel = st.sidebar.multiselect(
    "Criptomonedas a analizar",
    options=list(CRIPTOS.keys()),
    default=["Bitcoin (BTC)", "Ethereum (ETH)", "Solana (SOL)"],
)
simbolos = [CRIPTOS[n] for n in nombres_sel]

# Control 2: periodo de tiempo
col_f1, col_f2 = st.sidebar.columns(2)
fecha_inicio = col_f1.date_input("Desde", value=date(2022, 1, 1))
fecha_fin    = col_f2.date_input("Hasta", value=date.today())

# Control 3: frecuencia de análisis
frecuencia_lbl = st.sidebar.radio(
    "Frecuencia de análisis",
    options=["Diaria", "Semanal", "Mensual"],
    horizontal=True,
)
FREQ_MAP = {"Diaria": "D", "Semanal": "W", "Mensual": "M"}
frecuencia = FREQ_MAP[frecuencia_lbl]

# Control 4: monto hipotético de inversión
monto = st.sidebar.number_input(
    "Monto hipotético de inversión (USD)",
    min_value=100, max_value=1_000_000, value=10_000, step=500,
)

st.sidebar.markdown("---")
st.sidebar.subheader("⚙️ Parámetros de la estrategia")
ventana_ma  = st.sidebar.slider("Media móvil (días)", 10, 200, 50, step=5)
ventana_vol = st.sidebar.slider("Ventana de volatilidad (días)", 10, 90, 30, step=5)

st.sidebar.markdown("---")
st.sidebar.subheader("👤 Perfil del inversionista")
perfil = st.sidebar.radio(
    "¿Para quién es la recomendación?",
    options=["Conservador", "Equilibrado", "Agresivo"],
    index=1,
    help="Cambia qué prioriza el veredicto: el conservador protege contra "
         "caídas, el agresivo busca retorno, el equilibrado usa Sharpe.",
)

# =============================================================================
# 6. CARGA DE DATOS
# =============================================================================

# -----------------------------------------------------------------------------
# Cabecera del fondo (nombre + tagline + integrantes)
# -----------------------------------------------------------------------------
st.markdown(
    """
    <div style="text-align:center;padding:18px 0 6px 0;">
      <div style="font-size:42px;font-weight:800;letter-spacing:0.5px;
                  background:linear-gradient(90deg,#f59e0b,#ef4444);
                  -webkit-background-clip:text;-webkit-text-fill-color:transparent;
                  background-clip:text;">
        🪙 CRYPTO FUND
      </div>
      <div style="font-size:18px;color:#94a3b8;font-style:italic;margin-top:2px;">
        Capturamos las subidas, evitamos las caídas · Cripto inteligente con datos en vivo
      </div>
      <div style="font-size:13px;color:#64748b;margin-top:10px;">
        Danna Alexandra Barrera  ·  Carlos Enrique Díaz  ·  Yised Melissa Valencia
      </div>
      <div style="font-size:11px;color:#64748b;margin-top:2px;letter-spacing:1px;">
        VII CONCURSO DE ANALÍTICA FINANCIERA · ITM 2026
      </div>
    </div>
    <hr style="margin-top:8px;margin-bottom:18px;border-color:#1e293b;">
    """,
    unsafe_allow_html=True,
)

if not simbolos:
    st.warning("👈 Selecciona al menos una criptomoneda en el panel izquierdo.")
    st.stop()

precios, fuente = cargar_datos_con_fallback(simbolos, fecha_inicio, fecha_fin)
if precios.empty:
    st.stop()

st.caption(fuente)   # muestra el timestamp de la fuente de datos

# Cálculos base reutilizados en varias pestañas
rend = calcular_rendimientos(precios, frecuencia)
rend_diario = calcular_rendimientos(precios, "D")   # para análisis 24/7

# =============================================================================
# 6b. VEREDICTO DEL FONDO  ⭐ (lo primero que ve el inversionista)
# =============================================================================
periodos_anio = {"D": 365, "W": 52, "M": 12}[frecuencia]
ranking, ganadora = calcular_veredicto(
    precios, rend, perfil=perfil,
    ventana_ma=ventana_ma, ventana_vol=ventana_vol,
    periodos_por_anio=periodos_anio,
)

if ganadora is not None:
    nombre_legible = {v: k for k, v in CRIPTOS.items()}.get(
        ganadora["Cripto"], ganadora["Cripto"]
    )

    # Banner principal: la recomendación, grande y directa
    color_senal = "#16a34a" if ganadora["_senal"] else "#dc2626"
    st.markdown(
        f"""
        <div style="background:linear-gradient(135deg,#1e3a8a,#1e40af);
                    padding:28px 32px;border-radius:16px;color:white;
                    margin-bottom:8px;">
          <div style="font-size:15px;opacity:0.85;letter-spacing:1px;">
            VEREDICTO DEL FONDO · PERFIL {perfil.upper()}
          </div>
          <div style="font-size:44px;font-weight:800;line-height:1.1;margin:6px 0;">
            👉 {nombre_legible}
          </div>
          <div style="font-size:18px;opacity:0.95;">
            La mejor opción según retorno ajustado por riesgo ·
            <span style="background:{color_senal};padding:3px 12px;
                  border-radius:20px;font-weight:700;">
              Señal HOY: {ganadora['Señal hoy']}
            </span>
          </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Tres tarjetas que justifican el PORQUÉ (sin párrafos)
    cextra1, cextra2, cextra3 = st.columns(3)
    with cextra1:
        st.metric("📈 Retorno del periodo", f"{ganadora['Retorno']*100:.0f}%")
        st.caption("Cuánto habría ganado en el periodo elegido")
    with cextra2:
        st.metric("🛡️ Peor caída (drawdown)", f"{ganadora['Drawdown']*100:.0f}%")
        st.caption("Su mayor pérdida desde un pico — entre menor, más segura")
    with cextra3:
        st.metric("⭐ Sharpe (calidad)", f"{ganadora['Sharpe']:.2f}")
        st.caption("Retorno por unidad de riesgo — el criterio principal")

    # Mini ranking del resto, para mostrar que se comparó todo
    with st.expander("Ver cómo quedaron todas las criptos analizadas"):
        tabla_rank = ranking.copy()
        tabla_rank["Retorno"]     = (tabla_rank["Retorno"]*100).map("{:.0f}%".format)
        tabla_rank["Drawdown"]    = (tabla_rank["Drawdown"]*100).map("{:.0f}%".format)
        tabla_rank["Volatilidad"] = (tabla_rank["Volatilidad"]*100).map("{:.0f}%".format)
        tabla_rank["Sharpe"]      = tabla_rank["Sharpe"].map("{:.2f}".format)
        tabla_rank["Score"]       = tabla_rank["Score"].map("{:.2f}".format)
        st.dataframe(
            tabla_rank[["Cripto", "Sharpe", "Retorno", "Drawdown",
                        "Volatilidad", "Señal hoy", "Score"]],
            hide_index=True, use_container_width=True,
        )
    st.caption("💡 Cambia el *perfil del inversionista* en el panel izquierdo "
               "y observa cómo cambia la recomendación.")

st.markdown("---")

# =============================================================================
# 7. PESTAÑAS (organización del dashboard)
# =============================================================================
tab1, tab2, tab3, tab4 = st.tabs(
    ["📊 Mercado", "⚠️ Riesgo", "🪙 Cripto-específico", "🎯 Estrategia"]
)

# ---- TAB 1: MERCADO (elementos 1, 2, 3) ------------------------------------
with tab1:
    st.subheader("Precios históricos")
    fig = go.Figure()
    for s in precios.columns:
        fig.add_trace(go.Scatter(x=precios.index, y=precios[s], name=s, mode="lines"))
    fig.update_layout(height=420, hovermode="x unified",
                      yaxis_title="Precio (USD)", template="plotly_white")
    st.plotly_chart(fig, use_container_width=True)

    c1, c2 = st.columns(2)
    with c1:
        st.subheader("Rendimientos")
        fig_r = px.line(rend, template="plotly_white")
        fig_r.update_layout(height=350, yaxis_title="Retorno", showlegend=True)
        st.plotly_chart(fig_r, use_container_width=True)
    with c2:
        st.subheader(f"Rendimiento acumulado de ${monto:,.0f}")
        curva = rendimiento_acumulado(rend, monto)
        fig_c = px.line(curva, template="plotly_white")
        fig_c.update_layout(height=350, yaxis_title="Valor (USD)")
        st.plotly_chart(fig_c, use_container_width=True)

# ---- TAB 2: RIESGO (elementos 4, 5, 6) -------------------------------------
with tab2:
    st.subheader("Métricas de riesgo")
    periodos = {"D": 365, "W": 52, "M": 12}[frecuencia]
    vol = volatilidad(rend, periodos)
    pneg = pct_dias_negativos(rend)

    cols = st.columns(len(precios.columns))
    for i, s in enumerate(precios.columns):
        dd = maximo_drawdown(precios[s]).min()
        with cols[i]:
            st.metric(f"{s}", "")
            st.write(f"**Volatilidad:** {vol[s]*100:.1f}%")
            st.write(f"**Máx. drawdown:** {dd*100:.1f}%")
            st.write(f"**% días negativos:** {pneg[s]:.1f}%")

    st.subheader("Evolución del drawdown")
    fig_dd = go.Figure()
    for s in precios.columns:
        dd_serie = maximo_drawdown(precios[s])
        fig_dd.add_trace(go.Scatter(x=dd_serie.index, y=dd_serie*100,
                                    name=s, fill="tozeroy"))
    fig_dd.update_layout(height=380, yaxis_title="Drawdown (%)",
                         template="plotly_white", hovermode="x unified")
    st.plotly_chart(fig_dd, use_container_width=True)

# ---- TAB 3: CRIPTO-ESPECÍFICO (elemento 9) ⭐ ------------------------------
with tab3:
    st.subheader("🪙 Lo que diferencia al mercado cripto")

    st.markdown("**1. Mercado 24/7: ¿qué pasa los fines de semana?**")
    st.caption("A diferencia de las acciones, las criptos operan sábado y domingo. "
               "Aquí comparamos el comportamiento.")
    for s in precios.columns:
        st.write(f"**{s}**")
        resumen = analisis_findesemana(rend_diario[s])
        st.dataframe(resumen, hide_index=True, use_container_width=True)

    if len(precios.columns) >= 2:
        st.markdown("**2. Correlación entre criptomonedas**")
        st.caption("¿Se mueven juntas (poca diversificación) o independiente?")
        corr = matriz_correlacion(rend_diario)
        fig_corr = px.imshow(corr, text_auto=".2f", aspect="auto",
                             color_continuous_scale="RdBu_r", zmin=-1, zmax=1)
        fig_corr.update_layout(height=400)
        st.plotly_chart(fig_corr, use_container_width=True)

# ---- TAB 4: ESTRATEGIA (elementos 7, 8) ⭐⭐⭐ -----------------------------
with tab4:
    st.subheader("🎯 La idea de trading del fondo")
    st.info(
        f"**Regla:** Estamos invertidos cuando el precio está por encima de su "
        f"media móvil de **{ventana_ma} días** Y la volatilidad de los últimos "
        f"**{ventana_vol} días** está por debajo de su mediana histórica. "
        f"Si falla cualquiera de las dos, vamos a **cash**."
    )

    # Elegir un activo para el backtest (el primero seleccionado, o un selector)
    activo_bt = st.selectbox("Cripto para el backtest", precios.columns)
    df_bt, umbral_usado = backtest_estrategia(
        precios[activo_bt], ventana_ma=ventana_ma, ventana_vol=ventana_vol
    )

    # Gráfico estrategia vs buy-and-hold
    fig_bt = go.Figure()
    fig_bt.add_trace(go.Scatter(x=df_bt.index, y=df_bt["curva_estrategia"],
                                name="Estrategia", line=dict(width=2.5)))
    fig_bt.add_trace(go.Scatter(x=df_bt.index, y=df_bt["curva_buyhold"],
                                name="Buy & Hold", line=dict(dash="dash")))
    fig_bt.update_layout(height=420, template="plotly_white",
                         yaxis_title="Crecimiento de $1", hovermode="x unified",
                         title=f"Backtesting · {activo_bt}")
    st.plotly_chart(fig_bt, use_container_width=True)

    st.subheader("📋 Comparativa de desempeño")
    tabla = tabla_comparativa(df_bt)
    st.dataframe(tabla, hide_index=True, use_container_width=True)
    st.caption(f"Umbral de volatilidad usado (mediana histórica): {umbral_usado:.4f}")

# =============================================================================
# 8. DISCLAIMER DE IA  (obligatorio por la guía, vale 15% de la nota)
# =============================================================================
st.markdown("---")
with st.expander("🤖 Disclaimer · Uso de Inteligencia Artificial", expanded=False):
    st.markdown(
        """
        **Herramientas usadas:** [Nombre y versión, ej. ChatGPT 4o / Claude / Copilot]

        **Para qué se usaron:** generación del código base de la interfaz y apoyo
        en visualizaciones.

        **Qué hizo el equipo (no delegado a la IA):** definición de la tesis del
        fondo, elección y justificación de la estrategia de trading, validación de
        todos los cálculos financieros, ajuste de parámetros e interpretación de los
        resultados del backtesting.

        *➡️ EDITEN ESTE TEXTO con sus herramientas y aportes reales.*
        """
    )
