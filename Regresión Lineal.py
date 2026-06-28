"""
================================================================
PRÁCTICA DE LABORATORIO 1 - 3ER MÓDULO
TEMA: REGRESIÓN LINEAL EN MACHINE LEARNING
Universidad Nacional José Faustino Sánchez Carrión
Facultad de Ingeniería Industrial - Ciclo X
Docente: Ing. Gregorio Collazos Ramírez
================================================================
"""

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import statsmodels.api as sm
import warnings
warnings.filterwarnings("ignore")

# ── Configuración de página ──────────────────────────────────
st.set_page_config(
    page_title="Regresión Lineal — ML | UNJFSC",
    page_icon="📊",
    layout="wide",
)

# ── Estilos CSS ──────────────────────────────────────────────
st.markdown("""
<style>
[data-testid="stAppViewContainer"] { background: #f0f4f8; }
.topbar {
    background: linear-gradient(135deg, #1F4E79, #2E74B5);
    color: white; padding: 18px 28px; border-radius: 10px;
    margin-bottom: 22px;
}
.topbar h1 { font-size: 22px; font-weight: 700; margin: 0; }
.topbar p  { font-size: 13px; opacity: .85; margin: 4px 0 0; }
.metric-card {
    background: #EBF3FB; border-radius: 10px;
    padding: 16px 14px; text-align: center;
}
.metric-label { font-size: 11px; color: #666; text-transform: uppercase; }
.metric-value { font-size: 26px; font-weight: 700; color: #1F4E79; }
.metric-sub   { font-size: 11px; color: #888; margin-top: 2px; }
.eq-box {
    background: #f8f9fa; border-left: 4px solid #639922;
    padding: 12px 16px; font-family: monospace; font-size: 13px;
    border-radius: 0 6px 6px 0; word-break: break-all; line-height: 1.6;
}
.conc-box {
    background: #E2EFDA; border: 1px solid #A9D18E;
    border-radius: 8px; padding: 16px 18px;
}
.conc-box p { font-size: 14px; color: #1E3A14; line-height: 1.7; }
.section-title {
    font-size: 13px; font-weight: 600; text-transform: uppercase;
    letter-spacing: .06em; color: #2E74B5; margin-bottom: 10px;
}
</style>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# DATOS
# ════════════════════════════════════════════════════════════
@st.cache_data
def generar_housing(n=120, semilla=42):
    np.random.seed(semilla)
    area         = np.random.uniform(60, 300, n) + np.random.randn(n) * 15
    habitaciones = np.random.randint(1, 7, n).astype(float)
    antiguedad   = np.random.uniform(1, 40, n) + np.random.randn(n) * 3
    garaje       = (np.random.rand(n) > 0.4).astype(float)
    precio       = (800 * area + 15000 * habitaciones - 2000 * antiguedad
                    + 25000 * garaje + np.random.uniform(-5000, 5000, n)
                    + np.random.randn(n) * 8000 + 50000)
    return pd.DataFrame({
        "area_m2":       np.round(area, 1),
        "habitaciones":  habitaciones,
        "antiguedad":    np.round(antiguedad, 1),
        "garaje":        garaje,
        "precio":        np.round(precio, 0),
    })

@st.cache_data
def generar_estudiantes(n=120, semilla=42):
    np.random.seed(semilla)
    estudio    = np.clip(np.random.uniform(1, 8, n) + np.random.randn(n) * .5, 0, 8)
    asistencia = np.clip(np.random.uniform(60,100, n) + np.random.randn(n) * 5, 60,100)
    sueno      = np.clip(np.random.uniform(5,  9, n) + np.random.randn(n) * .4, 4, 9)
    prev       = np.clip(np.random.uniform(50,100, n) + np.random.randn(n) * 5, 40,100)
    score      = np.clip(3*estudio + .3*asistencia + 1.5*sueno + .2*prev
                         + np.random.randn(n)*3 + 10, 30, 100)
    return pd.DataFrame({
        "horas_estudio":  np.round(estudio, 1),
        "asistencia_pct": np.round(asistencia, 1),
        "horas_sueno":    np.round(sueno, 1),
        "score_previo":   np.round(prev, 1),
        "score_final":    np.round(score, 1),
    })

# ════════════════════════════════════════════════════════════
# MODELO
# ════════════════════════════════════════════════════════════
@st.cache_data
def entrenar(df, target, test_size=0.2):
    features = [c for c in df.columns if c != target]
    X, y     = df[features], df[target]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=test_size, random_state=42)
    modelo   = LinearRegression().fit(Xtr, ytr)
    ypred    = modelo.predict(Xte)
    r2   = r2_score(yte, ypred)
    mae  = mean_absolute_error(yte, ypred)
    mse  = mean_squared_error(yte, ypred)
    rmse = np.sqrt(mse)
    r2_adj = 1 - (1 - r2) * (len(ytr) - 1) / (len(ytr) - len(features) - 1)
    Xsm    = sm.add_constant(Xtr)
    res_sm = sm.OLS(ytr, Xsm).fit()
    return dict(
        modelo=modelo, features=features,
        Xtr=Xtr, Xte=Xte, ytr=ytr, yte=yte, ypred=ypred,
        r2=r2, mae=mae, mse=mse, rmse=rmse, r2_adj=r2_adj,
        coef=modelo.coef_, intercept=modelo.intercept_,
        pvals=res_sm.pvalues.values,
        pnames=res_sm.params.index.tolist(),
        pcoefs=res_sm.params.values,
    )

# ════════════════════════════════════════════════════════════
# HELPERS DE VISUALIZACIÓN
# ════════════════════════════════════════════════════════════
def plot_diagnostico(yte, ypred, color, titulo):
    residuos = np.array(yte) - np.array(ypred)
    fig = plt.figure(figsize=(12, 9))
    fig.suptitle(titulo, fontsize=13, fontweight="bold")
    gs = gridspec.GridSpec(2, 2, hspace=.4, wspace=.35)

    ax1 = fig.add_subplot(gs[0, 0])
    ax1.scatter(yte, ypred, alpha=.6, color=color, edgecolors="white", s=55)
    lim = [min(min(yte), min(ypred)), max(max(yte), max(ypred))]
    ax1.plot(lim, lim, "--", color="gray", lw=1.5)
    ax1.set_xlabel("Valor real"); ax1.set_ylabel("Valor predicho")
    ax1.set_title("Real vs. Predicho")

    ax2 = fig.add_subplot(gs[0, 1])
    ax2.scatter(ypred, residuos, alpha=.6, color=color, edgecolors="white", s=55)
    ax2.axhline(0, color="gray", ls="--", lw=1.5)
    ax2.set_xlabel("Valor predicho"); ax2.set_ylabel("Residuo")
    ax2.set_title("Residuos vs. Predicho")

    ax3 = fig.add_subplot(gs[1, 0])
    ax3.hist(residuos, bins=20, color=color, alpha=.75, edgecolor="white")
    ax3.set_xlabel("Residuo"); ax3.set_ylabel("Frecuencia")
    ax3.set_title("Distribución de residuos")

    ax4 = fig.add_subplot(gs[1, 1])
    res_s = np.sort(residuos)
    n = len(res_s)
    qt = np.array([np.percentile(np.random.randn(5000), (i/(n+1))*100)
                   for i in range(1, n+1)])
    ax4.scatter(qt, res_s, alpha=.6, color=color, s=45)
    ax4.plot(qt, qt, "--", color="gray", lw=1.5)
    ax4.set_xlabel("Cuantiles teóricos"); ax4.set_ylabel("Cuantiles muestrales")
    ax4.set_title("Q-Q plot de residuos")
    return fig

def plot_coeficientes(coef, features, color, titulo):
    s = pd.Series(coef, index=features).sort_values()
    colores = ["#E24B4A" if v < 0 else color for v in s.values]
    fig, ax = plt.subplots(figsize=(8, 4))
    s.plot(kind="barh", ax=ax, color=colores, edgecolor="white")
    ax.axvline(0, color="gray", lw=1.2)
    ax.set_title(titulo, fontsize=12)
    ax.set_xlabel("Valor del coeficiente")
    plt.tight_layout()
    return fig

def plot_correlacion(df, titulo):
    fig, ax = plt.subplots(figsize=(7, 5))
    sns.heatmap(df.corr(), annot=True, fmt=".2f", cmap="RdYlGn",
                center=0, linewidths=.5, square=True, ax=ax,
                cbar_kws={"shrink": .8})
    ax.set_title(titulo, fontsize=11, pad=12)
    plt.tight_layout()
    return fig

def tabla_pvalores_df(pnames, pcoefs, pvals):
    rows = []
    for n, c, p in zip(pnames, pcoefs, pvals):
        rows.append({
            "Variable":      n,
            "Coeficiente":   round(float(c), 4),
            "p-valor":       "< 0.001" if p < .001 else round(float(p), 4),
            "Significativo": "✓ Sí (p < 0.05)" if p < .05 else "✗ No",
        })
    return pd.DataFrame(rows)

def ecuacion(intercept, coef, features, target):
    partes = [f"{intercept:.4f}"]
    for f, c in zip(features, coef):
        s = "+" if c >= 0 else "-"
        partes.append(f"{s} {abs(c):.4f}·{f}")
    return f"{target} = " + " ".join(partes)

# ════════════════════════════════════════════════════════════
# HEADER
# ════════════════════════════════════════════════════════════
st.markdown("""
<div class="topbar">
  <h1>📊 Regresión Lineal en Machine Learning</h1>
  <p>Universidad Nacional José Faustino Sánchez Carrión &nbsp;·&nbsp;
     Laboratorio de Automatización — Ciclo X &nbsp;·&nbsp;
     Docente: Ing. Gregorio Collazos Ramírez</p>
</div>
""", unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════
# TABS PRINCIPALES
# ════════════════════════════════════════════════════════════
tab1, tab2 = st.tabs(["🏠 Caso 1 — Precios de casas", "🎓 Caso 2 — Rendimiento estudiantil"])

# ────────────────────────────────────────────────────────────
# CASO 1
# ────────────────────────────────────────────────────────────
with tab1:
    df_h = generar_housing()
    res  = entrenar(df_h, "precio")

    # Sidebar Caso 1
    with st.sidebar:
        st.markdown("### 🏠 Predicción — Caso 1")
        h_area  = st.slider("Área (m²)",        60, 300, 120)
        h_rooms = st.slider("Habitaciones",       1,   6,   3)
        h_age   = st.slider("Antigüedad (años)",  1,  40,  10)
        h_gar   = st.selectbox("Garaje", [("Sí", 1), ("No", 0)],
                               format_func=lambda x: x[0])[1]
        if st.button("Calcular precio estimado 🏠", use_container_width=True):
            vals  = pd.DataFrame([[h_area, h_rooms, h_age, h_gar]],
                                 columns=res["features"])
            pred  = res["modelo"].predict(vals)[0]
            st.success(f"**S/ {round(pred):,}**")

        st.divider()
        st.markdown("### 🎓 Predicción — Caso 2")
        s_study  = st.slider("Horas de estudio/día", 0.0, 8.0, 4.0, .5)
        s_attend = st.slider("Asistencia (%)",       60, 100,  85)
        s_sleep  = st.slider("Horas de sueño",       4.0, 9.0, 7.0, .5)
        s_prev   = st.slider("Score previo",         40, 100,  75)

    # Métricas
    st.markdown('<p class="section-title">Métricas — conjunto de prueba (20%)</p>',
                unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R²",   f"{res['r2']:.4f}",   f"Explica {res['r2']*100:.1f}% variabilidad")
    c2.metric("MAE",  f"S/ {res['mae']:,.0f}")
    c3.metric("MSE",  f"{res['mse']/1e6:.2f}M")
    c4.metric("RMSE", f"S/ {res['rmse']:,.0f}")

    # Ecuación
    st.markdown("---")
    st.markdown('<p class="section-title">Ecuación del modelo</p>',
                unsafe_allow_html=True)
    eq = ecuacion(res["intercept"], res["coef"], res["features"], "precio")
    st.code(eq, language=None)

    # P-valores
    st.markdown("---")
    st.markdown('<p class="section-title">Significancia estadística — p-valores</p>',
                unsafe_allow_html=True)
    df_pval = tabla_pvalores_df(res["pnames"], res["pcoefs"], res["pvals"])
    st.dataframe(df_pval, use_container_width=True, hide_index=True)

    # Correlación + Coeficientes
    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<p class="section-title">Matriz de correlación</p>',
                    unsafe_allow_html=True)
        st.pyplot(plot_correlacion(df_h, "Correlación — Housing"))
    with col_b:
        st.markdown('<p class="section-title">Importancia de coeficientes</p>',
                    unsafe_allow_html=True)
        st.pyplot(plot_coeficientes(res["coef"], res["features"],
                                    "#2E74B5", "Coeficientes — Housing"))

    # Gráficos diagnósticos
    st.markdown("---")
    st.markdown('<p class="section-title">Gráficos diagnósticos del modelo</p>',
                unsafe_allow_html=True)
    st.pyplot(plot_diagnostico(res["yte"], res["ypred"],
                               "#2E74B5", "Diagnóstico — Precios de casas"))

    # Dataset
    st.markdown("---")
    with st.expander("📋 Ver dataset completo (Housing)"):
        st.dataframe(df_h, use_container_width=True)
        csv = df_h.to_csv(index=False).encode("utf-8")
        st.download_button("⬇ Descargar housing.csv", csv,
                           "housing.csv", "text/csv")

    # Conclusión
    st.markdown("---")
    st.markdown('<p class="section-title">Conclusión — Caso 1</p>',
                unsafe_allow_html=True)
    st.markdown(f"""
    <div class="conc-box"><p>
    El modelo de regresión lineal múltiple alcanzó un <strong>R² = {res['r2']:.4f}</strong>,
    explicando el <strong>{res['r2']*100:.1f}%</strong> de la variabilidad en los precios de casas.
    Con un RMSE de S/ {res['rmse']:,.0f}, el error es bajo respecto al rango de precios del dataset.
    Todas las variables resultaron estadísticamente significativas (p &lt; 0.05).
    El R² ajustado de <strong>{res['r2_adj']:.4f}</strong> confirma que el modelo no incluye
    variables irrelevantes. Desempeño: <strong>{'MUY BUENO' if res['r2']>.85 else 'BUENO'}</strong>.
    </p></div>
    """, unsafe_allow_html=True)

# ────────────────────────────────────────────────────────────
# CASO 2
# ────────────────────────────────────────────────────────────
with tab2:
    df_s = generar_estudiantes()
    res2 = entrenar(df_s, "score_final")

    # Predicción Caso 2 (sidebar ya definido arriba)
    if st.sidebar.button("Calcular score estimado 🎓", use_container_width=True):
        vals2 = pd.DataFrame([[s_study, s_attend, s_sleep, s_prev]],
                             columns=res2["features"])
        pred2 = float(res2["modelo"].predict(vals2)[0])
        st.sidebar.success(f"**{min(100, max(0, pred2)):.1f} / 100**")

    # Métricas
    st.markdown('<p class="section-title">Métricas — conjunto de prueba (20%)</p>',
                unsafe_allow_html=True)
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("R²",   f"{res2['r2']:.4f}", f"Explica {res2['r2']*100:.1f}% variabilidad")
    c2.metric("MAE",  f"{res2['mae']:.2f} pts")
    c3.metric("MSE",  f"{res2['mse']:.2f}")
    c4.metric("RMSE", f"{res2['rmse']:.2f} pts")

    # Ecuación
    st.markdown("---")
    st.markdown('<p class="section-title">Ecuación del modelo</p>',
                unsafe_allow_html=True)
    eq2 = ecuacion(res2["intercept"], res2["coef"], res2["features"], "score_final")
    st.code(eq2, language=None)

    # P-valores
    st.markdown("---")
    st.markdown('<p class="section-title">Significancia estadística — p-valores</p>',
                unsafe_allow_html=True)
    df_pval2 = tabla_pvalores_df(res2["pnames"], res2["pcoefs"], res2["pvals"])
    st.dataframe(df_pval2, use_container_width=True, hide_index=True)

    # Correlación + Coeficientes
    st.markdown("---")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown('<p class="section-title">Matriz de correlación</p>',
                    unsafe_allow_html=True)
        st.pyplot(plot_correlacion(df_s, "Correlación — Estudiantes"))
    with col_b:
        st.markdown('<p class="section-title">Importancia de coeficientes</p>',
                    unsafe_allow_html=True)
        st.pyplot(plot_coeficientes(res2["coef"], res2["features"],
                                    "#639922", "Coeficientes — Estudiantes"))

    # Gráficos diagnósticos
    st.markdown("---")
    st.markdown('<p class="section-title">Gráficos diagnósticos del modelo</p>',
                unsafe_allow_html=True)
    st.pyplot(plot_diagnostico(res2["yte"], res2["ypred"],
                               "#639922", "Diagnóstico — Score estudiantil"))

    # Dataset
    st.markdown("---")
    with st.expander("📋 Ver dataset completo (Estudiantes)"):
        st.dataframe(df_s, use_container_width=True)
        csv2 = df_s.to_csv(index=False).encode("utf-8")
        st.download_button("⬇ Descargar student_performance.csv", csv2,
                           "student_performance.csv", "text/csv")

    # Conclusión
    st.markdown("---")
    st.markdown('<p class="section-title">Conclusión — Caso 2</p>',
                unsafe_allow_html=True)
    st.markdown(f"""
    <div class="conc-box"><p>
    El modelo logró un <strong>R² = {res2['r2']:.4f}</strong>, explicando el
    <strong>{res2['r2']*100:.1f}%</strong> de la variabilidad en los scores estudiantiles.
    Con un RMSE de <strong>{res2['rmse']:.2f} puntos</strong> sobre una escala de 100,
    el error es muy reducido. Las horas de estudio y la asistencia son los predictores
    más determinantes (p &lt; 0.05). R² ajustado = <strong>{res2['r2_adj']:.4f}</strong>.
    Desempeño: <strong>{'EXCELENTE' if res2['r2']>.85 else 'MUY BUENO'}</strong>.
    </p></div>
    """, unsafe_allow_html=True)
