import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import streamlit as st
from scipy import stats

st.set_page_config(page_title="Calidad del aire en Colombia - PM10", layout="wide")

# Carga y limpieza de datos (misma lógica de la Tarea 3)
@st.cache_data
def cargar_datos(ruta="dataset.csv"):
    df = pd.read_csv(ruta)

    # Columnas numéricas que vienen como texto con comas
    for c in ["Promedio", "Percentil 98", "No. de datos", "Año"]:
        df[c] = pd.to_numeric(
            df[c].astype(str).str.replace(",", "", regex=False), errors="coerce"
        )

    # Subconjunto de la Tarea 3: PM10 con 24 horas de exposición
    df = df[(df["Variable"] == "PM10") & (df["Tiempo de exposición (horas)"] == 24)].copy()
    df = df.dropna(subset=["Promedio", "Percentil 98", "Año", "Tipo de Estación"])
    df["Año"] = df["Año"].astype(int)

    # Categoría de nivel de PM10 (límites OMS 15 y norma colombiana 50)
    etiquetas = ["Bajo (<15)", "Moderado (15-50)", "Alto (>50)"]
    df["Nivel_PM10"] = pd.cut(
        df["Promedio"], bins=[-np.inf, 15, 50, np.inf], labels=etiquetas
    )
    return df

df = cargar_datos()

# Título
st.title("Calidad del aire en Colombia: material particulado PM10")
st.caption(
    "Dataset: Calidad del Aire en Colombia (Promedio Anual) - Datos Abiertos. "
    "Se analizan los registros de PM10 con 24 horas de exposición."
)

# Sidebar: filtros
with st.sidebar:
    st.header("Filtros")

    tipos = sorted(df["Tipo de Estación"].unique())
    tipos_sel = st.multiselect("Tipo de estación:", tipos, default=tipos)

    anio_min, anio_max = int(df["Año"].min()), int(df["Año"].max())
    rango_anio = st.slider(
        "Rango de años:", anio_min, anio_max, (anio_min, anio_max)
    )

df_anio = df[df["Año"].between(rango_anio[0], rango_anio[1])]
df_f = df_anio[df_anio["Tipo de Estación"].isin(tipos_sel)]

MSG_VACIO = "No hay registros con los filtros seleccionados. Ajusta los filtros."

# Exploración de datos
st.header("Exploración de datos")

if df_f.empty:
    st.warning(MSG_VACIO)
else:
    c1, c2, c3 = st.columns(3)
    c1.metric("Registros", f"{len(df_f):,}")
    c2.metric(
        "Promedio de PM10 (µg/m³)",
        f"{df_f['Promedio'].mean():.1f}",
        help="Nivel típico de partículas en el aire, según los filtros elegidos.",
    )
    desv = df_f["Promedio"].std()
    c3.metric(
        "Variación entre registros (desv. estándar, µg/m³)",
        "—" if pd.isna(desv) else f"{desv:.1f}",
        help="Indica qué tan distintos son los registros entre sí: si el número "
        "es alto, hay estaciones con niveles muy diferentes al promedio.",
    )

    columnas_tabla = [
        "Año", "Nombre del Departamento", "Estación", "Tipo de Estación",
        "Promedio", "Percentil 98", "No. de datos", "Nivel_PM10",
    ]
    columnas_tabla = [c for c in columnas_tabla if c in df_f.columns]
    st.dataframe(df_f[columnas_tabla], width="stretch", height=300)

# Visualizaciones
st.header("Visualizaciones")

if df_f.empty:
    st.warning(MSG_VACIO)
else:
    col_a, col_b = st.columns(2)

    with col_a:
        fig, ax = plt.subplots(figsize=(6, 4))
        orden = ["Bajo (<15)", "Moderado (15-50)", "Alto (>50)"]
        sns.countplot(data=df_f, x="Nivel_PM10", order=orden, ax=ax)
        ax.set_title("¿Cuántos registros hay en cada nivel de contaminación?")
        ax.set_xlabel("Nivel de PM10 (µg/m³)")
        ax.set_ylabel("Número de registros")
        st.pyplot(fig)
        plt.close(fig)

    with col_b:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.scatterplot(data=df_f, x="Promedio", y="Percentil 98", alpha=0.5, ax=ax)
        ax.set_title("Nivel habitual vs. picos de contaminación")
        ax.set_xlabel("Promedio de PM10 (µg/m³)")
        ax.set_ylabel("Picos de PM10 (percentil 98, µg/m³)")
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "El percentil 98 muestra los días más contaminados del año: es el nivel "
            "que solo se supera en 2 de cada 100 días."
        )

    col_c, col_d = st.columns(2)

    with col_c:
        fig, ax = plt.subplots(figsize=(6, 4))
        tendencia = df_f.groupby("Año")["Promedio"].mean()
        ax.plot(tendencia.index, tendencia.values, marker="o")
        ax.set_title("¿Cómo ha cambiado la contaminación por año?")
        ax.set_xlabel("Año")
        ax.set_ylabel("Promedio de PM10 (µg/m³)")
        ax.grid(True, alpha=0.3)
        st.pyplot(fig)
        plt.close(fig)

    with col_d:
        fig, ax = plt.subplots(figsize=(6, 4))
        sns.boxplot(data=df_f, x="Tipo de Estación", y="Promedio", ax=ax)
        ax.set_title("PM10 según el tipo de estación")
        ax.set_xlabel("Tipo de estación")
        ax.set_ylabel("Promedio de PM10 (µg/m³)")
        st.pyplot(fig)
        plt.close(fig)

# Validación estadística (prueba t)
st.header("Validación estadística")
st.write(
    "¿La contaminación promedio es realmente distinta entre los dos tipos de "
    "estación? Esta comparación usa el rango de años elegido, sin importar el "
    "filtro de tipo de estación."
)

grupos = df_anio["Tipo de Estación"].value_counts()
grupos = grupos[grupos >= 2].index[:2].tolist()

if len(grupos) < 2:
    st.info("Con el rango de años elegido no hay suficientes datos de dos tipos de estación.")
else:
    g1 = df_anio.loc[df_anio["Tipo de Estación"] == grupos[0], "Promedio"]
    g2 = df_anio.loc[df_anio["Tipo de Estación"] == grupos[1], "Promedio"]
    t_stat, p_valor = stats.ttest_ind(g1, g2, equal_var=False)

    m1, m2 = g1.mean(), g2.mean()
    k1, k2, k3 = st.columns(3)
    k1.metric(f"Estación {grupos[0]} (µg/m³)", f"{m1:.1f}")
    k2.metric(f"Estación {grupos[1]} (µg/m³)", f"{m2:.1f}")
    k3.metric("Diferencia (µg/m³)", f"{abs(m1 - m2):.1f}")

    mayor = grupos[0] if m1 > m2 else grupos[1]
    if p_valor < 0.05:
        st.success(
            f"Sí hay una diferencia real. Las estaciones de tipo **{mayor}** "
            f"registran en promedio más PM10. Es muy poco probable que esta "
            f"diferencia sea producto del azar."
        )
    else:
        st.info(
            "No hay evidencia suficiente de que los dos tipos de estación "
            "midan niveles distintos. La diferencia observada puede deberse al azar."
        )
    st.caption(
        f"Detalle técnico: prueba t para muestras independientes (Welch), "
        f"t = {t_stat:.2f}, p = {p_valor:.4f}, nivel de significancia 0.05."
    )

# Hallazgos
st.header("Hallazgos")
st.caption("Esta sección resume todos los datos, sin importar los filtros elegidos.")

st.subheader("¿Qué analicé?")
st.write(
    "Revisé las mediciones anuales de PM10 en estaciones de monitoreo del aire de "
    "Colombia, entre 2011 y 2025. El PM10 son partículas muy pequeñas de polvo y humo "
    "que se respiran. Analicé más de 4.000 registros, cada uno es el promedio de un "
    "año en una estación, y comparé dos tipos de estación: fijas e indicativas."
)

st.subheader("¿Qué encontré?")
st.markdown(
    "- **El aire ha mejorado con los años.** El promedio pasó de más de 40 a menos de "
    "30 unidades en los últimos años.\n"
    "- **Las estaciones fijas registran más contaminación** que las indicativas.\n"
    "- **Donde el promedio es alto, también suelen ser peores los días más "
    "contaminados.** Es una relación clara, pero no perfecta: algunas estaciones con "
    "promedio moderado igual tienen días muy malos.\n"
    "- **La gran mayoría de los registros (82 %) está en un nivel moderado**, por "
    "encima de lo que recomienda la OMS, aunque dentro del límite anual de Colombia."
)

col_h1, col_h2 = st.columns(2)

with col_h1:
    fig, ax = plt.subplots(figsize=(6, 4))
    tend_total = df.groupby("Año")["Promedio"].mean()
    ax.plot(tend_total.index, tend_total.values, marker="o")
    ax.set_title("El aire ha mejorado con los años")
    ax.set_xlabel("Año")
    ax.set_ylabel("Nivel promedio de PM10 (µg/m³)")
    ax.grid(True, alpha=0.3)
    st.pyplot(fig)
    plt.close(fig)

with col_h2:
    fig, ax = plt.subplots(figsize=(6, 4))
    por_tipo = df.groupby("Tipo de Estación")["Promedio"].mean()
    sns.barplot(x=por_tipo.index, y=por_tipo.values, ax=ax)
    ax.set_title("Las estaciones fijas registran más PM10")
    ax.set_xlabel("Tipo de estación")
    ax.set_ylabel("Nivel promedio de PM10 (µg/m³)")
    st.pyplot(fig)
    plt.close(fig)

st.subheader("¿Qué significa?")
st.write(
    "La contaminación por partículas baja con el tiempo, pero la mayoría de las "
    "estaciones sigue por encima de lo que la OMS considera ideal para la salud. Que "
    "las estaciones fijas midan más no prueba que ese tipo de estación cause más "
    "contaminación: puede deberse a dónde están ubicadas. Del mismo modo, un promedio "
    "alto y días muy malos suelen aparecer juntos, pero uno no causa al otro."
)

st.subheader("¿Qué se recomendaría?")
st.markdown(
    "- Dar prioridad al seguimiento de las estaciones con promedio alto, porque ahí es "
    "más probable encontrar los peores días.\n"
    "- No mirar solo el promedio: conviene revisar también los días más "
    "contaminados, que son los que más afectan la salud.\n"
    "- Mantener las medidas que han reducido la contaminación y apuntar a bajar del "
    "nivel moderado hacia el nivel bajo."
)
