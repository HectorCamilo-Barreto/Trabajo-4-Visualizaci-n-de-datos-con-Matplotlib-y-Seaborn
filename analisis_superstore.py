# ==============================================================================
# ANÁLISIS Y VISUALIZACIÓN DE DATOS - SUPERSTORE DATASET 2012
# Librerías: pandas, matplotlib, seaborn
# ==============================================================================

import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns

# Configuración general de estilo para todos los gráficos
sns.set_theme(style="whitegrid")
plt.rcParams["figure.dpi"] = 100

# ==============================================================================
# 1. CARGA DEL DATASET
# ==============================================================================
# El fichero usa codificación latin1 (típico en datasets Superstore, con
# caracteres de mercados internacionales), por lo que se especifica explícitamente.
df = pd.read_csv("superstore_dataset2012.csv", encoding="latin1")

print("=" * 70)
print("EXPLORACIÓN INICIAL DEL DATASET")
print("=" * 70)
print(f"\nDimensiones: {df.shape[0]} filas x {df.shape[1]} columnas\n")
print("Tipos de datos:")
print(df.dtypes)
print("\nValores nulos por columna:")
print(df.isnull().sum()[df.isnull().sum() > 0])
print("\nEstadísticas descriptivas de variables numéricas clave:")
print(df[["Sales", "Profit", "Discount", "Quantity", "Shipping Cost"]].describe())

# ==============================================================================
# 2. LIMPIEZA Y TRANSFORMACIÓN
# ==============================================================================
# 'Postal Code' tiene muchos nulos porque gran parte de las ventas son
# internacionales (fuera de EE.UU.), donde ese campo no aplica. No se imputa:
# se deja como está porque no afecta a las variables que vamos a analizar.

# Convertimos las fechas de texto a tipo datetime.
# "Order Date" usa formato M/D/AAAA de forma consistente.
df["Order Date"] = pd.to_datetime(df["Order Date"], format="%m/%d/%Y")

# "Ship Date" mezcla dos formatos según el separador: "M/D/AAAA" (con "/")
# y "D-M-AAAA" (con "-"). Los parseamos por separado según el separador usado
# y luego combinamos el resultado.
ship_raw = df["Ship Date"].astype(str)
es_barra = ship_raw.str.contains("/")
ship_parsed = pd.Series(index=df.index, dtype="datetime64[ns]")
ship_parsed[es_barra] = pd.to_datetime(ship_raw[es_barra], format="%m/%d/%Y")
ship_parsed[~es_barra] = pd.to_datetime(ship_raw[~es_barra], format="%d-%m-%Y")
df["Ship Date"] = ship_parsed

# Creamos columnas auxiliares de año y mes para el análisis temporal
df["Order Year"] = df["Order Date"].dt.year
df["Order Month"] = df["Order Date"].dt.to_period("M").astype(str)

print("\nRango de fechas de pedidos:", df["Order Date"].min(), "a", df["Order Date"].max())

# Paleta de colores coherente para todo el análisis
palette = "viridis"
category_colors = sns.color_palette("Set2", n_colors=df["Category"].nunique())

# ==============================================================================
# 3. VISUALIZACIÓN UNIVARIANTE CON MATPLOTLIB - Histograma de Ventas
# ==============================================================================
fig1, ax1 = plt.subplots(figsize=(8, 5))
ax1.hist(df["Sales"], bins=40, color="#4C72B0", edgecolor="white", range=(0, 2000))
ax1.set_title("Distribución de las Ventas por Pedido", fontsize=13, fontweight="bold")
ax1.set_xlabel("Ventas ($)")
ax1.set_ylabel("Frecuencia (número de pedidos)")
ax1.xaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))
plt.tight_layout()
plt.savefig("01_histograma_ventas.png")
plt.close()
# CONCLUSIÓN: La distribución está fuertemente sesgada a la derecha: la mayoría
# de los pedidos generan ventas bajas (por debajo de 250$), y solo unos pocos
# pedidos grandes superan los 1000$. Esto es típico en retail: muchas compras
# pequeñas y pocas compras grandes que elevan la media por encima de la mediana.

# ==============================================================================
# 4. VISUALIZACIÓN UNIVARIANTE CON SEABORN - Boxplot de Beneficio por Categoría
# ==============================================================================
fig2, ax2 = plt.subplots(figsize=(8, 5))
sns.boxplot(data=df, x="Category", y="Profit", hue="Category",
            palette=category_colors, ax=ax2, legend=False, showfliers=False)
ax2.set_title("Distribución del Beneficio por Categoría de Producto", fontsize=13, fontweight="bold")
ax2.set_xlabel("Categoría")
ax2.set_ylabel("Beneficio ($)")
ax2.axhline(0, color="red", linestyle="--", linewidth=1, alpha=0.6)
plt.tight_layout()
plt.savefig("02_boxplot_beneficio_categoria.png")
plt.close()
# CONCLUSIÓN: "Technology" tiende a tener beneficios medios más altos y una
# dispersión mayor, mientras que "Furniture" muestra un rango más estrecho y
# beneficios cercanos a cero (línea roja), sugiriendo márgenes ajustados en
# esa categoría. Se han ocultado los outliers extremos para apreciar mejor
# la caja central.

# ==============================================================================
# 5. VISUALIZACIÓN BIVARIANTE CON MATPLOTLIB - Dispersión Ventas vs Beneficio
# ==============================================================================
fig3, ax3 = plt.subplots(figsize=(8, 5))
scatter = ax3.scatter(df["Sales"], df["Profit"], c=df["Discount"],
                       cmap="coolwarm", alpha=0.6, s=20)
ax3.set_title("Relación entre Ventas y Beneficio (color = Descuento)", fontsize=13, fontweight="bold")
ax3.set_xlabel("Ventas ($)")
ax3.set_ylabel("Beneficio ($)")
ax3.axhline(0, color="black", linewidth=0.8)
cbar = plt.colorbar(scatter, ax=ax3)
cbar.set_label("Descuento aplicado")
plt.tight_layout()
plt.savefig("03_scatter_ventas_beneficio.png")
plt.close()
# CONCLUSIÓN: Existe una relación positiva general entre ventas y beneficio,
# pero los puntos con descuentos altos (tonos rojos) se concentran en la zona
# de beneficio negativo o bajo, lo que indica que los descuentos elevados
# están erosionando la rentabilidad de los pedidos con mayores ventas.

# ==============================================================================
# 6. VISUALIZACIÓN BIVARIANTE CON SEABORN - Regplot Ventas vs Beneficio
# ==============================================================================
fig4, ax4 = plt.subplots(figsize=(8, 5))
sns.regplot(data=df[df["Sales"] < 2000], x="Sales", y="Profit",
            scatter_kws={"alpha": 0.3, "color": "#55A868", "s": 15},
            line_kws={"color": "darkred"}, ax=ax4)
ax4.set_title("Ventas vs Beneficio con Línea de Regresión", fontsize=13, fontweight="bold")
ax4.set_xlabel("Ventas ($)")
ax4.set_ylabel("Beneficio ($)")
plt.tight_layout()
plt.savefig("04_regplot_ventas_beneficio.png")
plt.close()
# CONCLUSIÓN: La línea de regresión confirma una tendencia positiva moderada:
# a mayor venta, mayor beneficio esperado, aunque con una dispersión
# considerable, lo que sugiere que otros factores (descuento, categoría,
# costes de envío) también influyen fuertemente en la rentabilidad final.

# ==============================================================================
# 7. VISUALIZACIÓN MULTIVARIANTE CON SEABORN - Heatmap de Correlación
# ==============================================================================
fig5, ax5 = plt.subplots(figsize=(7, 6))
numeric_cols = ["Sales", "Quantity", "Discount", "Profit", "Shipping Cost"]
corr_matrix = df[numeric_cols].corr()
sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdBu_r", center=0,
            square=True, linewidths=0.5, ax=ax5, cbar_kws={"label": "Coeficiente de correlación"})
ax5.set_title("Matriz de Correlación entre Variables Numéricas", fontsize=13, fontweight="bold")
plt.tight_layout()
plt.savefig("05_heatmap_correlacion.png")
plt.close()
# CONCLUSIÓN: "Sales" y "Shipping Cost" muestran una correlación positiva
# notable (los pedidos más grandes cuestan más enviarlos). "Discount" tiene
# una correlación negativa con "Profit", confirmando que los descuentos
# reducen el margen. "Quantity" apenas se correlaciona con el beneficio.

# ==============================================================================
# 8. FIGURA CON MÚLTIPLES SUBPLOTS (4 visualizaciones combinadas)
# ==============================================================================
fig6, axes = plt.subplots(2, 2, figsize=(14, 10))
fig6.suptitle("Panel de Análisis de Ventas - Superstore Dataset 2012", fontsize=16, fontweight="bold")

# --- Subplot 1: Barras - Ventas totales por Categoría (Matplotlib) ---
ventas_categoria = df.groupby("Category")["Sales"].sum().sort_values(ascending=False)
axes[0, 0].bar(ventas_categoria.index, ventas_categoria.values, color=category_colors)
axes[0, 0].set_title("Ventas Totales por Categoría")
axes[0, 0].set_xlabel("Categoría")
axes[0, 0].set_ylabel("Ventas Totales ($)")
axes[0, 0].yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

# --- Subplot 2: Violinplot - Descuento por Segmento (Seaborn) ---
sns.violinplot(data=df, x="Segment", y="Discount", hue="Segment",
                palette="pastel", ax=axes[0, 1], legend=False)
axes[0, 1].set_title("Distribución del Descuento por Segmento")
axes[0, 1].set_xlabel("Segmento")
axes[0, 1].set_ylabel("Descuento")

# --- Subplot 3: Línea temporal - Evolución mensual de ventas (Matplotlib) ---
ventas_mensuales = df.groupby(df["Order Date"].dt.to_period("M"))["Sales"].sum()
axes[1, 0].plot(ventas_mensuales.index.astype(str), ventas_mensuales.values,
                 marker="o", color="#C44E52", linewidth=1.5, markersize=4)
axes[1, 0].set_title("Evolución Mensual de Ventas (2012)")
axes[1, 0].set_xlabel("Mes")
axes[1, 0].set_ylabel("Ventas Totales ($)")
axes[1, 0].tick_params(axis="x", rotation=45)
axes[1, 0].yaxis.set_major_formatter(mticker.StrMethodFormatter("${x:,.0f}"))

# --- Subplot 4: Barras agrupadas - Beneficio medio por Categoría y Segmento (Seaborn) ---
sns.barplot(data=df, x="Category", y="Profit", hue="Segment",
            palette="Set2", ax=axes[1, 1], errorbar=None)
axes[1, 1].set_title("Beneficio Medio por Categoría y Segmento")
axes[1, 1].set_xlabel("Categoría")
axes[1, 1].set_ylabel("Beneficio Medio ($)")
axes[1, 1].legend(title="Segmento", fontsize=8)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("06_panel_subplots.png", bbox_inches="tight")
plt.close()
# CONCLUSIÓN GENERAL DEL PANEL:
# - Technology genera las mayores ventas totales, seguida de Furniture y Office Supplies.
# - El segmento Home Office tiende a mostrar descuentos algo más concentrados en valores bajos.
# - Las ventas mensuales muestran picos hacia fin de año, sugiriendo estacionalidad
#   (posible efecto de campañas de fin de año/Black Friday).
# - El beneficio medio varía notablemente según la combinación categoría/segmento,
#   siendo Furniture-Consumer una de las combinaciones con menor rentabilidad media.

print("\n" + "=" * 70)
print("Todas las visualizaciones se han guardado correctamente como archivos PNG.")
print("=" * 70)
