import matplotlib.pyplot as plt
import joblib
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from config import VARIABLES, SEMILLA, RUTA_SEGMENTADOS

def ejecutar_kmeans(datos):
    print("\n" + "=" * 65)
    print("ACTIVIDAD 3: K-MEANS")
    print("=" * 65)

    X_kmeans = datos[VARIABLES]

    escalador = StandardScaler()
    X_escalado = escalador.fit_transform(X_kmeans)

    modelo_kmeans = KMeans(n_clusters=3, random_state=SEMILLA, n_init=10)
    datos["cluster"] = modelo_kmeans.fit_predict(X_escalado)

    print("\nCANTIDAD POR CLUSTER:")
    print(datos["cluster"].value_counts().sort_index())

    perfil = datos.groupby("cluster")[VARIABLES + ["retraso"]].mean()
    perfil["porcentaje_retrasos"] = datos.groupby("cluster")["retraso"].mean() * 100

    print("\nPERFILES DE CLUSTERS:")
    print(perfil)
    perfil.to_csv("resultados/perfil_clusters.csv")

    # Grafica de dispersion
    muestra = datos.sample(15000, random_state=SEMILLA)
    plt.figure(figsize=(9, 6))
    plt.scatter(
        muestra["distancia_km"], muestra["peso_kg"],
        c=muestra["cluster"], cmap="viridis", alpha=0.5
    )
    plt.xlabel("Distancia km")
    plt.ylabel("Peso kg")
    plt.title("Segmentacion de envios (K-Means)")
    plt.colorbar(label="Cluster")
    plt.savefig("resultados/segmentacion_kmeans.png")
    plt.close()

    joblib.dump(modelo_kmeans, "modelos/kmeans.joblib")
    joblib.dump(escalador, "modelos/escalador.joblib")
    datos.to_csv(RUTA_SEGMENTADOS, index=False)

    return datos