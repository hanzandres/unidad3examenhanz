import numpy as np
import pandas as pd
from config import TOTAL_ENVIOS, RUTA_DATOS

def generar_datos():
    print("\nGENERANDO DATOS DE ENVIOS...")

    distancia_km = np.random.uniform(1, 1500, TOTAL_ENVIOS)
    peso_kg = np.random.uniform(0.1, 40, TOTAL_ENVIOS)
    trafico = np.random.randint(1, 11, TOTAL_ENVIOS)
    preparacion_horas = np.random.uniform(0.1, 12, TOTAL_ENVIOS)
    paquetes = np.random.randint(1, 21, TOTAL_ENVIOS)

    puntuacion = (
        -3.8
        + 0.85 * (distancia_km / 100)
        + 0.32 * (trafico - 5)
        + 0.55 * (preparacion_horas - 2)
        + 0.08 * ((peso_kg - 20) / 5)
        + 0.18 * (paquetes - 2)
    )

    probabilidad = 1 / (1 + np.exp(-puntuacion))
    retraso = (np.random.random(TOTAL_ENVIOS) < probabilidad).astype(int)

    datos = pd.DataFrame({
        "distancia_km": distancia_km,
        "peso_kg": peso_kg,
        "trafico": trafico,
        "preparacion_horas": preparacion_horas,
        "paquetes": paquetes,
        "retraso": retraso
    })

    print("\nPRIMEROS REGISTROS:")
    print(datos.head())
    print("\nDISTRIBUCION DE RETRASOS:")
    print(datos["retraso"].value_counts())

    datos.to_csv(RUTA_DATOS, index=False)
    print("\nDATOS GENERADOS:", len(datos))
    
    return datos