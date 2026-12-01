import os
import numpy as np
import torch

TOTAL_ENVIOS = 1_000_000
EJECUTAR_CNN = True
SEMILLA = 42

VARIABLES = [
    "distancia_km",
    "peso_kg",
    "trafico",
    "preparacion_horas",
    "paquetes"
]

RUTA_DATOS = "datos/envios_logistica.csv"
RUTA_SEGMENTADOS = "resultados/envios_segmentados.csv"

def inicializar_entorno():
    np.random.seed(SEMILLA)
    torch.manual_seed(SEMILLA)
    os.makedirs("datos", exist_ok=True)
    os.makedirs("modelos", exist_ok=True)
    os.makedirs("resultados", exist_ok=True)