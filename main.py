from config import EJECUTAR_CNN, inicializar_entorno
from generador_datos import generar_datos
from modelo_rf import ejecutar_random_forest
from modelo_kmeans import ejecutar_kmeans
from modelo_cnn import ejecutar_cnn
from verificacion import verificar_sistema

def main():
    print("=" * 65)
    print("SISTEMA INTELIGENTE DE LOGISTICA (VERSION MODULAR)")
    print("LOGISTICA MEXICANA S.A. DE C.V.")
    print("=" * 65)

    inicializar_entorno()

    # 1. Generacion de datos
    datos = generar_datos()

    # 2. Aprendizaje Supervisado (Random Forest)
    ejecutar_random_forest(datos)

    # 3. Aprendizaje No Supervisado (K-Means)
    datos = ejecutar_kmeans(datos)

    # 4. Aprendizaje Profundo (CNN)
    if EJECUTAR_CNN:
        ejecutar_cnn()

    # 5. Verificacion
    verificar_sistema(datos)

    print("\nPROYECTO FINALIZADO.")

if __name__ == "__main__":
    main()