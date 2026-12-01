from config import TOTAL_ENVIOS

def verificar_sistema(datos):
    print("\n" + "=" * 65)
    print("VERIFICACION GENERAL")
    print("=" * 65)

    print("Total de registros:", len(datos))
    print("Columnas:", list(datos.columns))
    print("Valores nulos:", datos.isnull().sum().sum())
    print("Cantidad de clusters:", datos["cluster"].nunique())

    assert len(datos) == TOTAL_ENVIOS, "Error en el total de registros"
    assert datos.isnull().sum().sum() == 0, "Existen valores nulos"
    assert datos["cluster"].nunique() == 3, "Cantidad de clusters incorrecta"
    assert datos["retraso"].isin([0, 1]).all(), "Valores invalidos en retraso"

    print("\nTODAS LAS VALIDACIONES FUERON CORRECTAS.")