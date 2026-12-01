import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report
)
from config import VARIABLES, SEMILLA

def ejecutar_random_forest(datos):
    print("\n" + "=" * 65)
    print("ACTIVIDAD 2: RANDOM FOREST")
    print("=" * 65)

    X = datos[VARIABLES]
    y = datos["retraso"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEMILLA, stratify=y
    )

    print("Entrenamiento:", len(X_train))
    print("Prueba:", len(X_test))

    modelo_rf = RandomForestClassifier(
        n_estimators=100,
        max_depth=18,
        min_samples_split=10,
        min_samples_leaf=5,
        class_weight="balanced",
        random_state=SEMILLA,
        n_jobs=-1
    )

    print("\nENTRENANDO MODELO...")
    modelo_rf.fit(X_train, y_train)

    predicciones = modelo_rf.predict(X_test)

    print("\nRESULTADOS RANDOM FOREST")
    print("Accuracy:", accuracy_score(y_test, predicciones))
    print("Precision:", precision_score(y_test, predicciones, zero_division=0))
    print("Recall:", recall_score(y_test, predicciones, zero_division=0))
    print("F1-score:", f1_score(y_test, predicciones, zero_division=0))
    print("\nREPORTE:\n", classification_report(y_test, predicciones, zero_division=0))

    # Matriz de confusion mejorada con Seaborn
    matriz = confusion_matrix(y_test, predicciones, labels=[0, 1])
    plt.figure(figsize=(7, 5))
    sns.heatmap(
        matriz, annot=True, fmt="d", cmap="Blues",
        xticklabels=["A tiempo", "Retrasado"],
        yticklabels=["A tiempo", "Retrasado"]
    )
    plt.title("Matriz de Confusion - Random Forest")
    plt.xlabel("Prediccion")
    plt.ylabel("Valor real")
    plt.tight_layout()
    plt.savefig("resultados/matriz_confusion.png")
    plt.close()

    # Importancia de variables
    importancias = pd.DataFrame({
        "variable": VARIABLES,
        "importancia": modelo_rf.feature_importances_
    }).sort_values("importancia", ascending=False)

    print("\nIMPORTANCIA DE VARIABLES:")
    print(importancias)
    importancias.to_csv("resultados/importancia_variables.csv", index=False)

    joblib.dump(modelo_rf, "modelos/random_forest.joblib")