"""Script para entrenar y ajustar hiperparámetros del modelo de predicción de calidad de vino."""

import pandas as pd
import pickle
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def load_data():
    """Carga el dataset de calidad de vino tinto."""
    url = "http://archive.ics.uci.edu/ml/machine-learning-databases/wine-quality/winequality-red.csv"
    df = pd.read_csv(url, sep=";")
    
    y = df["quality"]
    x = df.copy()
    x.pop("quality")
    
    return x, y


def make_train_test_split(x, y):
    """Divide los datos en conjuntos de entrenamiento y prueba."""
    (x_train, x_test, y_train, y_test) = train_test_split(
        x,
        y,
        test_size=0.25,
        random_state=0,
    )
    return x_train, x_test, y_train, y_test


def train_and_tune_model(x_train, y_train):
    """Entrena y ajusta hiperparámetros del modelo."""
    
    # Crear pipeline con escalado y modelo
    pipeline = Pipeline([
        ('scaler', StandardScaler()),
        ('regressor', GradientBoostingRegressor(random_state=0))
    ])
    
    # Definir grid de hiperparámetros
    param_grid = {
        'regressor__n_estimators': [100, 200, 300],
        'regressor__learning_rate': [0.05, 0.1, 0.15],
        'regressor__max_depth': [3, 4, 5],
        'regressor__min_samples_split': [2, 5],
        'regressor__min_samples_leaf': [1, 2],
        'regressor__subsample': [0.8, 1.0]
    }
    
    # Realizar búsqueda de hiperparámetros
    grid_search = GridSearchCV(
        pipeline,
        param_grid,
        cv=5,
        scoring='r2',
        n_jobs=-1,
        verbose=2
    )
    
    print("Iniciando búsqueda de hiperparámetros...")
    grid_search.fit(x_train, y_train)
    
    print(f"\nMejores parámetros encontrados:")
    print(grid_search.best_params_)
    print(f"\nMejor score de validación cruzada (R²): {grid_search.best_score_:.4f}")
    
    return grid_search.best_estimator_


def evaluate_model(estimator, x_test, y_test):
    """Evalúa el modelo en el conjunto de prueba."""
    y_pred = estimator.predict(x_test)
    
    mse = mean_squared_error(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)
    
    print(f"\nMétricas en conjunto de prueba:")
    print(f"MSE: {mse:.4f}")
    print(f"MAE: {mae:.4f}")
    print(f"R²: {r2:.4f}")
    
    return mse, mae, r2


def save_model(estimator, filename="estimator.pickle"):
    """Guarda el modelo entrenado."""
    with open(filename, "wb") as file:
        pickle.dump(estimator, file)
    print(f"\nModelo guardado en {filename}")


def main():
    """Función principal."""
    print("Cargando datos...")
    x, y = load_data()
    
    print("Dividiendo datos en train/test...")
    x_train, x_test, y_train, y_test = make_train_test_split(x, y)
    
    print(f"Tamaño del conjunto de entrenamiento: {len(x_train)}")
    print(f"Tamaño del conjunto de prueba: {len(x_test)}")
    
    # Entrenar y ajustar modelo
    best_estimator = train_and_tune_model(x_train, y_train)
    
    # Evaluar modelo
    mse, mae, r2 = evaluate_model(best_estimator, x_test, y_test)
    
    # Verificar si cumple con el requisito
    if r2 > 0.3450:
        print(f"\n✓ El modelo cumple con el requisito (R² = {r2:.4f} > 0.3450)")
    else:
        print(f"\n✗ El modelo NO cumple con el requisito (R² = {r2:.4f} <= 0.3450)")
    
    # Guardar modelo
    save_model(best_estimator)
    
    print("\n¡Proceso completado!")


if __name__ == "__main__":
    main()

