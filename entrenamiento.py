import pandas as pd
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
import pickle
import os

print("🚀 Iniciando entrenamiento rápido del modelo...")

# ========================
# 1️⃣ Cargar y muestrear datos
# ========================
df = pd.read_csv("bank-full.csv", sep=';')
print(f" Archivo cargado: {df.shape[0]} filas, {df.shape[1]} columnas")

# Tomar solo una muestra de 20,000 filas (ajustable)
df_sample = df.sample(n=20000, random_state=42).reset_index(drop=True)
print(" Usando muestra de 20,000 registros para entrenamiento.")

# ========================
# 2️⃣ Codificar variables categóricas
# ========================
label_encoders = {}
for col in df_sample.select_dtypes(include=['object']).columns:
    le = LabelEncoder()
    df_sample[col] = le.fit_transform(df_sample[col])
    label_encoders[col] = le

# ========================
# 3️⃣ Separar X e y
# ========================
X = df_sample.drop('y', axis=1)
y = df_sample['y']

# ========================
# 4️⃣ Escalar datos
# ========================
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# ========================
# 5️⃣ Dividir datos
# ========================
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.2, random_state=42)

# ========================
# 6️⃣ Entrenar modelo (rápido)
# ========================
svm_model = SVC(kernel='rbf', C=5, gamma='scale', probability=True, random_state=42)
svm_model.fit(X_train, y_train)

# ========================
# 7️⃣ Evaluar
# ========================
y_pred = svm_model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
prec = precision_score(y_test, y_pred)
rec = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)
roc = roc_auc_score(y_test, y_pred)

print("\n Resultados del modelo:")
print(f"Accuracy: {acc*100:.2f}%")
print(f"Precision: {prec*100:.2f}%")
print(f"Recall: {rec*100:.2f}%")
print(f"F1-Score: {f1*100:.2f}%")
print(f"ROC-AUC: {roc*100:.2f}%")

# ========================
# 8️⃣ Guardar archivos .pkl
# ========================
os.makedirs("models", exist_ok=True)
with open("models/modelo_svm.pkl", "wb") as f:
    pickle.dump(svm_model, f)
with open("models/scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)
with open("models/label_encoders.pkl", "wb") as f:
    pickle.dump(label_encoders, f)

print("\n Archivos guardados en carpeta 'models':")
print(" - modelo_svm.pkl")
print(" - scaler.pkl")
print(" - label_encoders.pkl")
print("\n Entrenamiento rápido finalizado.")
