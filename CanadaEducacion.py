
# Importar librerías necearias
import numpy as np
import pandas as pd
import streamlit as st # Added: Streamlit import was missing

# Insertamos título
st.write(''' # ODS 4 Educaion de calidad ''')

# Insertamos una imagen
st.image("educacion_canada.png") # Corrected: Changed file extension from .ppg to .png

# Definimos cómo ingresará los datos el usuario
# Usaremos un deslizador
st.sidebar.header("Parámetro")
# Definimos los parámetros de nuestro deslizador:

input = st.sidebar.slider("Inversion por alumno", 12000, 25000)

# Cargamos el archivo con los datos (.csv)
df =  pd.read_csv('ODS4Canada.csv', encoding='latin-1')
# Seleccionamos las variables
X = df[['Inversion por alumno']]
y = df['Porcentaje de terminacion']

# Creamos y entrenamos el modelo
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression

LR = LinearRegression()
LR.fit(X,y)

# Hacemos la predicción con el modelo y la temperatura seleccionada por el usuario
b1 = LR.coef_
b0 = LR.intercept_
prediccion = b0 + b1[0]*input
r2_score = LR.score(X, y)

# Presentamos loa resultados
st.subheader('Porcentaje de terminacion de preparatoria')
st.write(f'El porcentaje de terminacion de preparatoria es: {prediccion}')
st.write(f'El R^2 score del modelo es: {r2_score:.2f}')
