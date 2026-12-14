"""Interfaz web (Gradio) para clasificar especies de árboles a partir de una foto de su corteza.

Usa el modelo YOLO26n-cls entrenado en Colab y exportado a NCNN (se ejecuta en CPU).

Ejecución: uv run aplicacion/app_gradio.py
"""

import os

import gradio as gr
import ncnn
import numpy as np
import yaml
from PIL import Image

carpeta_script = os.path.dirname(os.path.abspath(__file__))
ruta_modelo = os.path.join(carpeta_script, "..", "resultados", "modelo_barkvn", "best_ncnn_model")
cantidad_top = 5


def cargar_modelo(ruta_modelo):
    """Carga la red NCNN y lee de metadata.yaml los nombres de las especies y el tamaño de entrada."""
    red = ncnn.Net()
    red.load_param(os.path.join(ruta_modelo, "model.ncnn.param"))  # arquitectura
    red.load_model(os.path.join(ruta_modelo, "model.ncnn.bin"))    # pesos
    with open(os.path.join(ruta_modelo, "metadata.yaml"), encoding="utf-8") as archivo:
        metadatos = yaml.safe_load(archivo)
    nombres_especies = metadatos["names"]  # {0: "acacia", 1: ..., 49: ...}
    tamano_entrada = metadatos["imgsz"][0]  # 224
    return red, nombres_especies, tamano_entrada


red, nombres_especies, tamano_entrada = cargar_modelo(ruta_modelo)


def preprocesar(imagen_rgb, tamano):
    """Prepara la imagen igual que Ultralytics en el entrenamiento.

    1. Escala la imagen para que su lado corto mida 'tamano' píxeles.
    2. Recorta el cuadrado central de tamano x tamano.
    3. Pasa los valores de 0-255 a 0-1.
    4. Reordena de (alto, ancho, canal) a (canal, alto, ancho), que es lo que espera la red.
    """
    imagen = Image.fromarray(imagen_rgb).convert("RGB")
    ancho, alto = imagen.size
    escala = tamano / min(ancho, alto)
    imagen = imagen.resize((round(ancho * escala), round(alto * escala)), Image.BILINEAR)

    ancho, alto = imagen.size
    izquierda = (ancho - tamano) // 2
    arriba = (alto - tamano) // 2
    imagen = imagen.crop((izquierda, arriba, izquierda + tamano, arriba + tamano))

    arreglo = np.asarray(imagen, dtype=np.float32) / 255.0
    return np.ascontiguousarray(arreglo.transpose(2, 0, 1))


def clasificar_imagen(imagen_rgb):
    """Devuelve un diccionario {especie: probabilidad} con todas las especies."""
    if imagen_rgb is None:
        gr.Warning("Primero suba una imagen de corteza.")
        return None
    entrada = preprocesar(imagen_rgb, tamano_entrada)

    extractor = red.create_extractor()
    extractor.input("in0", ncnn.Mat(entrada))
    _, salida = extractor.extract("out0")
    probabilidades = np.array(salida).flatten()  # la red ya aplica softmax

    resultado = {}
    for indice, probabilidad in enumerate(probabilidades):
        resultado[nombres_especies[indice]] = float(probabilidad)
    return resultado


def crear_interfaz():
    """Construye la interfaz de Gradio."""
    interfaz = gr.Interface(
        fn=clasificar_imagen,
        inputs=gr.Image(type="numpy", label="Foto de corteza"),
        outputs=gr.Label(num_top_classes=cantidad_top, label="Especies más probables"),
        title="Clasificador de especies de árboles por su corteza",
        flagging_mode="never",
        submit_btn="Clasificar",
        clear_btn="Limpiar",
    )
    return interfaz


def principal():
    interfaz = crear_interfaz()
    interfaz.launch()


if __name__ == "__main__":
    principal()
