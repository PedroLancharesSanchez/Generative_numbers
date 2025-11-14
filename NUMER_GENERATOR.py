import tkinter as tk
from tkinter import messagebox
from PIL import Image, ImageTk, ImageOps, ImageEnhance, ImageFilter
import numpy as np
import tensorflow as tf
import keras

# ============================================
# CARGAR MODELO DECODER
# ============================================
decoder = keras.models.load_model("decoder.keras", compile=False)
latent_dim = 16  # el que usaste en tu CVAE

# ============================================
# FUNCIÓN PARA GENERAR IMAGEN A PARTIR DE UN NÚMERO
# ============================================
def generar_imagen():
    num_str = entry.get()
    
    # Validaciones básicas
    if not num_str.isdigit():
        messagebox.showerror("Error", "Solo se permiten números enteros positivos.")
        return
    if len(num_str) > 20:
        messagebox.showerror("Error", "Máximo 20 cifras.")
        return

    # Obtener valores de los parámetros desde la interfaz
    try:
        ruido_scale = float(entry_ruido.get())
        upscale_factor = int(entry_upscale.get())
        sharpen_radius = float(entry_radius.get())
        sharpen_percent = int(entry_percent.get())
        sharpen_threshold = int(entry_threshold.get())
    except ValueError:
        messagebox.showerror("Error", "Parámetros inválidos. Revisa que sean números.")
        return

    digits = [int(d) for d in num_str]
    digit_images = []

    # Vector latente base compartido
    base_latent_vector = np.random.normal(size=(1, latent_dim))

    for d in digits:
        # Añadir ruido al vector latente base
        noise = np.random.normal(scale=ruido_scale, size=(1, latent_dim))
        latent_vector = base_latent_vector + noise

        label_cond = np.zeros((1, 10))
        label_cond[0, d] = 1

        img = decoder.predict([latent_vector, label_cond], verbose=0)
        img = img.reshape(28, 28)

        # Recorte horizontal
        cropped_img = img[:, 4:-4]
        digit_images.append(cropped_img)

    # Concatenar horizontalmente
    concat_image = np.hstack(digit_images)
    concat_image = (concat_image * 255).astype(np.uint8)

    # Convertir a PIL
    pil_img = Image.fromarray(concat_image, mode="L")

    # Aumento de contraste
    pil_img = ImageOps.autocontrast(pil_img)
    enhancer = ImageEnhance.Contrast(pil_img)
    pil_img = enhancer.enhance(2.2)

    # Upsampling
    pil_img = pil_img.resize(
        (pil_img.width * upscale_factor, pil_img.height * upscale_factor),
        Image.LANCZOS
    )

    # Filtro de nitidez
    pil_img = pil_img.filter(
        ImageFilter.UnsharpMask(radius=sharpen_radius, percent=sharpen_percent, threshold=sharpen_threshold)
    )

    # Mostrar en Tkinter
    tk_img = ImageTk.PhotoImage(pil_img)
    image_label.config(image=tk_img)
    image_label.image = tk_img

# ============================================
# INTERFAZ TKINTER
# ============================================
root = tk.Tk()
root.title("Generador de Dígitos CVAE")
root.geometry("1000x500")
root.configure(bg="#222222")

title = tk.Label(root, text="Generador de números",
                 font=("Arial", 18, "bold"), bg="#222222", fg="white")
title.pack(pady=10)

frame = tk.Frame(root, bg="#222222")
frame.pack(pady=5)

# Entrada del número
entry_label = tk.Label(frame, text="Introduce un número (máx 20 cifras):",
                       font=("Arial", 12), bg="#222222", fg="white")
entry_label.grid(row=0, column=0, padx=10, pady=3)
entry = tk.Entry(frame, font=("Arial", 16), width=30)
entry.grid(row=0, column=1, padx=10, pady=3)

# Entradas de parámetros
param_frame = tk.Frame(root, bg="#222222")
param_frame.pack(pady=5)

# Ruido
tk.Label(param_frame, text="Ruido vector latente:", font=("Arial", 12), bg="#222222", fg="white").grid(row=0, column=0, padx=5, pady=3)
entry_ruido = tk.Entry(param_frame, font=("Arial", 12), width=5)
entry_ruido.insert(0, "0.5")
entry_ruido.grid(row=0, column=1, padx=5, pady=3)

# Upscale
tk.Label(param_frame, text="Upscale factor:", font=("Arial", 12), bg="#222222", fg="white").grid(row=0, column=2, padx=5, pady=3)
entry_upscale = tk.Entry(param_frame, font=("Arial", 12), width=5)
entry_upscale.insert(0, "5")
entry_upscale.grid(row=0, column=3, padx=5, pady=3)

# Filtro nitidez
tk.Label(param_frame, text="Radius:", font=("Arial", 12), bg="#222222", fg="white").grid(row=1, column=0, padx=5, pady=3)
entry_radius = tk.Entry(param_frame, font=("Arial", 12), width=5)
entry_radius.insert(0, "6")
entry_radius.grid(row=1, column=1, padx=5, pady=3)

tk.Label(param_frame, text="Percent:", font=("Arial", 12), bg="#222222", fg="white").grid(row=1, column=2, padx=5, pady=3)
entry_percent = tk.Entry(param_frame, font=("Arial", 12), width=5)
entry_percent.insert(0, "200")
entry_percent.grid(row=1, column=3, padx=5, pady=3)

tk.Label(param_frame, text="Threshold:", font=("Arial", 12), bg="#222222", fg="white").grid(row=1, column=4, padx=5, pady=3)
entry_threshold = tk.Entry(param_frame, font=("Arial", 12), width=5)
entry_threshold.insert(0, "1")
entry_threshold.grid(row=1, column=5, padx=5, pady=3)

# Botón generar
btn = tk.Button(root, text="Generar Imágenes", font=("Arial", 14, "bold"),
                command=generar_imagen, bg="#00aaee", fg="white",
                width=20)
btn.pack(pady=10)

# Imagen
image_label = tk.Label(root, bg="#222222")
image_label.pack(pady=10)

root.mainloop()
