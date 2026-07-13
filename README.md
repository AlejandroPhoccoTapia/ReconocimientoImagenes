# ReconocimientoImagenes

Proyecto en Python con OpenCV para reconocer y clasificar objetos en imagenes.

El programa principal es `src/object_classifier.py`. Clasifica objetos simples por:

- Forma: circulo, cuadrado, rectangulo, triangulo, pentagono u objeto irregular.
- Color: rojo, verde, azul, amarillo, naranja o morado.

## Instalacion

Ejecuta esto una sola vez:

```powershell
python -m pip install -r requirements.txt
```

## Probar con la imagen de ejemplo

Primero genera la imagen de prueba:

```powershell
python src\generate_sample.py
```

Luego procesa esa imagen:

```powershell
python src\object_classifier.py --image data\sample_objects.png --output output\sample_detected.png
```

El resultado se guarda en:

```text
output\sample_detected.png
```

## Usar tu propia imagen

Coloca tu imagen dentro del proyecto, por ejemplo en `data\foto.jpg`, y ejecuta:

```powershell
python src\object_classifier.py --image data\foto.jpg --output output\foto_detectada.png
```

Tambien puedes usar una ruta completa:

```powershell
python src\object_classifier.py --image C:\Users\Diego\Pictures\foto.jpg --output output\resultado.png
```

## Cambiar sensibilidad

Si detecta objetos pequenos que no quieres, sube `--min-area`:

```powershell
python src\object_classifier.py --image data\foto.jpg --output output\resultado.png --min-area 1500
```

Si no detecta algunos objetos pequenos, baja `--min-area`:

```powershell
python src\object_classifier.py --image data\foto.jpg --output output\resultado.png --min-area 500
```

## Que hace el programa

1. Lee la imagen con `cv2.imread`.
2. Redimensiona la imagen para procesarla mejor.
3. Aplica desenfoque gaussiano para reducir ruido.
4. Convierte la imagen de BGR a HSV.
5. Crea mascaras por color con `cv2.inRange`.
6. Limpia la mascara con operaciones morfologicas.
7. Encuentra contornos con `cv2.findContours`.
8. Clasifica la forma usando vertices y circularidad.
9. Clasifica el color dominante.
10. Guarda una nueva imagen con contornos, cajas y etiquetas.

## Archivos principales

- `src/object_classifier.py`: programa principal para imagenes.
- `src/generate_sample.py`: genera una imagen de prueba.
- `data\sample_objects.png`: imagen de ejemplo.
- `output\sample_detected.png`: resultado de ejemplo.
