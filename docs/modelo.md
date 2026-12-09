# Solución del modelo

## Datos y variables

La preparación genera `train_limpio.npz`, `test_limpio.npz` y `static_limpio.npz`. La entrada GFS tiene forma `(horas, 17, 13, 4)` y la salida WRF `(horas, 70, 35, 4)`. Las variables y unidades son humedad relativa RH (%), temperatura T (K), viento U (m/s) y viento V (m/s). La topografía usa DEM, pendiente y elevación relativa.

## Arquitectura y entrenamiento

La corrida configurada usa ventanas temporales de 4 horas. Se entrena un DownscaleNetV2 y cinco U-Net V2 de tres niveles, con bloques residuales, atención espacial en el bottleneck y conexiones skip. La red predice anomalías respecto a la climatología horaria; la salida física se reconstruye como `CLIM + anomalía * ASD`. El viento adicional es una feature derivada de U y V, no una salida objetivo.

Los cinco pesos de U-Net se promedian. Luego se mezcla ese promedio con el CNN usando un alpha por variable, buscado en la validación temporal de junio. Se limita RH a [0,100]. El notebook original guardaba scores y alphas incompatibles entre celdas; por eso no se publica un score como resultado confirmado. Debe registrarse el valor impreso por una ejecución completa con los datos limpios actuales.

## App

El notebook `notebooks/starter-notebook-hackathon-con-mejoras-en-los-mod.ipynb` exporta seis modelos ONNX y un manifest en `inti-modelo-onnx.zip`. La interfaz web acepta ese bundle, `test_limpio.npz` y `sample_submission.csv`; ejecuta inferencia en el navegador y conserva las filas/IDs de la plantilla Kaggle.
