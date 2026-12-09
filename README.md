# Inti · downscaling meteorológico

Solución para el reto de Hackathon IA PUCP 2026. El entrenamiento consume `train_limpio.npz`, `test_limpio.npz` y `static_limpio.npz`; la interfaz consume `test_limpio.npz`, `sample_submission.csv` y el bundle ONNX creado por el notebook.

## Flujo

1. Ejecutar `notebooks/01_limpieza_y_normalizacion.ipynb` para generar los archivos limpios.
2. Ejecutar `notebooks/starter-notebook-hackathon-con-mejoras-en-los-mod.ipynb` en Kaggle con los archivos limpios y `sample_submission.csv`.
3. Descargar `inti-modelo-onnx.zip` desde el notebook y cargarlo junto con `test_limpio.npz` y `sample_submission.csv` en la app.
4. La interfaz exporta un CSV con el esquema de `sample_submission.csv`.

El modelo usa ventanas GFS de 4 horas, DEM/topografía y salidas RH (%), T (K), U/V (m/s) sobre la grilla WRF. La arquitectura final es un CNN más el promedio de cinco U-Net de tres niveles con atención; los coeficientes del ensamble se calculan por variable en la validación temporal.

La app estática en TypeScript se puede importar como proyecto Vite en Vercel. Los datos se procesan en el navegador mediante ONNX Runtime Web. Los pesos se generan al ejecutar el notebook y no se guardan en GitHub.

Referencias: [Kaggle · datos](https://www.kaggle.com/competitions/hackathon-ia-pucp-2026/data) · [Kaggle · overview](https://www.kaggle.com/competitions/hackathon-ia-pucp-2026/overview)
