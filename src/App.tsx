import { useState } from 'react';
import { predict } from './inference';

export default function App() {
  const [bundle, setBundle] = useState<File>();
  const [data, setData] = useState<File>();
  const [sample, setSample] = useState<File>();
  const [status, setStatus] = useState('Carga el bundle ONNX, el test limpio y la plantilla de Kaggle.');
  const [busy, setBusy] = useState(false);
  const ready = Boolean(bundle && data && sample);
  async function run() {
    if (!ready) return;
    setBusy(true);
    try {
      const csv = await predict(bundle!, data!, sample!, n => setStatus(`Ejecutando modelos en este navegador… ${n}%`));
      const url = URL.createObjectURL(csv);
      const a = document.createElement('a'); a.href = url; a.download = 'submission.csv'; a.click(); URL.revokeObjectURL(url);
      setStatus('Predicción completa. Se descargó submission.csv con los IDs de la plantilla.');
    } catch (error) { setStatus(error instanceof Error ? error.message : 'No se pudo ejecutar la predicción.'); }
    finally { setBusy(false); }
  }
  return <main>
    <header><div className="brand"><span>☼</span> INTI <small>CLIMA DE MONTAÑA</small></div><a href="https://www.kaggle.com/competitions/hackathon-ia-pucp-2026/overview">RETO KAGGLE ↗</a></header>
    <section className="hero"><p className="eyebrow">CORDILLERA BLANCA · DOWNSCALING GFS → WRF</p><h1>El clima de montaña,<br/><em>más cerca del terreno.</em></h1><p>Explora predicciones de humedad, temperatura y viento a 3 km. La inferencia se ejecuta localmente en tu navegador.</p></section>
    <section className="panel"><div className="panelhead"><div><p className="eyebrow">ESPACIO DE TRABAJO</p><h2>Prepara una corrida</h2></div><span className="badge">MODELO V2 · 4 H</span></div>
      <div className="uploads">
        <label><span>01 · MODELO</span><strong>Bundle ONNX</strong><small>inti-modelo-onnx.zip</small><input type="file" accept=".zip" onChange={e=>setBundle(e.target.files?.[0])}/><b>{bundle?.name ?? 'Elegir archivo +'}</b></label>
        <label><span>02 · DATOS</span><strong>Test limpio</strong><small>test_limpio.npz</small><input type="file" accept=".npz" onChange={e=>setData(e.target.files?.[0])}/><b>{data?.name ?? 'Elegir archivo +'}</b></label>
        <label><span>03 · FORMATO</span><strong>Plantilla Kaggle</strong><small>sample_submission.csv</small><input type="file" accept=".csv" onChange={e=>setSample(e.target.files?.[0])}/><b>{sample?.name ?? 'Elegir archivo +'}</b></label>
      </div><button disabled={!ready || busy} onClick={run}>{busy ? 'Procesando…' : 'Ejecutar ensamble'} <span>→</span></button><p className="status">{status}</p>
    </section>
    <footer>RH · % &nbsp; / &nbsp; T · K &nbsp; / &nbsp; U, V · m/s <span>DATOS PROCESADOS EN ESTE DISPOSITIVO</span></footer>
  </main>;
}
