import { unzipSync } from 'fflate';
import * as ort from 'onnxruntime-web';

type Npy = { shape: number[]; descr: string; data: Uint8Array };
const decoder = new TextDecoder();

function readNpy(bytes: Uint8Array): Npy {
  if (bytes[0] !== 0x93 || decoder.decode(bytes.subarray(1, 6)) !== 'NUMPY') throw new Error('NPZ contiene un miembro que no es NPY.');
  const major = bytes[6];
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const lenBytes = major === 1 ? 2 : 4;
  const headerLen = major === 1 ? view.getUint16(8, true) : view.getUint32(8, true);
  const headerStart = 8 + lenBytes;
  const header = decoder.decode(bytes.subarray(headerStart, headerStart + headerLen));
  const descr = header.match(/'descr'\s*:\s*'([^']+)'/)?.[1];
  const shapeText = header.match(/'shape'\s*:\s*\(([^)]*)\)/)?.[1];
  if (!descr || shapeText === undefined) throw new Error('No se pudo leer la cabecera NPY.');
  const shape = shapeText.split(',').map(x => x.trim()).filter(Boolean).map(Number);
  return { descr, shape, data: bytes.subarray(headerStart + headerLen) };
}

function floats(npy: Npy): Float32Array {
  if (!npy.descr.endsWith('f4')) throw new Error(`Se esperaba float32 y llegó ${npy.descr}.`);
  const out = new Float32Array(npy.data.byteLength / 4);
  const view = new DataView(npy.data.buffer, npy.data.byteOffset, npy.data.byteLength);
  const little = !npy.descr.startsWith('>');
  for (let i = 0; i < out.length; i++) out[i] = view.getFloat32(i * 4, little);
  return out;
}

function strings(npy: Npy): string[] {
  if (!npy.descr.startsWith('<U')) throw new Error('times debe ser un arreglo Unicode de NumPy.');
  const width = Number(npy.descr.slice(2));
  const view = new DataView(npy.data.buffer, npy.data.byteOffset, npy.data.byteLength);
  const out: string[] = [];
  for (let i = 0; i < npy.data.byteLength / (width * 4); i++) {
    let s = '';
    for (let j = 0; j < width; j++) { const cp = view.getUint32((i * width + j) * 4, true); if (cp) s += String.fromCodePoint(cp); }
    out.push(s);
  }
  return out;
}

function parseNpz(file: File) {
  return file.arrayBuffer().then(buffer => {
    const entries = unzipSync(new Uint8Array(buffer));
    const X = entries['X.npy'], times = entries['times.npy'];
    if (!X || !times) throw new Error('El NPZ necesita los arreglos X y times.');
    const x = readNpy(X), t = readNpy(times);
    if (x.shape.length !== 4 || x.shape[1] !== 17 || x.shape[2] !== 13 || x.shape[3] !== 4) throw new Error('X debe tener forma (horas, 17, 13, 4).');
    return { x: floats(x), times: strings(t) };
  });
}

function parseIds(file: File): Promise<string[]> {
  return file.text().then(text => {
    const lines = text.trim().split(/\r?\n/);
    const columns = lines[0].split(',');
    const idColumn = columns.indexOf('id');
    if (idColumn < 0) throw new Error('La plantilla debe incluir la columna id.');
    return lines.slice(1).map(line => line.split(',')[idColumn]).filter(Boolean);
  });
}

export async function predict(bundleFile: File, dataFile: File, sampleFile: File, progress: (n: number) => void) {
  const zipped = unzipSync(new Uint8Array(await bundleFile.arrayBuffer()));
  const manifest = JSON.parse(decoder.decode(zipped['manifest.json'])) as { models: { cnn: string; unetSeeds: string[] }; alphas: Record<string, number> };
  const { x, times } = await parseNpz(dataFile);
  const ids = await parseIds(sampleFile);
  const timeIndex = new Map(times.map((t, i) => [t, i]));
  const outputs = new Float32Array(times.length * 70 * 35 * 4);
  const cnn = await ort.InferenceSession.create(zipped[manifest.models.cnn]);
  const unets = await Promise.all(manifest.models.unetSeeds.map(name => ort.InferenceSession.create(zipped[name])));
  const window = 4, batchSize = 8;
  const extended = new Float32Array(times.length * 17 * 13 * 5);
  for (let i = 0; i < times.length; i++) for (let p = 0; p < 17 * 13; p++) {
    const a = (i * 17 * 13 + p) * 4, b = (i * 17 * 13 + p) * 5;
    const rh=x[a], t=x[a+1], u=x[a+2], v=x[a+3];
    extended[b]=rh; extended[b+1]=t; extended[b+2]=u; extended[b+3]=v; extended[b+4]=Math.hypot(u,v);
  }
  const lags = (i: number) => [3,2,1,0].map(lag => {
    const d = new Date(`${times[i].slice(0,4)}-${times[i].slice(4,6)}-${times[i].slice(6,8)}T${times[i].slice(8,10)}:00:00Z`);
    d.setUTCHours(d.getUTCHours()-lag);
    const key = d.toISOString().slice(0,13).replace(/[-T:]/g,'');
    return timeIndex.get(key) ?? i;
  });
  for (let start=0; start<times.length; start+=batchSize) {
    const count=Math.min(batchSize,times.length-start), W=new Float32Array(count*window*17*13*5), D=new Float32Array(count*17*13*15), hour=new Float32Array(count);
    for(let b=0;b<count;b++){
      const i=start+b, win=lags(i); hour[b]=Number(times[i].slice(-2));
      for(let h=0;h<4;h++) for(let p=0;p<221;p++) for(let c=0;c<5;c++) W[((b*4+h)*221+p)*5+c]=extended[(win[h]*221+p)*5+c];
      for(let p=0;p<221;p++) for(let h=0;h<3;h++) for(let c=0;c<5;c++) D[(b*221+p)*15+h*5+c]=W[((b*4+h+1)*221+p)*5+c]-W[((b*4+h)*221+p)*5+c];
    }
    const feeds={W:new ort.Tensor('float32',W,[count,4,17,13,5]),D:new ort.Tensor('float32',D,[count,17,13,15]),hour:new ort.Tensor('float32',hour,[count])};
    const base=(await cnn.run(feeds)).Y.data as Float32Array;
    const ens=new Float32Array(base.length);
    for(const session of unets){const y=(await session.run(feeds)).Y.data as Float32Array; for(let j=0;j<ens.length;j++) ens[j]+=y[j]/unets.length;}
    for(let b=0;b<count;b++) for(let p=0;p<2450;p++) for(let v=0;v<4;v++){
      const j=(b*2450+p)*4+v, alpha=manifest.alphas[['RH','T','U','V'][v]];
      outputs[((start+b)*2450+p)*4+v]=v===0?Math.max(0,Math.min(100,alpha*base[j]+(1-alpha)*ens[j])):alpha*base[j]+(1-alpha)*ens[j];
    }
    progress(Math.round(100*(start+count)/times.length));
  }
  const rows=ids.map(id=>{const m=id.match(/^(\d{10})_(\d+)_(\d+)$/); if(!m) throw new Error(`ID invalido: ${id}`); const i=timeIndex.get(m[1]),r=Number(m[2]),c=Number(m[3]); if(i===undefined||r>=70||c>=35) throw new Error(`ID fuera de la grilla: ${id}`); const k=((i*70+r)*35+c)*4; return [id,...Array.from(outputs.slice(k,k+4),n=>n.toFixed(3))].join(',');});
  return new Blob([['id,RH,T,U,V',...rows].join('\n')],{type:'text/csv'});
}
