
import json, time
from pathlib import Path
import numpy as np, onnxruntime as ort
from concurrent.futures import ThreadPoolExecutor

def norm(a):   # same as the HF feature extractor (do_normalize=True)
    return ((a - a.mean()) / np.sqrt(a.var() + 1e-7)).astype(np.float32)[None]

class SERModel:
    def __init__(self, export_dir, timeout_ms=200, n_threads=2):
        d = Path(export_dir)
        meta = json.load(open(d / 'ser_w2v_meta.json'))
        self.labels = meta['labels']; self.anger_thr = meta['anger_threshold']
        t = meta['temperature']
        # meta stores {'clean': ..., 'degraded': ...}; older meta stored a single float
        self.T = float(t['degraded']) if isinstance(t, dict) else float(t)
        self.mu = np.load(d / 'ser_w2v_norm_mean.npy'); self.sd = np.load(d / 'ser_w2v_norm_std.npy')
        so = ort.SessionOptions()
        so.intra_op_num_threads = n_threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.bb = ort.InferenceSession(str(d / meta['backbone_onnx']), so, providers=['CPUExecutionProvider'])
        self.sess = ort.InferenceSession(str(d / 'ser_w2v_mlp_int8.onnx'), providers=['CPUExecutionProvider'])
        self.timeout_s = timeout_ms / 1000.0
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.warmup()

    def _infer(self, audio):
        emb = self.bb.run(None, {'input_values': norm(audio)})[0].astype(np.float32)
        logits = self.sess.run(None, {'embedding': (emb - self.mu) / self.sd})[0][0]
        z = logits / self.T; z = z - z.max(); p = np.exp(z); return p / p.sum()

    def warmup(self):
        w = (np.random.randn(16000) * 0.01).astype(np.float32)
        for _ in range(3):
            self.pool.submit(self._infer, w).result()

    def predict(self, audio, timeout_ms=None):
        t0 = time.perf_counter()
        to = self.timeout_s if timeout_ms is None else timeout_ms / 1000.0
        try:
            p = self.pool.submit(self._infer, np.asarray(audio, dtype=np.float32)).result(timeout=to)
        except Exception as e:
            return {'status': 'flag_for_review', 'reason': type(e).__name__,
                    'latency_ms': (time.perf_counter() - t0) * 1000}
        i = int(p.argmax()); anger = float(p[self.labels.index('angry')])
        return {'status': 'ok', 'emotion': self.labels[i], 'confidence': float(p[i]),
                'probabilities': {l: float(v) for l, v in zip(self.labels, p)},
                'anger_prob': anger, 'anger_triggered': anger >= self.anger_thr,
                'latency_ms': (time.perf_counter() - t0) * 1000}
