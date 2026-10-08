
import json, time
from pathlib import Path
import numpy as np, onnxruntime as ort
from concurrent.futures import ThreadPoolExecutor


class SERModel:
    # Loads ONE ONNX file: raw 16 kHz mono float32 audio -> 7 logits (normalisation + backbone + head are inside).
    # quantized=False loads the main fp32 file, quantized=True loads the int8 file.
    MIN_SAMPLES = 1600          # 0.1 s; shorter audio cannot be pooled reliably

    def __init__(self, export_dir, quantized=False, timeout_ms=600, n_threads=2):
        d = Path(export_dir)
        meta = json.load(open(d / 'ser_w2v_meta.json'))
        self.labels = meta['labels']
        self.anger_thr = float(meta['anger_threshold'])
        t = meta['temperature']
        self.T = float(t['degraded']) if isinstance(t, dict) else float(t)
        fname = meta.get('onnx_int8', 'ser_w2v_full_int8.onnx') if quantized else meta.get('onnx_file', 'ser_w2v_full.onnx')
        so = ort.SessionOptions()
        so.intra_op_num_threads = n_threads
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.sess = ort.InferenceSession(str(d / fname), so, providers=['CPUExecutionProvider'])
        self.timeout_s = timeout_ms / 1000.0
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.warmup()

    def _infer(self, audio):
        logits = self.sess.run(None, {'audio': audio[None]})[0][0]
        z = logits / self.T
        z = z - z.max()
        p = np.exp(z)
        return p / p.sum()

    def warmup(self):
        w = (np.random.randn(16000) * 0.01).astype(np.float32)
        for _ in range(3):
            self.pool.submit(self._infer, w).result()

    def _flag(self, reason, t0):
        return {'status': 'flag_for_review', 'reason': reason, 'latency_ms': (time.perf_counter() - t0) * 1000}

    def predict(self, audio, timeout_ms=None):
        t0 = time.perf_counter()
        a = np.asarray(audio)
        if np.issubdtype(a.dtype, np.integer):
            a = a.astype(np.float32) / 32768.0
        a = a.astype(np.float32).reshape(-1)
        if a.size < self.MIN_SAMPLES:
            return self._flag('audio_too_short', t0)
        to = self.timeout_s if timeout_ms is None else timeout_ms / 1000.0
        try:
            p = self.pool.submit(self._infer, a).result(timeout=to)
        except Exception as e:
            return self._flag(type(e).__name__, t0)
        if not np.all(np.isfinite(p)):
            return self._flag('non_finite_output', t0)
        i = int(p.argmax())
        anger = float(p[self.labels.index('angry')])
        return {'status': 'ok', 'emotion': self.labels[i], 'confidence': float(p[i]),
                'probabilities': {l: float(v) for l, v in zip(self.labels, p)},
                'anger_prob': anger, 'anger_triggered': anger >= self.anger_thr,
                'latency_ms': (time.perf_counter() - t0) * 1000}
