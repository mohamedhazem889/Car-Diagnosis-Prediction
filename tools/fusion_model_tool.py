import json
from pathlib import Path
from langchain.tools import tool
from config import FUSION_MODEL_PATH, OBD_FEATURES, LABEL_NAMES

import torch
import torch.nn as nn
import numpy as np
import torchaudio

_fusion_assets = None
_load_attempted = False


def _load_metadata():
    from config import PROJECT_ROOT
    meta_path = PROJECT_ROOT / "data" / "fusion_model_metadata.json"
    if meta_path.exists():
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)
    return None


class ChannelAttention(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        mid = channels // reduction
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.max_pool = nn.AdaptiveMaxPool2d(1)
        self.mlp = nn.Sequential(
            nn.Conv2d(channels, mid, 1, bias=False),
            nn.ReLU(inplace=True),
            nn.Conv2d(mid, channels, 1, bias=False),
        )
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        return self.sigmoid(self.mlp(self.avg_pool(x)) + self.mlp(self.max_pool(x)))


class SpatialAttention(nn.Module):
    def __init__(self, kernel_size=7):
        super().__init__()
        self.conv = nn.Conv2d(2, 1, kernel_size, padding=kernel_size // 2, bias=False)
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):
        avg = torch.mean(x, dim=1, keepdim=True)
        mx, _ = torch.max(x, dim=1, keepdim=True)
        return self.sigmoid(self.conv(torch.cat([avg, mx], dim=1)))


class CBAM(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.ca = ChannelAttention(channels, reduction)
        self.sa = SpatialAttention()

    def forward(self, x):
        ca_out = self.ca(x)
        x_ca = ca_out * x
        sa_out = self.sa(x_ca)
        return sa_out * x_ca


class AudioBranch(nn.Module):
    def __init__(self, emb_dim=512):
        super().__init__()
        from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights
        backbone = efficientnet_b0(weights=EfficientNet_B0_Weights.IMAGENET1K_V1)
        self.features = backbone.features
        self.attention = CBAM(1280, reduction=16)
        self.embedding = nn.Sequential(
            nn.Linear(1280, emb_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
        )
        self.head = nn.Linear(emb_dim, 7)

    def forward(self, x):
        x = self.features(x)
        x = self.attention(x)
        x = nn.functional.adaptive_avg_pool2d(x, 1).flatten(1)
        emb = self.embedding(x)
        return emb


class OBDBranch(nn.Module):
    def __init__(self, input_dim=18, hidden_dim=64, out_dim=128, n_classes=7):
        super().__init__()
        self.input_proj = nn.Linear(input_dim, hidden_dim)
        self.gru = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.out_proj = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, out_dim),
        )
        self.head = nn.Linear(out_dim, n_classes)

    def forward(self, x):
        if x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.input_proj(x)
        out, _ = self.gru(x)
        last = out[:, -1, :]
        return self.out_proj(last)


class CrossModalAttention(nn.Module):
    def __init__(self, audio_dim=512, obd_dim=128, embed_dim=128, num_heads=1):
        super().__init__()
        self.audio_proj = nn.Linear(audio_dim, embed_dim)
        self.obd_proj = nn.Linear(obd_dim, embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, batch_first=True)
        self.out_proj = nn.Linear(embed_dim, audio_dim)

    def forward(self, audio_feat, obd_feat):
        a = self.audio_proj(audio_feat).unsqueeze(1)
        o = self.obd_proj(obd_feat).unsqueeze(1)
        out, _ = self.attn(a, o, o)
        return self.out_proj(out.squeeze(1))


class GatedFusionHead(nn.Module):
    def __init__(self, audio_dim=512, obd_dim=128, hidden=256, n_classes=7):
        super().__init__()
        total = audio_dim + obd_dim
        self.gate = nn.Sequential(
            nn.Linear(total, audio_dim),
            nn.Sigmoid(),
        )
        self.fc = nn.Sequential(
            nn.Linear(total, hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),
            nn.Linear(hidden, n_classes),
        )

    def forward(self, audio_feat, obd_feat):
        combined = torch.cat([audio_feat, obd_feat], dim=1)
        gate = self.gate(combined)
        gated_audio = gate * audio_feat
        fused = torch.cat([gated_audio, obd_feat], dim=1)
        return self.fc(fused)


class FusionModel(nn.Module):
    def __init__(self, n_classes=7):
        super().__init__()
        self.audio_branch = AudioBranch(512)
        self.obd_branch = OBDBranch(18, 64, 128, n_classes)
        self.cross_attn = CrossModalAttention(512, 128, 128, 1)
        self.fusion = GatedFusionHead(512, 128, 256, n_classes)

    def forward(self, audio, obd):
        a_raw = self.audio_branch(audio)
        o = self.obd_branch(obd)
        a_cross = self.cross_attn(a_raw, o)
        a_final = a_raw + a_cross
        return self.fusion(a_final, o)


def _load_fusion_assets():
    global _fusion_assets, _load_attempted
    if _load_attempted:
        return _fusion_assets
    _load_attempted = True

    model_path = FUSION_MODEL_PATH
    if not model_path or not Path(model_path).exists():
        print(f"[fusion] Model not found at: {model_path}")
        return None

    try:
        metadata = _load_metadata()
        n_classes = metadata.get("n_classes", 7) if metadata else 7

        model = FusionModel(n_classes=n_classes)
        state_dict = torch.load(model_path, map_location="cpu", weights_only=True)
        model.load_state_dict(state_dict, strict=True)
        model.eval()

        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)

        scaler_mean = None
        scaler_scale = None
        temperature = 1.5
        class_thresholds = {}

        if metadata:
            scaler_info = metadata.get("scaler", {})
            scaler_mean = scaler_info.get("mean")
            scaler_scale = scaler_info.get("scale")
            temperature = metadata.get("temperature", 1.5)
            class_thresholds = metadata.get("class_thresholds", {})

        _fusion_assets = {
            "model": model,
            "device": device,
            "n_classes": n_classes,
            "metadata": metadata,
            "scaler_mean": scaler_mean,
            "scaler_scale": scaler_scale,
            "temperature": temperature,
            "class_thresholds": class_thresholds,
        }
        print(f"[fusion] Model loaded: {n_classes} classes, device={device}")
        return _fusion_assets

    except Exception as e:
        print(f"[fusion] Failed: {e}")
        import traceback
        traceback.print_exc()
        return None


def _load_audio(audio_path, target_sr=16000, max_duration=3):
    import soundfile as sf

    try:
        data, sr = sf.read(audio_path, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
    except Exception:
        import wave
        with wave.open(audio_path, "rb") as wf:
            sr = wf.getframerate()
            n_frames = wf.getnframes()
            channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            raw = wf.readframes(n_frames)
        dtype = np.int16 if sampwidth == 2 else np.int32
        data = np.frombuffer(raw, dtype=dtype).astype(np.float32)
        if sampwidth == 2:
            data /= 32768.0
        elif sampwidth == 4:
            data /= 2147483648.0
        if channels > 1:
            data = data.reshape(-1, channels).mean(axis=1)

    if sr != target_sr:
        from scipy import signal
        num_samples = int(len(data) * target_sr / sr)
        data = signal.resample(data, num_samples).astype(np.float32)

    max_length = target_sr * max_duration
    if len(data) > max_length:
        start = (len(data) - max_length) // 2
        data = data[start:start + max_length]
    elif len(data) < max_length:
        data = np.pad(data, (0, max_length - len(data)))

    return torch.from_numpy(data).unsqueeze(0).float(), target_sr


def _waveform_to_spectrogram(waveform, n_mels=128, n_fft=1024, hop_length=256, sample_rate=16000):
    window = torch.hann_window(n_fft)
    spec = torch.stft(
        waveform.squeeze(0), n_fft=n_fft, hop_length=hop_length,
        window=window, return_complex=True
    )
    power_spec = spec.abs().pow(2)

    mel_basis = _mel_filterbank(sample_rate, n_fft, n_mels, fmin=0, fmax=sample_rate // 2)
    mel_spec = torch.matmul(mel_basis, power_spec)

    mel_spec = torchaudio.transforms.AmplitudeToDB(stype="power", top_db=80)(mel_spec)

    mel_min = mel_spec.min()
    mel_max = mel_spec.max()
    mel_spec = (mel_spec - mel_min) / (mel_max - mel_min + 1e-8)

    if mel_spec.dim() == 2:
        mel_spec = mel_spec.unsqueeze(0).unsqueeze(0)
    elif mel_spec.dim() == 3:
        mel_spec = mel_spec.unsqueeze(1)

    target_h = 128
    target_w = max(128, mel_spec.shape[3] * 2)
    mel_spec = torch.nn.functional.interpolate(
        mel_spec, size=(target_h, target_w), mode="bilinear", align_corners=False
    )
    audio_tensor = mel_spec.repeat(1, 3, 1, 1)
    return audio_tensor


def _mel_filterbank(sr, n_fft, n_mels, fmin=0, fmax=None):
    if fmax is None:
        fmax = sr / 2

    def hz_to_mel(f):
        return 2595 * np.log10(1 + f / 700)

    def mel_to_hz(m):
        return 700 * (10 ** (m / 2595) - 1)

    mel_min = hz_to_mel(fmin)
    mel_max = hz_to_mel(fmax)
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = mel_to_hz(mel_points)
    fft_freqs = np.linspace(0, sr / 2, n_fft // 2 + 1)

    weights = np.zeros((n_mels, n_fft // 2 + 1))
    for i in range(n_mels):
        low = hz_points[i]
        center = hz_points[i + 1]
        high = hz_points[i + 2]
        for j, freq in enumerate(fft_freqs):
            if low <= freq <= center:
                weights[i, j] = (freq - low) / (center - low) if center != low else 0
            elif center < freq <= high:
                weights[i, j] = (high - freq) / (high - center) if high != center else 0

    return torch.from_numpy(weights).float()


def _enable_dropout_only(model):
    model.eval()
    for m in model.modules():
        if isinstance(m, nn.Dropout):
            m.train()


def _run_inference(audio_path, obd_values, mc_dropout=True):
    assets = _load_fusion_assets()
    if assets is None:
        return _demo_predictions()

    model = assets["model"]
    device = assets["device"]
    metadata = assets["metadata"]

    audio_preproc = metadata.get("audio_preprocessing", {}) if metadata else {}
    n_mels = audio_preproc.get("n_mels", 128)
    n_fft = audio_preproc.get("n_fft", 1024)
    hop_length = audio_preproc.get("hop_length", 256)
    sample_rate = audio_preproc.get("sample_rate", 16000)
    max_duration = audio_preproc.get("max_duration", 3)

    waveform, _ = _load_audio(audio_path, target_sr=sample_rate, max_duration=max_duration)
    audio_tensor = _waveform_to_spectrogram(
        waveform, n_mels=n_mels, n_fft=n_fft, hop_length=hop_length, sample_rate=sample_rate
    ).to(device)

    obd_scaled = _scale_obd_values(obd_values, assets)
    obd_tensor = torch.tensor([obd_scaled], dtype=torch.float32).to(device)

    temperature = assets.get("temperature", 1.5)

    if mc_dropout:
        _enable_dropout_only(model)
        logits_list = []
        with torch.no_grad():
            for _ in range(10):
                logits = model(audio_tensor, obd_tensor)
                logits_list.append(logits)
        model.eval()
        mean_logits = torch.stack(logits_list).mean(dim=0)
        unc = torch.stack(logits_list).std(dim=0).mean(dim=1)
    else:
        model.eval()
        with torch.no_grad():
            mean_logits = model(audio_tensor, obd_tensor)
        unc = torch.tensor([0.0])

    calibrated_logits = mean_logits / temperature
    probs = torch.sigmoid(calibrated_logits).squeeze(0).cpu().numpy()
    unc_val = unc.item() if unc.dim() == 0 else unc[0].item()

    n = assets["n_classes"]
    labels = metadata.get("label_names", LABEL_NAMES[:n]) if metadata else LABEL_NAMES[:n]
    thresholds = assets.get("class_thresholds", {})

    preds = []
    for i, p in enumerate(probs):
        label = labels[i] if i < len(labels) else f"class_{i}"
        threshold = thresholds.get(label, 0.5)
        if p > threshold:
            preds.append({
                "label": label,
                "confidence": round(float(p) * 100, 2),
                "uncertainty": round(unc_val, 4),
                "uncertain": unc_val > 0.15,
                "source": "model",
            })

    preds.sort(key=lambda x: x["confidence"], reverse=True)

    if not preds:
        normal_idx = labels.index("normal") if "normal" in labels else 0
        preds.append({
            "label": "normal",
            "confidence": round(float(probs[normal_idx]) * 100, 2),
            "uncertainty": round(unc_val, 4),
            "uncertain": False,
            "source": "model",
        })

    return preds


def _scale_obd_values(obd_values, assets):
    scaler_mean = assets.get("scaler_mean")
    scaler_scale = assets.get("scaler_scale")

    raw = [obd_values.get(f, 0.0) for f in OBD_FEATURES]

    if scaler_mean and scaler_scale and len(scaler_mean) == len(raw):
        scaled = []
        for i, v in enumerate(raw):
            scaled.append((v - scaler_mean[i]) / scaler_scale[i] if scaler_scale[i] != 0 else 0.0)
        return scaled

    return raw


def _demo_predictions():
    import random
    rng = random.Random()
    demo_labels = [l for l in LABEL_NAMES if l != "normal"]
    chosen = rng.sample(demo_labels, k=rng.randint(1, 2))
    return [
        {"label": lbl, "confidence": round(rng.uniform(55, 92), 2),
         "uncertainty": round(rng.uniform(0.02, 0.12), 4), "uncertain": False, "source": "demo"}
        for lbl in chosen
    ]


@tool
def predict_fault(audio_path: str, obd_data_json: str) -> str:
    """Predict vehicle faults from engine audio and OBD sensor data.
    Runs the multimodal fusion model (EfficientNet-B0 audio + GRU OBD).

    Args:
        audio_path: Path to the engine audio WAV file
        obd_data_json: JSON string of OBD sensor values (18 features)

    Returns:
        JSON string with fault predictions [{label, confidence, uncertainty, source}]
    """
    try:
        obd_values = json.loads(obd_data_json)
    except json.JSONDecodeError:
        obd_values = {}

    if not audio_path or not Path(audio_path).exists():
        return json.dumps(_demo_predictions(), ensure_ascii=False)

    preds = _run_inference(audio_path, obd_values, mc_dropout=True)
    return json.dumps(preds, ensure_ascii=False, indent=2)
