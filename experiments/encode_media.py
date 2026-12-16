
"""Encode RFID pseudo-audio, synchronized RGB clips and action prompts with frozen models."""
from concurrent.futures import ThreadPoolExecutor
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from common import Corpus, cli, environment, get_device, tensor, tick, write_json
from fetch_weights import AUDIO_SHA, AUDIO_URL, CLIP_SHA, CLIP_URL, checksum
from protocol import ACTION, LABELS, RGB_DATASET, SPLIT_SUBJECTS, VIDEO_TRIALS

FRAME_TIMES = (0.8, 1.9, 3.0, 4.1)
PROMPT_TEMPLATES = (
    "a photo of a person {}.",
    "a video frame of someone {}.",
    "a person in a room is {}.",
    "the action of {} in an indoor scene.",
)


class ConvBlock(nn.Module):
    def __init__(self, channels_in, channels_out):
        super().__init__()
        self.conv1 = nn.Conv2d(channels_in, channels_out, 5, padding=2, bias=False)
        self.bn1 = nn.BatchNorm2d(channels_out)

    def forward(self, value):
        return F.avg_pool2d(F.relu(self.bn1(self.conv1(value))), 2)


class FrozenCnn6(nn.Module):
    """PANNs Cnn6 inference through the official 512-dimensional embedding layer."""
    def __init__(self, checkpoint):
        super().__init__()
        self.bn0 = nn.BatchNorm2d(64)
        self.conv_block1 = ConvBlock(1, 64)
        self.conv_block2 = ConvBlock(64, 128)
        self.conv_block3 = ConvBlock(128, 256)
        self.conv_block4 = ConvBlock(256, 512)
        self.fc1 = nn.Linear(512, 512)
        weights = torch.load(checkpoint, map_location="cpu", weights_only=True)["model"]
        self.load_state_dict({name: weights[name] for name in self.state_dict()})
        for name, key in (
            ("stft_real", "spectrogram_extractor.stft.conv_real.weight"),
            ("stft_imag", "spectrogram_extractor.stft.conv_imag.weight"),
            ("mel_projection", "logmel_extractor.melW"),
        ):
            self.register_buffer(name, weights[key].float())

    def forward(self, waveform):
        centered = F.pad(waveform.unsqueeze(1), (512, 512), mode="reflect")
        real = F.conv1d(centered, self.stft_real, stride=320)
        imag = F.conv1d(centered, self.stft_imag, stride=320)
        power = (real.square() + imag.square()).transpose(1, 2)
        mel = 10.0 * (power @ self.mel_projection).clamp_min(1e-10).log10()
        activations = self.bn0(mel.unsqueeze(1).transpose(1, 3)).transpose(1, 3)
        for block in (self.conv_block1, self.conv_block2, self.conv_block3, self.conv_block4):
            activations = block(activations)
        time = activations.mean(dim=3)
        return F.relu(self.fc1(time.amax(dim=2) + time.mean(dim=2)))


def phase_carriers(device):
    samples = torch.arange(32000, device=device, dtype=torch.float32) / 32000
    frequency = 400.0 + 370.0 * torch.arange(23, device=device, dtype=torch.float32)
    return torch.sin(2 * np.pi * frequency[:, None] * samples[None, :])


def virtual_waveform(phase, carrier):
    delta = phase[:, :, 1:] - phase[:, :, :-1]
    delta = delta - (2 * np.pi) * torch.round(delta / (2 * np.pi))
    traces = F.pad(delta.cumsum(dim=-1), (1, 0)).tanh()
    envelopes = F.interpolate(traces, size=carrier.shape[1], mode="linear", align_corners=False)
    return (envelopes * carrier).sum(dim=1) / 23**0.5


def audio_features(cache, corpus, device):
    model_path = cache / "models/panns-cnn6.pth"
    if checksum(model_path) != AUDIO_SHA:
        raise ValueError("PANNs checkpoint SHA-256 mismatch")
    model = FrozenCnn6(model_path).eval().requires_grad_(False).to(device)
    phases = np.load(cache / "rf_phase.npy", mmap_mode="r", allow_pickle=False)
    if phases.shape != (len(corpus.keys), 23, 148):
        raise ValueError("RFID phase windows do not match feature index")
    carrier = phase_carriers(device)
    width = 32
    outputs = []
    start = tick(device)
    with torch.inference_mode():
        for offset in range(0, len(phases), width):
            phase = tensor(np.array(phases[offset:offset + width]), device)
            encoded = model(virtual_waveform(phase, carrier))
            outputs.append(encoded.cpu().numpy())
            if offset % (width * 12) == 0:
                print(f"PANNs: {offset + len(phase)}/{len(phases)} RFID windows.", flush=True)
    features = np.concatenate(outputs)
    if features.shape != (len(corpus.keys), 512) or not np.isfinite(features).all():
        raise ValueError("Invalid PANNs embedding matrix")
    np.savez_compressed(cache / "audio_embedding.npz", keys=corpus.keys, embeddings=features)
    return dict(model="PANNs Cnn6", weights_sha256=AUDIO_SHA, weights_source=AUDIO_URL,
                input_windows=len(features), shape=list(features.shape), seconds=tick(device) - start,
                audio_representation="wrapped phase delta integrated and modulated onto 23 fixed carriers",
                audio_proxy_sample_rate=32000, audio_proxy_seconds=1.0)


def decode_frames(path, transform):
    import av

    decoded = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        stream.thread_count = 1
        first_time = None
        for ordinal, frame in enumerate(container.decode(stream)):
            timestamp = frame.time if frame.time is not None else ordinal / float(stream.average_rate or 15)
            if first_time is None:
                first_time = timestamp
            if timestamp - first_time >= FRAME_TIMES[len(decoded)]:
                decoded.append(transform(frame.to_image()))
            if len(decoded) == len(FRAME_TIMES):
                break
    if len(decoded) != len(FRAME_TIMES):
        raise ValueError(f"Insufficient video frames in {path.name}")
    return torch.stack(decoded)


def clip_features(cache, corpus, device):
    from open_clip.openai import load_openai_model
    from open_clip import get_tokenizer
    from open_clip.transform import image_transform

    model_path = cache / "models/clip-vit-b32.pt"
    if checksum(model_path) != CLIP_SHA:
        raise ValueError("OpenAI CLIP checkpoint SHA-256 mismatch")
    model = load_openai_model(str(model_path), precision="fp32", device=device).eval().requires_grad_(False)
    transform = image_transform(model.visual.image_size, is_train=False, mean=model.visual.image_mean,
                                std=model.visual.image_std)
    token = get_tokenizer("ViT-B-32")
    provenance = json.loads((cache / "rgb_provenance.json").read_text())
    keys = np.array([media["key"] for media in provenance["files"]])
    keys = np.array(sorted(keys.tolist()))
    if len(set(keys)) != len(keys) or not set(keys) <= set(corpus.keys):
        raise ValueError("Video index must match unique RFID keys")
    if any(int(key[0:2]) not in SPLIT_SUBJECTS["train"] or int(key[-2:]) not in VIDEO_TRIALS for key in keys):
        raise ValueError("RGB cache contains a non-training participant or trial")
    batch_size = 12
    prompts = {str(label): [template.format(ACTION[label][1]) for template in PROMPT_TEMPLATES]
               for label in LABELS}
    start = tick(device)
    outputs = []
    with torch.inference_mode(), ThreadPoolExecutor(max_workers=5) as threads:
        strings = [text for label in LABELS for text in prompts[str(label)]]
        texts = token(strings).to(device)
        text_vectors = F.normalize(model.encode_text(texts), dim=-1)
        text_vectors = F.normalize(text_vectors.view(len(LABELS), len(PROMPT_TEMPLATES), -1).mean(dim=1),
                                   dim=-1).cpu().numpy()
        for offset in range(0, len(keys), batch_size):
            group = keys[offset:offset + batch_size]
            files = [cache / "rgb" / (key + ".mkv") for key in group]
            batch = torch.cat(list(threads.map(lambda path: decode_frames(path, transform), files))).to(device)
            frames = F.normalize(model.encode_image(batch), dim=-1)
            vectors = frames.reshape(len(group), len(FRAME_TIMES), -1).mean(dim=1)
            outputs.append(F.normalize(vectors, dim=-1).cpu().numpy())
            if offset % (batch_size * 4) == 0:
                print(f"CLIP: {offset + len(group)}/{len(keys)} synchronized clips.", flush=True)
    vectors = np.concatenate(outputs)
    if vectors.shape != (len(keys), 512) or not np.isfinite(vectors).all() or not np.isfinite(text_vectors).all():
        raise ValueError("Invalid CLIP embeddings")
    np.savez_compressed(cache / "paired_media.npz", video_keys=keys, video_embeddings=vectors,
                        label_ids=np.asarray(LABELS), text_embeddings=text_vectors)
    return dict(model="OpenAI CLIP ViT-B/32", weights_sha256=CLIP_SHA, weights_source=CLIP_URL,
                rgb_source=RGB_DATASET,
                rgb_archive=provenance["release"], participants=provenance["participants"],
                clips=len(keys), sampled_frames_per_clip=len(FRAME_TIMES),
                requested_frame_seconds=FRAME_TIMES, prompts=prompts, seconds=tick(device) - start)


def run(args):
    device = get_device(args.device)
    corpus = Corpus.load(args.cache)
    print(environment(device), flush=True)
    metadata = {}
    target = args.cache / "media_manifest.json"
    if target.is_file():
        metadata = json.loads(target.read_text())
    if args.mode in ("audio", "both"):
        metadata["audio"] = audio_features(args.cache, corpus, device)
        write_json(target, metadata)
    if args.mode in ("clip", "both"):
        metadata["clip"] = clip_features(args.cache, corpus, device)
        write_json(target, metadata)
    print(json.dumps(metadata, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    cli_parser = cli(__doc__)
    cli_parser.add_argument("--mode", choices=("audio", "clip", "both"), default="both")
    run(cli_parser.parse_args())

