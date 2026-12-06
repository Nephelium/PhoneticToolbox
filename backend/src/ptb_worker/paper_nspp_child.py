"""Isolated local NSPP experiment using authenticated upstream files."""

import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import torch

HASHES = {
    "models.py": "45566aded5164d8475ba3a6d48e8c4c06114669d6fa824e61e05530ec58e3c78",
    "utils.py": "1a2d760eaab4c134a3fbe751e0ba00c42ff907dd9598e4c992bb20ae2c51c804",
    "config.json": "bf8a351c6d961d08ece0c7618cb762882e0b18212a026b4f68cd1a55525d4439",
    "NSPP_02100000": "ebe1b7dcea7747555ade5f6a0577b34927a216e95debd0dd62358e848d480871",
}


def main(folder, scratch):
    for name, expected in HASHES.items():
        with (folder / name).open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != expected:
                raise ValueError("model digest mismatch")
    sys.path.insert(0, str(folder))
    from models import NSPP_Model

    config = SimpleNamespace(**json.loads((folder / "config.json").read_text("utf8")))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = NSPP_Model(config)
    model.load_state_dict(
        torch.load(folder / "NSPP_02100000", map_location="cpu", weights_only=True)[
            "model"
        ]
    )
    model.to(device).eval()
    amp = torch.from_numpy(np.load(scratch / "amp.npy", allow_pickle=False)).to(device)[
        None
    ]
    length = int(sys.argv[3])
    with torch.inference_mode():
        phase = model(torch.log(amp + 1e-5))
        grid = dict(n_fft=1024, hop_length=80, win_length=320,
                    window=torch.hann_window(320, device=device), center=True)
        audio = torch.istft(torch.polar(amp, phase), **grid, length=length)
        iterations = int(sys.argv[4]) if len(sys.argv) > 4 else 0
        momentum = float(sys.argv[5]) if len(sys.argv) > 5 else 0.99
        previous = 0.0
        for _ in range(iterations):
            consistent = torch.stft(audio, return_complex=True, **grid)
            audio = torch.istft(torch.polar(amp, torch.angle(consistent - (momentum / (1 + momentum)) * previous)), **grid, length=length)
            previous = consistent
        np.save(scratch / "wave.npy", audio[0].cpu().numpy())
    print(
        json.dumps(
            {
                "device": str(device),
                "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
                "post_gl_iterations": iterations,
                "post_gl_momentum": momentum if iterations else None,
                "torch": str(torch.__version__),
            }
        )
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
