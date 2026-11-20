from pathlib import Path
import onnx
import requests

WEIGHTS_DIR = Path(__file__).resolve().parent.parent / "weights"
WEIGHTS_DIR.mkdir(parents=True, exist_ok=True)

MODELS = {
    "scrfd_2.5g_bnkps.onnx": {
        "url": "https://huggingface.co/MonsterMMORPG/files1/resolve/main/scrfd_2.5g_bnkps.onnx",
    },
    "scrfd_10g_bnkps.onnx": {
        "url": "https://huggingface.co/DIAMONIK7777/antelopev2/resolve/main/scrfd_10g_bnkps.onnx",
    },
    "scrfd_34g_gnkps.onnx": {
        "url": "https://huggingface.co/immich-app/scrfd_34g_gnkps/resolve/main/detection/model.onnx",
    },
}


def validate_onnx(model_path: Path) -> None:
    if not model_path.exists() or model_path.stat().st_size <= 1024:
        raise ValueError(f"File missing or too small: {model_path}")
    onnx_model = onnx.load(str(model_path))
    onnx.checker.check_model(onnx_model)


def download_model(model_name: str) -> None:
    model_info = MODELS[model_name]
    model_path = WEIGHTS_DIR / model_name

    if model_path.exists():
        try:
            validate_onnx(model_path)
            print(f"[SKIP] {model_name} already exists and is valid.")
            return
        except Exception as e:
            print(f"[WARN] Existing {model_name} is invalid ({e}). Re-downloading...")
            model_path.unlink(missing_ok=True)

    temp_path = model_path.with_suffix(".onnx.tmp")
    try:
        print(f"[DOWN] Downloading {model_name}...")
        with requests.get(model_info["url"], stream=True, timeout=60) as response:
            response.raise_for_status()
            with open(temp_path, "wb") as f:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        f.write(chunk)

        validate_onnx(temp_path)
        temp_path.replace(model_path)
        print(f"[OK]   {model_name} downloaded and validated.")
    except Exception as e:
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(f"Failed to download/validate {model_name}: {e}") from e


if __name__ == "__main__":
    for name in MODELS:
        download_model(name)
    print("All models downloaded and validated successfully.")


