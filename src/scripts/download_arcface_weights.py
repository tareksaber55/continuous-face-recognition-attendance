from pathlib import Path
import onnx
import requests
import hashlib
import zipfile

WEIGHTS_DIR = Path(__file__).parents[1] / 'weights'
WEIGHTS_DIR.mkdir(exist_ok=True)

MODEL_NAME = "w600k_r50.onnx"

MODEL_URL = (
    "https://github.com/deepinsight/insightface/"
    "releases/download/v0.7/buffalo_l.zip"
)

MODEL_SHA256 = (
    "4c06341c33c2ca1f86781dab0e829f88"
    "ad5b64be9fba56e56bc9ebdefc619e43"
)


def calculate_sha256(model_path:Path):
    sha256 = hashlib.sha256()
    with open(model_path,'rb') as f:
        for chunk in iter(lambda : f.read(1024*1024),b''):
            sha256.update(chunk)

    return sha256.hexdigest()

def validate_onnx(model_path:Path):
    if not model_path.exists() or model_path.stat().st_size <= 1024:
        raise ValueError(f"File missing or too small: {model_path}")

    if calculate_sha256(model_path) != MODEL_SHA256:
        raise ValueError(f"SHA256 checksum mismatch: {model_path}")

    model = onnx.load(str(model_path))
    onnx.checker.check_model(model)


def download_model():
    model_path = WEIGHTS_DIR / MODEL_NAME
    if model_path.exists():
        try:
            validate_onnx(model_path=model_path)
            print(f"{MODEL_NAME} already exists and is valid.")
            return
        except Exception as e:
            print(f"[WARN] Existing model is invalid ({e}). Re-downloading...")
            model_path.unlink(missing_ok=True)

    zip_path = WEIGHTS_DIR / "buffalo_l.zip.tmp"
    temp_path = WEIGHTS_DIR / f"{MODEL_NAME}.tmp"

    try:
        with requests.get(MODEL_URL,stream=True,timeout=(60,30)) as response:
            response.raise_for_status()
            total_size = int(response.headers.get("content-length", 0))
            downloaded = 0

            with open(zip_path,'wb') as f:
                for chunk in response.iter_content(chunk_size=1024*1024):
                    if not chunk:
                        continue
                    f.write(chunk)
                    if total_size:
                        downloaded += len(chunk)
                        progress = downloaded / total_size * 100
                        print(f'downloaded progress: {progress}')

            print(f"Extracting {MODEL_NAME}...")

        model_files = []
        with zipfile.ZipFile(zip_path,'r') as archive:
            model_files = [name for name in  archive.namelist() if Path(name).name == MODEL_NAME]

            if not model_files:
                raise FileNotFoundError(
                    f"{MODEL_NAME} not found in buffalo_l.zip"
                )

            with archive.open(model_files[0],'r') as source:
                with open(temp_path,'wb') as destination:
                    while chunk:= source.read(1024*1024):
                        if chunk:
                            destination.write(chunk)
        validate_onnx(temp_path)
        temp_path.replace(model_path)

        print(f"{MODEL_NAME} downloaded and validated.")
    except Exception as e:
        temp_path.unlink(missing_ok=True)
        raise RuntimeError(
            f"Failed to download/validate {MODEL_NAME}: {e}"
        ) from e

    finally:
        zip_path.unlink(missing_ok=True)

if __name__ == "__main__":
    download_model()
    print("ArcFace model downloaded and validated successfully.")

                


