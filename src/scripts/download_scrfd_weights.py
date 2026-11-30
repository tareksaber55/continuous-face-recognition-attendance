import logging
from pathlib import Path
import onnx
import requests




logger = logging.getLogger(__name__)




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

    model = onnx.load(str(model_path))
    onnx.checker.check_model(model)



def download_model(model_name: str) -> Path:

    if model_name not in MODELS:
        raise ValueError(f"Unsupported SCRFD model: {model_name}")

    model_path = WEIGHTS_DIR / model_name

    # Check existing model
    if model_path.exists():

        try:
            validate_onnx(model_path)

            logger.info(
                f"{model_name} already exists and is valid. Skipping download.",
            )

            return model_path

        except Exception:

            logger.warning(f"Existing model {model_name} is invalid. Re-downloading.")

            model_path.unlink(missing_ok=True)

    # Temporary download file
    temp_path = model_path.with_suffix(".onnx.tmp")

    try:

        logger.info(f"Downloading SCRFD model: {model_name}")

        with requests.get(
            MODELS[model_name]["url"],
            stream=True,
            timeout=(60, 30)
        ) as response:

            response.raise_for_status()

            total_size = int(response.headers.get("content-length", 0))
            downloaded = 0

            with open(temp_path, "wb") as f:

                for chunk in response.iter_content(
                    chunk_size=1024 * 1024
                ):

                    if chunk:
                        f.write(chunk)
                        downloaded += len(chunk)

                        if total_size:
                            progress = downloaded / total_size * 100

                            logger.debug(
                                "Download progress for %s: %.2f%%",
                                model_name,
                                progress
                            )

        # Validate downloaded model
        logger.info(f"Validating ONNX model: {model_name}")

        validate_onnx(temp_path)

        # Atomic replacement
        temp_path.replace(model_path)

        logger.info(
            f"Model {model_name} downloaded and validated successfully."
        )

        return model_path

    except Exception:

        temp_path.unlink(missing_ok=True)

        logger.exception(
            f"Failed to download or validate SCRFD model: {model_name}"
        )

        raise RuntimeError(
            f"Failed to download/validate {model_name}"
        ) from None




if __name__ == "__main__":
    for name in MODELS:
        download_model(name)

    logger.info("All SCRFD models downloaded and validated.")
