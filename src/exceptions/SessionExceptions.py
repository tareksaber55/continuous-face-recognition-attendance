
class UnsupportedCameraError(ValueError):
    """Raised when one or more requested cameras are not supported."""

    def __init__(self, cameras, supported_cameras=None, message=None) -> None:
        self.cameras = [cameras] if isinstance(cameras, str) else list(cameras)
        self.supported_cameras = tuple(supported_cameras or ())

        if message is None:
            message = f"Unsupported cameras: {', '.join(self.cameras)}."
            if self.supported_cameras:
                message += f" Supported options: {', '.join(self.supported_cameras)}."

        super().__init__(message)  
    