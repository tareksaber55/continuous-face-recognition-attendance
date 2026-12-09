class NoFaceDetectedError(Exception): ...
class LowQualityFaceError(Exception):

    def __init__(self, reasons: list[str]):
        self.reasons = reasons
        message = "Face quality assessment failed: " + "; ".join(reasons)
        super().__init__(message)


class MultipleFacesError(Exception): ...

