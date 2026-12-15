from pkg.shared.exceptions import ServiceUnavailableError


class TranscriptionServiceError(ServiceUnavailableError):
    """Raised when a transcription service fails after all retries."""

    def __init__(self, message: str, service: str):
        super().__init__(message, service_name=service.capitalize())
