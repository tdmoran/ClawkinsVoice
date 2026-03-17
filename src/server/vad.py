"""
Voice Activity Detection module.
"""

from typing import Optional
import numpy as np
from loguru import logger


class VoiceActivityDetector:
    """Voice Activity Detection using Silero VAD."""

    def __init__(self, threshold: float = 0.5):
        self.threshold = threshold
        self.model = None
        self._sample_rate = 16000
        self._chunk_size = 512  # Silero requires exactly 512 samples at 16kHz
        self._load_model()

    def _load_model(self):
        """Load VAD model."""
        try:
            import torch
            model, utils = torch.hub.load(
                repo_or_dir='snakers4/silero-vad',
                model='silero_vad',
                force_reload=False,
            )
            self.model = model
            logger.info("Silero VAD loaded")
        except Exception as e:
            logger.warning(f"VAD not available: {e}")
            self.model = None

    def is_speech(self, audio: np.ndarray, sample_rate: int = 16000) -> bool:
        """Check if audio contains speech by processing in 512-sample chunks."""
        if self.model is None:
            return True  # Assume speech if no VAD

        try:
            import torch

            # Process in 512-sample chunks as Silero requires
            max_prob = 0.0
            for i in range(0, len(audio) - self._chunk_size + 1, self._chunk_size):
                chunk = audio[i:i + self._chunk_size]
                audio_tensor = torch.from_numpy(chunk).float()
                prob = self.model(audio_tensor, sample_rate).item()
                if prob > max_prob:
                    max_prob = prob

            return max_prob > self.threshold
        except Exception as e:
            # Only log once, not every frame
            return True
