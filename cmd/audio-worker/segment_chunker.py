from typing import List

from pkg.audio_client.models import AudioSegment, TranscriptionResult

CHARS_PER_TOKEN = 4


def _simple_chunk(text: str, max_chars: int) -> List[dict]:
    """Split text into character-based chunks mirroring chunk_text() format."""
    chunks = []
    start = 0
    chunk_num = 0
    while start < len(text):
        end = min(start + max_chars, len(text))
        chunks.append(
            {
                "chunk_id": f"chunk_{chunk_num:03d}",
                "text": text[start:end],
                "start_offset": start,
                "end_offset": end,
                "token_count": (end - start) // CHARS_PER_TOKEN,
            }
        )
        if end >= len(text):
            break
        start = end
        chunk_num += 1
    return chunks


class SegmentChunker:
    """Groups diarized segments by speaker turn into text chunks.

    Output format matches chunk_text() in extraction-worker so downstream
    workers receive identical chunk structures regardless of content type.
    """

    def __init__(self, max_chars: int = 1500):
        self.max_chars = max_chars

    def chunk(self, result: TranscriptionResult) -> List[dict]:
        if not result.segments:
            return _simple_chunk(result.text, self.max_chars)
        return self._chunk_by_speaker(result.segments)

    def _chunk_by_speaker(self, segments: List[AudioSegment]) -> List[dict]:
        """Merge consecutive same-speaker segments; split on max_chars.

        Offsets are character positions in the transcript text, which joins the segment texts with spaces.
        The speaker goes in its own field, never in the chunk text.
        """
        chunks = []
        chunk_num = 0
        buffer_speaker: str | None = None
        buffer_texts: List[str] = []
        buffer_start = 0
        position = 0

        def _flush() -> None:
            nonlocal chunk_num
            if not buffer_texts:
                return
            for piece in _simple_chunk(" ".join(buffer_texts), self.max_chars):
                piece["chunk_id"] = f"chunk_{chunk_num:03d}"
                piece["start_offset"] += buffer_start
                piece["end_offset"] += buffer_start
                if buffer_speaker:
                    piece["speaker"] = buffer_speaker
                chunks.append(piece)
                chunk_num += 1

        for seg in segments:
            joined_length = sum(len(t) + 1 for t in buffer_texts) + len(seg.text)
            if seg.speaker != buffer_speaker or joined_length > self.max_chars:
                _flush()
                buffer_speaker = seg.speaker
                buffer_texts = [seg.text]
                buffer_start = position
            else:
                buffer_texts.append(seg.text)
            position += len(seg.text) + 1

        _flush()
        return chunks
