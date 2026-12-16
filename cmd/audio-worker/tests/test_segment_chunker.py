import pytest
from segment_chunker import SegmentChunker, _simple_chunk

from pkg.audio_client.models import AudioSegment, TranscriptionResult


class TestSegmentChunker:
    """Tests for SegmentChunker."""

    def test_basic_chunking_no_segments(self):
        """Test fallback to simple chunking when no segments."""
        result = TranscriptionResult(text="Short text")
        chunker = SegmentChunker(max_chars=50)
        chunks = chunker.chunk(result)

        assert len(chunks) == 1
        assert chunks[0]["text"] == "Short text"
        assert "chunk_id" in chunks[0]
        assert "start_offset" in chunks[0]
        assert "end_offset" in chunks[0]
        assert "token_count" in chunks[0]

    def test_diarized_segments_grouped_by_speaker(self):
        """Test chunking with diarized segments grouped by speaker."""
        segments = [
            AudioSegment(start=0.0, end=5.2, text="Hola, buenos días.", speaker="int1"),
            AudioSegment(start=5.3, end=10.1, text="Buenas, ¿en qué le puedo ayudar?", speaker="int2"),
            AudioSegment(start=10.2, end=15.0, text="Tengo un problema con mi factura.", speaker="int2"),
        ]
        result = TranscriptionResult(
            text="Full text",
            segments=segments,
        )
        chunker = SegmentChunker(max_chars=1500)
        chunks = chunker.chunk(result)

        assert [(c["speaker"], c["text"]) for c in chunks] == [
            ("int1", "Hola, buenos días."),
            ("int2", "Buenas, ¿en qué le puedo ayudar? Tengo un problema con mi factura."),
        ]

    def test_max_char_limit_splits_chunk(self):
        """Test max char limit splits a single speaker turn into multiple chunks."""
        segments = [
            AudioSegment(start=0.0, end=10.0, text="A" * 2000, speaker="int1"),
        ]
        result = TranscriptionResult(text="Long text", segments=segments)
        chunker = SegmentChunker(max_chars=500)
        chunks = chunker.chunk(result)

        assert len(chunks) > 1
        assert all(c["speaker"] == "int1" for c in chunks)

    @pytest.mark.parametrize("max_chars", [20, 45, 1500])
    def test_offsets_are_character_positions_in_text(self, max_chars):
        """Test every chunk is the slice of the transcript text given by its offsets."""
        texts = ["Buenas tardes.", "Hoy vamos a hablar de Puno, donde nació mi abuela.", "Y luego se fue a Lima."]
        segments = [AudioSegment(start=float(i), end=float(i + 1), text=text) for i, text in enumerate(texts)]
        result = TranscriptionResult(text=" ".join(texts), segments=segments)
        chunks = SegmentChunker(max_chars=max_chars).chunk(result)

        assert [result.text[c["start_offset"] : c["end_offset"]] for c in chunks] == [c["text"] for c in chunks]

    @pytest.mark.parametrize("max_chars", [20, 45, 1500])
    def test_offsets_with_speakers_are_character_positions_in_text(self, max_chars):
        """Test chunks of diarized segments are still the slices of the transcript text given by their offsets."""
        turns = [("int1", "Buenas tardes."), ("int2", "Hoy vamos a hablar de Puno."), ("int2", "Y de Lima.")]
        segments = [
            AudioSegment(start=float(i), end=float(i + 1), text=text, speaker=speaker)
            for i, (speaker, text) in enumerate(turns)
        ]
        result = TranscriptionResult(text=" ".join(text for _, text in turns), segments=segments)
        chunks = SegmentChunker(max_chars=max_chars).chunk(result)

        assert [result.text[c["start_offset"] : c["end_offset"]] for c in chunks] == [c["text"] for c in chunks]
        assert chunks[0]["speaker"] == "int1" and chunks[-1]["speaker"] == "int2"

    def test_chunks_without_speakers_have_no_speaker_field(self):
        """Test a transcript without diarization gives chunks without a speaker field."""
        segments = [
            AudioSegment(start=0.0, end=1.0, text="Buenas tardes."),
            AudioSegment(start=1.0, end=2.0, text="Hola."),
        ]
        result = TranscriptionResult(text="Buenas tardes. Hola.", segments=segments)
        chunks = SegmentChunker(max_chars=1500).chunk(result)

        assert [c["text"] for c in chunks] == ["Buenas tardes. Hola."]
        assert "speaker" not in chunks[0]

    def test_spaces_between_segments_count_towards_max_chars(self):
        """Test a segment that only fits without the joining spaces starts a new chunk instead of being cut."""
        texts = ["Sí.", "Claro que sí.", "Vale.", "Muy bien."]
        segments = [AudioSegment(start=float(i), end=float(i + 1), text=text) for i, text in enumerate(texts)]
        result = TranscriptionResult(text=" ".join(texts), segments=segments)
        chunks = SegmentChunker(max_chars=30).chunk(result)

        assert [c["text"] for c in chunks] == ["Sí. Claro que sí. Vale.", "Muy bien."]

    def test_output_format_matches_chunk_text(self):
        """Test output format matches chunk_text() structure."""
        result = TranscriptionResult(text="Sample text for chunking")
        chunker = SegmentChunker()
        chunks = chunker.chunk(result)

        assert all(
            "chunk_id" in c and "text" in c and "start_offset" in c and "end_offset" in c and "token_count" in c
            for c in chunks
        )

    def test_simple_chunk_format(self):
        """Test _simple_chunk produces correct format."""
        chunks = _simple_chunk("Hello world test", 10)

        assert all(
            "chunk_id" in c and "text" in c and "start_offset" in c and "end_offset" in c and "token_count" in c
            for c in chunks
        )
