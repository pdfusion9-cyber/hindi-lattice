from __future__ import annotations

import unittest

from text_chunking import split_text_chunks


class TextChunkingTests(unittest.TestCase):
    def test_empty_and_whitespace_input_returns_no_chunks(self):
        self.assertEqual([], split_text_chunks(" \r\n \t "))

    def test_chunks_respect_requested_upper_bound(self):
        text = ("A" * 520 + "\n") * 9
        chunks = split_text_chunks(text, chunk_chars=600, overlap_chars=40)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(all(0 < len(chunk) <= 600 for chunk in chunks))

    def test_overlap_preserves_boundary_text(self):
        text = " ".join(f"token{i}" for i in range(500))
        chunks = split_text_chunks(text, chunk_chars=512, overlap_chars=64)
        self.assertGreater(len(chunks), 1)
        self.assertTrue(set(chunks[0].split()[-5:]) & set(chunks[1].split()[:5]))

    def test_invalid_sizes_are_rejected(self):
        with self.assertRaises(ValueError):
            split_text_chunks("x" * 800, chunk_chars=128)
        with self.assertRaises(ValueError):
            split_text_chunks("x" * 800, chunk_chars=512, overlap_chars=512)


if __name__ == "__main__":
    unittest.main(verbosity=2)
