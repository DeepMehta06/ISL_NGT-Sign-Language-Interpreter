import zipfile

import pytest

from backend.phase3.data.archive_extractor import MultiPartReader


@pytest.fixture
def three_parts(tmp_path):
    """Three files whose concatenation is 0..29 as bytes, split unevenly (10/7/13)."""
    data = bytes(range(30))
    chunks = [data[0:10], data[10:17], data[17:30]]
    paths = []
    for i, chunk in enumerate(chunks):
        p = tmp_path / f"part_{i}"
        p.write_bytes(chunk)
        paths.append(p)
    return paths, data


class TestMultiPartReader:
    def test_full_read_matches_concatenation(self, three_parts):
        paths, data = three_parts
        with MultiPartReader(paths) as r:
            assert r.read() == data

    def test_read_in_small_chunks_spanning_boundaries(self, three_parts):
        paths, data = three_parts
        with MultiPartReader(paths) as r:
            out = bytearray()
            while True:
                chunk = r.read(3)
                if not chunk:
                    break
                out += chunk
            assert bytes(out) == data

    def test_seek_from_start(self, three_parts):
        paths, data = three_parts
        with MultiPartReader(paths) as r:
            r.seek(9)
            assert r.read(3) == data[9:12]  # spans part 0 -> part 1 boundary

    def test_seek_from_current(self, three_parts):
        paths, data = three_parts
        with MultiPartReader(paths) as r:
            r.read(5)
            r.seek(2, 1)
            assert r.tell() == 7
            assert r.read(2) == data[7:9]

    def test_seek_from_end(self, three_parts):
        paths, data = three_parts
        with MultiPartReader(paths) as r:
            r.seek(-5, 2)
            assert r.read() == data[-5:]

    def test_tell_tracks_position(self, three_parts):
        paths, _ = three_parts
        with MultiPartReader(paths) as r:
            assert r.tell() == 0
            r.read(4)
            assert r.tell() == 4

    def test_total_size(self, three_parts):
        paths, data = three_parts
        r = MultiPartReader(paths)
        assert r._total_size == len(data)

    def test_read_exact_boundary(self, three_parts):
        paths, data = three_parts
        with MultiPartReader(paths) as r:
            assert r.read(10) == data[0:10]  # exactly part 0
            assert r.read(7) == data[10:17]  # exactly part 1

    def test_usable_as_zipfile_source(self, tmp_path):
        # Build a real zip, split its bytes into 3 arbitrary chunks, then verify
        # zipfile can read it back correctly through MultiPartReader with no
        # concatenated copy ever touching disk.
        zip_path = tmp_path / "test.zip"
        with zipfile.ZipFile(zip_path, "w") as zf:
            zf.writestr("a.pose", b"hello world" * 100)
            zf.writestr("b.pose", b"second file contents" * 50)

        raw = zip_path.read_bytes()
        third = len(raw) // 3
        chunks = [raw[:third], raw[third : 2 * third], raw[2 * third :]]
        part_paths = []
        for i, chunk in enumerate(chunks):
            p = tmp_path / f"zip_part_{i}"
            p.write_bytes(chunk)
            part_paths.append(p)

        with MultiPartReader(part_paths) as reader, zipfile.ZipFile(reader) as zf:
            names = zf.namelist()
            assert "a.pose" in names
            assert "b.pose" in names
            assert zf.read("a.pose") == b"hello world" * 100
            assert zf.read("b.pose") == b"second file contents" * 50
