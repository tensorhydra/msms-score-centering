"""Offline checks of the published inventory and downloader."""
import hashlib
import io
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import checkpoints


class ModelTests(unittest.TestCase):
    def test_scope_and_digests(self):
        records = checkpoints.catalog()
        self.assertEqual(len(records), 38)
        self.assertEqual(len({r['asset'] for r in records}), 38)
        self.assertEqual([len(checkpoints.catalog(g)) for g in
                          ('exposure', 'pairwise', 'controls')], [24, 12, 2])
        items = (checkpoints.ROOT/'results'/'weights.sha256').read_text().splitlines()
        self.assertEqual({p: h for h,p in (s.split('  ',1) for s in items)},
                         {r['path']:r['sha256'] for r in checkpoints.catalog('study')})
        for r in records:
            self.assertTrue(r['path'].startswith('cache/'))
            self.assertEqual(Path(r['path']).name,r['asset'])
            self.assertTrue(r['asset'].endswith('.safetensors'))

    def test_verified_install_and_cache_hit(self):
        entry = dict(path='cache/sub/sample.safetensors', asset='sample.safetensors',
                     sha256=hashlib.sha256(b'abc').hexdigest(),size=3)
        with tempfile.TemporaryDirectory() as tmp, patch.object(checkpoints,'ROOT',Path(tmp)):
            with patch.object(checkpoints,'urlopen',return_value=io.BytesIO(b'abc')) as fetch:
                path=checkpoints.obtain(entry)
                self.assertEqual(path.read_bytes(),b'abc')
                self.assertEqual(checkpoints.obtain(entry),path)
                fetch.assert_called_once()
                path.write_bytes(b'xyz')
                with self.assertRaises(ValueError):
                    checkpoints.obtain(entry)
                self.assertEqual(path.read_bytes(),b'xyz')

    def test_reject_bad_download(self):
        entry = dict(path='cache/sample.safetensors', asset='sample.safetensors',
                     sha256=hashlib.sha256(b'abc').hexdigest(),size=3)
        with tempfile.TemporaryDirectory() as tmp, patch.object(checkpoints,'ROOT',Path(tmp)):
            for body in [b'xyz',b'1234',b'']:
                with patch.object(checkpoints,'urlopen',return_value=io.BytesIO(body)):
                    with self.assertRaises(ValueError):
                        checkpoints.obtain(entry)
                self.assertFalse((Path(tmp)/entry['path']).exists())


if __name__=='__main__':
    unittest.main()
