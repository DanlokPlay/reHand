"""First-run setup checks without network, camera or system mouse."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


spec=importlib.util.spec_from_file_location('public_hamer_setup',Path(__file__).parents[1]/'tools/hamer_distribution_setup.py')
setup=importlib.util.module_from_spec(spec)
spec.loader.exec_module(setup)


class Response:
    def __init__(self,data,status=200):
        self.data=data;self.status=status;self.headers={'Content-Length':str(len(data))}
    def __enter__(self):return self
    def __exit__(self,*args):pass
    def read(self,size):
        data,self.data=self.data[:size],self.data[size:]
        return data


class DistributionSetupTests(unittest.TestCase):
    def setUp(self):
        self.directory=tempfile.TemporaryDirectory(prefix='HaMeR portable ')
        self.root=Path(self.directory.name).resolve()
        self.addCleanup(self.directory.cleanup)
        self.payload=b'checked model bytes'
        self.sha=hashlib.sha256(self.payload).hexdigest()

    def test_existing_verified_download_needs_no_network(self):
        target=self.root/'weights.bin';target.write_bytes(self.payload)
        with patch.object(setup.urllib.request,'urlopen',side_effect=AssertionError('network used')):
            self.assertEqual(setup.download('https://example.invalid/model',target,self.sha,lambda _:None),target)

    def test_resumes_partial_download(self):
        target=self.root/'weights.bin';target.with_suffix('.bin.part').write_bytes(self.payload[:6])
        with patch.object(setup.urllib.request,'urlopen',return_value=Response(self.payload[6:],206)) as request:
            setup.download('https://example.invalid/model',target,self.sha,lambda _:None)
        self.assertEqual(request.call_args.args[0].get_header('Range'),'bytes=6-')
        self.assertEqual(target.read_bytes(),self.payload)

    def test_server_ignoring_range_restarts_partial_file(self):
        target=self.root/'weights.bin';target.with_suffix('.bin.part').write_bytes(b'old partial')
        with patch.object(setup.urllib.request,'urlopen',return_value=Response(self.payload)):
            setup.download('https://example.invalid/model',target,self.sha,lambda _:None)
        self.assertEqual(target.read_bytes(),self.payload)

    def test_bad_hash_does_not_publish_download(self):
        target=self.root/'weights.bin'
        with patch.object(setup.urllib.request,'urlopen',return_value=Response(b'broken')):
            with self.assertRaises(ValueError):setup.download('https://example.invalid/model',target,self.sha,lambda _:None)
        self.assertFalse(target.exists())

    def test_config_resolves_moved_bundle_and_keeps_mano_external(self):
        weights=self.root/'hamer.ckpt';weights.write_bytes(self.payload)
        private=self.root/'private';private.mkdir()
        mano=private/'MANO_RIGHT.pkl';mano.write_bytes(b'private placeholder')
        bundle=self.root/'moved bundle';bundle.mkdir()
        output=self.root/'settings/runtime.json'
        with patch.object(setup,'ROOT',bundle),patch.object(setup,'WEIGHTS_SHA',self.sha):
            setup.configure(weights,mano,output)
        config=json.loads(output.read_text('utf8'))
        self.assertEqual(config['python'],str(bundle/'runtime/python/python.exe'))
        self.assertEqual(config['mano'],str(private))
        self.assertFalse((bundle/'MANO_RIGHT.pkl').exists())

    def test_complete_bundle_starts_without_network_or_wizard(self):
        data=self.root/'data';(data/'mano').mkdir(parents=True)
        (data/'hamer.ckpt').write_bytes(self.payload)
        (data/'mano/MANO_RIGHT.pkl').write_bytes(b'private model')
        (data/'mano_mean_params.npz').write_bytes(b'mean')
        settings=self.root/'settings';settings.mkdir()
        (settings/'distribution-paths.json').write_text(json.dumps(dict(weights='old missing weights',mano='old missing MANO')))
        with patch.object(setup,'ROOT',self.root),patch.object(setup,'HOME',settings),\
                patch.object(setup,'start',return_value=0) as start,\
                patch.object(setup,'wizard',side_effect=AssertionError('wizard opened')),\
                patch.object(setup.urllib.request,'urlopen',side_effect=AssertionError('network used')):
            self.assertEqual(setup.main([]),0)
        config=json.loads((settings/'distribution-runtime.json').read_text('utf8'))
        self.assertEqual(config['weights'],str(data/'hamer.ckpt'))
        self.assertEqual(config['mano'],str(data/'mano'))
        start.assert_called_once()

    def test_partial_bundle_does_not_claim_offline_ready(self):
        data=self.root/'data';data.mkdir()
        (data/'hamer.ckpt').write_bytes(self.payload)
        with patch.object(setup,'ROOT',self.root):
            self.assertIsNone(setup.bundled_assets())


if __name__=='__main__':unittest.main()
