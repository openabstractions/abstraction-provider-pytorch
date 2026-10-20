"""Tiny offline fixtures for manifest-owned PyTorch input bundle production."""

import copy
import hashlib
import io
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest import mock
import zipfile

# The producer is the script beside this test, imported by its own folder.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import pytorch_engine as engine  # noqa: E402


def fixture(root):
    python, source = root / "python", root / "source"
    wheel_folders = [root / "cache-one", root / "cache-two"]
    selected = {
        "python/LICENSE.txt": b"interpreter licence",
        "python/Lib/os.py": b"stdlib fixture",
        "python/python.exe": b"interpreter fixture",
        "source/LICENSE": b"Hummingbird licence",
        "source/NOTICES": b"Hummingbird notices",
        "source/infer/models/fixture.py": b"reviewed source",
        "wheels/fixture-1.0-py3-none-any.whl": b"selected wheel",
    }
    inputs = {}
    for name, data in selected.items():
        prefix, relative = name.split("/", 1)
        folder = {"python": python, "source": source, "wheels": wheel_folders[1] / "nested"}[prefix]
        path = folder.joinpath(*relative.split("/"))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        inputs[name] = path
    wrong_wheel = wheel_folders[0] / "fixture-1.0-py3-none-any.whl"
    wrong_wheel.parent.mkdir(parents=True)
    wrong_wheel.write_bytes(b"incorrect data")
    for path in (python / "Scripts" / "unselected.exe", source / "README.md",
                 wheel_folders[1] / "unselected-1.0-py3-none-any.whl"):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"unselected fixture")
    manifest = {"Files": [{"Path": name, "Size": len(data),
                           "SHA256": hashlib.sha256(data).hexdigest()}
                          for name, data in sorted(selected.items())]}
    return python, wheel_folders, source, manifest, selected, inputs


class InputBundle(unittest.TestCase):
    def test_exact_owner_roster_derives_identical_bytes_twice(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            python, wheels, source, manifest, selected, _ = fixture(root)
            bundles = [root / name / engine.BUNDLE_NAME for name in ("first", "second")]
            identities = [engine.derive(python, wheels, source, bundle, manifest) for bundle in bundles]
            self.assertEqual(bundles[0].read_bytes(), bundles[1].read_bytes())
            self.assertEqual(identities[0], identities[1])
            self.assertEqual(identities[0], {"name": engine.BUNDLE_NAME,
                             "size_bytes": bundles[0].stat().st_size,
                             "sha256": hashlib.sha256(bundles[0].read_bytes()).hexdigest()})
            self.assertEqual(engine.verify_bundle(bundles[0], manifest), identities[0])
            with zipfile.ZipFile(bundles[0]) as archive:
                self.assertEqual(archive.namelist(), sorted(selected))
                for info in archive.infolist():
                    self.assertEqual(archive.read(info), selected[info.filename])
                    self.assertEqual(info.compress_type, zipfile.ZIP_STORED)
                    self.assertEqual(info.date_time, (1980, 1, 1, 0, 0, 0))
                    self.assertEqual(info.create_system, 3)
                    self.assertEqual(info.external_attr, 0o100644 << 16)

    def test_prepare_writes_only_the_pinned_manifest_and_bundle(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            python, wheels, source, manifest, _, _ = fixture(root)
            manifest_bytes = (json.dumps(manifest) + "\n").encode("utf-8")
            reference = engine.derive(python, wheels, source, root / "reference" / engine.BUNDLE_NAME, manifest)
            pins = {engine.BUNDLE_NAME: {"size_bytes": reference["size_bytes"], "sha256": reference["sha256"]},
                    engine.MANIFEST_NAME: {"size_bytes": len(manifest_bytes),
                                           "sha256": hashlib.sha256(manifest_bytes).hexdigest()}}
            calls = []

            def run(command, **_):
                calls.append(command)
                return mock.Mock(returncode=0, stdout=manifest_bytes, stderr=b"")

            out = root / "prepared"
            with mock.patch.object(engine, "INPUT_PINS", pins):
                self.assertEqual(engine.prepare(root / "pytorchd.exe", python, wheels, source, out, run=run),
                                 {"name": engine.BUNDLE_NAME, **pins[engine.BUNDLE_NAME]})
                self.assertEqual(calls[0][:5], [str(root / "pytorchd.exe"), "setup", "inputs", "--python-home", str(python)])
                self.assertEqual((out / engine.MANIFEST_NAME).read_bytes(), manifest_bytes)
                # A second prepare verifies the bundle it finds instead of writing again.
                engine.prepare(root / "pytorchd.exe", python, wheels, source, out, run=run)
                # Another roster than the reviewed one writes nothing.
                changed = root / "changed"
                other = mock.Mock(returncode=0, stdout=manifest_bytes + b" ", stderr=b"")
                with self.assertRaisesRegex(ValueError, "differs from the reviewed pin"):
                    engine.prepare(root / "pytorchd.exe", python, wheels, source, changed, run=lambda *a, **k: other)
                self.assertFalse(changed.exists())

    def test_current_pins_and_supplied_wheel_folders_are_required(self):
        for name in ("python/python.exe", "source/infer/models/fixture.py", "source/NOTICES",
                     "wheels/fixture-1.0-py3-none-any.whl"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                python, wheels, source, manifest, _, inputs = fixture(root)
                original = inputs[name].read_bytes()
                inputs[name].write_bytes(b"x" * len(original))
                bundle = root / engine.BUNDLE_NAME
                with self.assertRaisesRegex(ValueError, "current pin"):
                    engine.derive(python, wheels, source, bundle, manifest)
                self.assertFalse(bundle.exists())
                self.assertFalse(bundle.with_name(bundle.name + ".partial").exists())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            python, wheels, source, manifest, _, _ = fixture(root)
            with self.assertRaisesRegex(ValueError, "no supplied wheel"):
                engine.derive(python, wheels[:1], source, root / engine.BUNDLE_NAME, manifest)
            changed = copy.deepcopy(manifest)
            changed["Files"][0]["Size"] += 1
            with self.assertRaisesRegex(ValueError, "current pin"):
                engine.derive(python, wheels, source, root / engine.BUNDLE_NAME, changed)

    def test_bytes_changed_after_selection_are_refused_before_replacement(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            python, wheels, source, manifest, _, inputs = fixture(root)
            bundle = root / engine.BUNDLE_NAME
            bundle.write_bytes(b"existing artifact")
            original = engine._input_paths

            def changed_after_selection(*args):
                paths = original(*args)
                inputs["source/NOTICES"].write_bytes(b"changed after selection")
                return paths

            with mock.patch.object(engine, "_input_paths", side_effect=changed_after_selection):
                with self.assertRaisesRegex(ValueError, "changed during bundle writing"):
                    engine.derive(python, wheels, source, bundle, manifest)
            self.assertEqual(bundle.read_bytes(), b"existing artifact")
            self.assertFalse(bundle.with_name(bundle.name + ".partial").exists())

    def test_manifest_format_and_sorted_unique_roster_are_required(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, _, _, manifest, _, _ = fixture(root)
            for files in ([], list(reversed(manifest["Files"])),
                          manifest["Files"] + [manifest["Files"][-1]]):
                with self.subTest(files=files), self.assertRaises(ValueError):
                    engine.manifest_files({"Files": files})
            for field, value in (("Size", -1), ("Size", True), ("SHA256", "A" * 64)):
                changed = copy.deepcopy(manifest)
                changed["Files"][0][field] = value
                with self.subTest(field=field, value=value), self.assertRaises(ValueError):
                    engine.manifest_files(changed)
            path = root / engine.MANIFEST_NAME
            path.write_text('{"Files":[],"Files":[]}', encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "duplicate"):
                engine.load_manifest(path)

    def test_bundle_count_roster_bytes_and_metadata_are_verified(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, _, _, manifest, selected, _ = fixture(root)
            bundle = root / engine.BUNDLE_NAME
            for invalid in ("missing", "extra", "order", "bytes", "time", "mode", "compression", "comment", "metadata", "local date"):
                with self.subTest(invalid=invalid):
                    entries = list(selected.items())
                    if invalid == "missing":
                        entries.pop()
                    elif invalid == "extra":
                        entries.append(("source/README.md", b"unselected"))
                    elif invalid == "order":
                        entries.reverse()
                    with zipfile.ZipFile(bundle, "w") as archive:
                        if invalid == "comment":
                            archive.comment = b"different metadata"
                        for index, (name, data) in enumerate(entries):
                            info = engine._zip_info({"Path": name, "Size": len(data)})
                            if index == 0:
                                if invalid == "bytes":
                                    data = b"x" * len(data)
                                elif invalid == "time":
                                    info.date_time = (2000, 1, 1, 0, 0, 0)
                                elif invalid == "mode":
                                    info.external_attr = 0o100755 << 16
                                elif invalid == "compression":
                                    info.compress_type = zipfile.ZIP_DEFLATED
                                elif invalid == "metadata":
                                    info.extra = b"\xfe\xca\x00\x00"
                            archive.writestr(info, data)
                    if invalid == "local date":
                        # Keep the payload and central directory unchanged.
                        with bundle.open("r+b") as output:
                            output.seek(12)
                            output.write(((20 << 9) | 33).to_bytes(2, "little"))
                    with self.assertRaisesRegex(ValueError, "roster|manifest|metadata"):
                        engine.verify_bundle(bundle, manifest)

    def test_zip64_headers_use_the_same_canonical_writer(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            python, wheels, source, manifest, _, _ = fixture(root)
            bundle = root / engine.BUNDLE_NAME
            # Exercise large-file/offset metadata using the same tiny bytes.
            with mock.patch.object(zipfile, "ZIP64_LIMIT", 1):
                result = engine.derive(python, wheels, source, bundle, manifest)
                self.assertEqual(engine.verify_bundle(bundle, manifest), result)

    def test_cli_derives_verifies_and_defaults_to_help(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            python, wheels, source, manifest, _, _ = fixture(root)
            path, bundle = root / engine.MANIFEST_NAME, root / engine.BUNDLE_NAME
            path.write_text(json.dumps(manifest), encoding="utf-8")
            with mock.patch("sys.stdout", new_callable=io.StringIO) as output:
                engine.main([])
                self.assertIn("derive", output.getvalue())
            with mock.patch("sys.stdout", new_callable=io.StringIO) as output:
                engine.main(["derive", "--manifest", str(path), "--python-home", str(python),
                             "--wheels", str(wheels[0]), "--wheels", str(wheels[1]),
                             "--source", str(source), "--bundle", str(bundle)])
                derived = json.loads(output.getvalue())
            with mock.patch("sys.stdout", new_callable=io.StringIO) as output:
                engine.main(["verify", "--manifest", str(path), "--bundle", str(bundle)])
                self.assertEqual(json.loads(output.getvalue()), derived)


class InputIntake(unittest.TestCase):
    def fixture(self, root):
        python, wheels, source, manifest, _, _ = fixture(root / "material")
        supplied = root / "retained"
        supplied.mkdir()
        manifest_path = supplied / engine.MANIFEST_NAME
        manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
        engine.derive(python, wheels, source, supplied / engine.BUNDLE_NAME, manifest)
        with zipfile.ZipFile(supplied / engine.SOURCE_NAME, 'w') as archive:
            archive.writestr('README.md', b'inert archived runtime source fixture')
        pins = {name: {"size_bytes": (supplied / name).stat().st_size,
                       "sha256": hashlib.sha256((supplied / name).read_bytes()).hexdigest()}
                for name in (engine.BUNDLE_NAME, engine.MANIFEST_NAME, engine.SOURCE_NAME)}
        sources = root / "sources.tsv"
        owner, candidate = "b" * 40, "a" * 40
        sources.write_text("id\trepo\tref\n" + "\n".join(
            key + "\t" + engine.INPUT_OWNER + "\t" + owner
            for key in ("pytorchimage", "pytorchengine")), encoding="utf-8")
        with mock.patch.dict(engine.INPUT_PINS, pins, clear=True):
            tag, identity = engine.input_seed(candidate, "0.4.0", owner)
        assets = [{"id": index, "name": name, "state": "uploaded", "size": pins[name]["size_bytes"],
                   "digest": "sha256:" + pins[name]["sha256"]}
                  for index, name in enumerate(pins, 10)]
        release = {"id": 7, "draft": True, "tag_name": tag, "target_commitish": candidate,
                   "body": json.dumps(identity, sort_keys=True) + "\n", "assets": assets}
        environment = {"GITHUB_ACTIONS": "true", "GITHUB_REPOSITORY": engine.INPUT_REPOSITORY,
                       "GITHUB_SHA": candidate, "GITHUB_RUN_ID": "123", "GITHUB_RUN_ATTEMPT": "2"}
        return supplied, sources, pins, release, environment

    def run_intake(self, root, supplied, sources, pins, release, environment, *, change=None,
                   bundle_id=10, manifest_id=11, source_id=12, output=None):
        downloaded = []
        def fetch(path):
            if path.endswith("/actions/runs/123"):
                return {"id": 123, "run_attempt": 2, "head_sha": "a" * 40,
                        "repository": {"full_name": engine.INPUT_REPOSITORY},
                        "head_repository": {"full_name": engine.INPUT_REPOSITORY},
                        "path": ".github/workflows/candidate.yml", "event": "workflow_dispatch"}
            if path.endswith("/releases/7"):
                return release
            return next(asset for asset in release["assets"] if path.endswith("/" + str(asset["id"])))
        def download(args, target):
            self.assertEqual(args[:3], ["api", "-H", "Accept: application/octet-stream"])
            identity = int(args[-1].rsplit("/", 1)[1])
            name = next(asset["name"] for asset in release["assets"] if asset["id"] == identity)
            data = (supplied / name).read_bytes()
            if change:
                data = change(name, data)
            target.write_bytes(data)
            downloaded.append(name)
        with mock.patch.dict(engine.INPUT_PINS, pins, clear=True):
            receipt = engine.intake_inputs(output or root / "intake", sources, "a" * 40, "0.4.0",
                7, bundle_id, manifest_id, 123, 2, fetch=fetch,
                optional_fetch=lambda path: {"object": {"type": "commit", "sha": "a" * 40}},
                download=download, environment=environment, source_id=source_id)
        return receipt, downloaded

    def test_exact_hosted_intake_records_actual_run_and_keeps_zip_bytes(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            supplied, sources, pins, release, environment = self.fixture(root)
            receipt, downloaded = self.run_intake(root, supplied, sources, pins, release, environment)
            self.assertEqual(set(downloaded), set(pins))
            self.assertEqual(receipt["mode"], "github-actions")
            self.assertEqual((receipt["run_id"], receipt["run_attempt"]), (123, 2))
            self.assertEqual(receipt["candidate_source"], "a" * 40)
            self.assertEqual(receipt["input_owner_commit"], "b" * 40)
            self.assertEqual(receipt["seed"]["assets"][engine.BUNDLE_NAME]["id"], 10)
            self.assertEqual((root / "intake" / engine.BUNDLE_NAME).read_bytes(),
                             (supplied / engine.BUNDLE_NAME).read_bytes())
            self.assertEqual(set(path.name for path in (root / "intake").iterdir()),
                             {*pins, "pytorch-input-receipt.json"})

    def test_local_or_wrong_run_receipt_is_refused_before_api_or_download(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, sources, pins, _, environment = self.fixture(root)
            for key, value in (("GITHUB_ACTIONS", "false"), ("GITHUB_SHA", "c" * 40),
                               ("GITHUB_RUN_ID", "124"), ("GITHUB_RUN_ATTEMPT", "1"),
                               ("GITHUB_REPOSITORY", "foreign/redist")):
                with self.subTest(key=key), mock.patch.dict(engine.INPUT_PINS, pins, clear=True), \
                        self.assertRaisesRegex(ValueError, "actual same-repository CI"):
                    engine.intake_inputs(root / "intake", sources, "a" * 40, "0.4.0", 7, 10, 11, 123, 2,
                        fetch=lambda path: self.fail("unexpected API"), optional_fetch=lambda path: None,
                        download=lambda args, path: self.fail("unexpected download"),
                        environment=dict(environment, **{key: value}))
            self.assertFalse((root / "intake").exists())

    def test_origin_source_draft_digest_and_exact_asset_ids_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            supplied, sources, pins, release, environment = self.fixture(root)
            changes = [{"draft": False}, {"target_commitish": "c" * 40}, {"tag_name": "v0.4.0"},
                       {"body": "foreign origin"}, {"assets": release["assets"] + [{"name": "foreign.zip"}]},
                       {"assets": [dict(release["assets"][0], digest="sha256:" + "0" * 64), release["assets"][1]]}]
            for changed in changes:
                with self.subTest(changed=changed), self.assertRaises(ValueError):
                    self.run_intake(root, supplied, sources, pins, dict(release, **changed), environment)
            with self.assertRaisesRegex(ValueError, "asset IDs"):
                self.run_intake(root, supplied, sources, pins, release, environment, bundle_id=999)
            for source_id in (None, True, 0, 10, 999):
                with self.subTest(source_id=source_id),self.assertRaisesRegex(ValueError,'asset ID'):
                    self.run_intake(root,supplied,sources,pins,release,environment,source_id=source_id)
            self.assertFalse((root / "intake").exists())

    def test_provider_source_disagreement_is_refused(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            _, sources, _, _, _ = self.fixture(root)
            sources.write_text("pytorchimage\t" + engine.INPUT_OWNER + "\t" + "b" * 40 + "\n"
                               + "pytorchengine\t" + engine.INPUT_OWNER + "\t" + "c" * 40 + "\n")
            with self.assertRaisesRegex(ValueError, "same exact commit"):
                engine.input_source(sources)

    def test_changed_downloaded_bytes_are_removed_without_a_success_receipt(self):
        for corrupt in (engine.BUNDLE_NAME, engine.MANIFEST_NAME, engine.SOURCE_NAME):
            with self.subTest(corrupt=corrupt), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                supplied, sources, pins, release, environment = self.fixture(root)
                def change(name, data):
                    return data[:-1] + bytes([data[-1] ^ 1]) if name == corrupt else data
                with self.assertRaises((ValueError, zipfile.BadZipFile)):
                    self.run_intake(root, supplied, sources, pins, release, environment, change=change)
                self.assertFalse((root / "intake").exists())

    def test_existing_output_and_foreign_file_are_preserved(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            supplied, sources, pins, release, environment = self.fixture(root)
            output = root / "intake"
            output.mkdir()
            foreign = output / "foreign.txt"
            foreign.write_bytes(b"owner file")
            with self.assertRaises(FileExistsError):
                self.run_intake(root, supplied, sources, pins, release, environment, output=output)
            self.assertEqual(foreign.read_bytes(), b"owner file")


class InputConsumption(unittest.TestCase):
    def fixture(self, root, change=None, *, candidate="a" * 40, run_id=123, attempt=2,
                intake_attempt=1):
        import types
        supplied, sources, pins, release, environment = InputIntake.fixture(self, root)
        environment.update(GITHUB_SHA=candidate, GITHUB_RUN_ID=str(run_id), GITHUB_RUN_ATTEMPT=str(attempt))
        with mock.patch.dict(engine.INPUT_PINS, pins, clear=True):
            tag, identity = engine.input_seed(candidate, "0.4.0", "b" * 40)
        release.update(tag_name=tag, target_commitish=candidate, body=json.dumps(identity, sort_keys=True) + "\n")
        run = {"id": run_id, "run_attempt": attempt, "head_sha": candidate, "repository": {"full_name": engine.INPUT_REPOSITORY},
               "head_repository": {"full_name": engine.INPUT_REPOSITORY},
               "path": ".github/workflows/candidate.yml", "event": "workflow_dispatch"}
        jobs = [{"name": "pytorch-input", "run_id": run_id, "run_attempt": intake_attempt, "head_sha": candidate,
                 "status": "completed", "conclusion": "success"}]
        manifest = engine.load_manifest(supplied / engine.MANIFEST_NAME)
        with mock.patch.dict(engine.INPUT_PINS, pins, clear=True):
            assets = engine.input_assets(release, candidate, "0.4.0", "b" * 40, complete=True)
            receipt = engine.input_receipt(candidate, "0.4.0", "b" * 40, run_id, intake_attempt, 7, assets, manifest)
        files = [(name, (supplied / name).read_bytes()) for name in pins]
        files.append(("pytorch-input-receipt.json", (json.dumps(receipt) + "\n").encode()))
        if change:
            change(files)
        blob = io.BytesIO()
        with zipfile.ZipFile(blob, "w") as archive:
            for name, data in files:
                archive.writestr(name, data)
        data = blob.getvalue()
        artifact = {"id": 456, "name": f"abstraction-pytorch-inputs-{intake_attempt}", "expired": False,
                    "digest": "sha256:" + hashlib.sha256(data).hexdigest(), "size_in_bytes": len(data),
                    "workflow_run": {"id": run_id, "head_sha": candidate}}
        state = {"run": run, "jobs": jobs, "artifacts": [artifact], "downloaded": [],
                 "consumer": (candidate, run_id, attempt)}
        publication = engine.input_publication()
        def fetch(path):
            if "/jobs?" in path:
                return {"jobs": state["jobs"]}
            if "/artifacts?" in path:
                return {"artifacts": state["artifacts"]}
            return state["run"]
        def download(args, target):
            self.assertEqual(args, ["api", "repos/" + engine.INPUT_REPOSITORY + "/actions/artifacts/456/zip"])
            target.write_bytes(data)
            state["downloaded"].append(args)
        owner = types.SimpleNamespace(inspect=lambda repo, run_id: publication.inspect(repo, run_id, fetch=fetch),
                                      producer_attempt=publication.producer_attempt,
                                      run_artifact=publication.run_artifact, download=download)
        return sources, pins, environment, state, owner

    def consume(self, root, fixture, source_id=12):
        sources, pins, environment, state, owner = fixture
        candidate, run_id, attempt = state["consumer"]
        with mock.patch.dict(engine.INPUT_PINS, pins, clear=True):
            return engine.consume_inputs(root / "consumed", sources, candidate, "0.4.0",
                7, 10, 11, 456, run_id, attempt, publication=owner, environment=environment, source_id=source_id)

    def captured_job(self, *, copied):
        # Exact execution/creation metadata from run44580193519. The archive in
        # these tests remains the tiny controlled fixture, not a hosted intake.
        return dict(id=135780305415 if copied else 135794907340, name="pytorch-input",
            run_id=44580193519, run_attempt=2 if copied else 3,
            head_sha="2442380aad5a1c9e8180900d5adf8fd6c9110377", status="completed", conclusion="success",
            created_at="2026-11-19T18:18:21Z" if copied else "2026-11-19T18:41:40Z",
            started_at="2026-11-19T17:43:35Z" if copied else "2026-11-19T18:41:42Z",
            completed_at="2026-11-19T17:44:42Z" if copied else "2026-11-19T18:42:26Z")

    def test_copied_success_uses_physical_intake_and_genuine_new_execution_uses_its_own(self):
        for copied in (True, False):
            with self.subTest(copied=copied), tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);job=self.captured_job(copied=copied)
                supplied=self.fixture(root,candidate=job['head_sha'],run_id=job['run_id'],
                    attempt=job['run_attempt'],intake_attempt=1 if copied else 3)
                supplied[3]['jobs']=[job]
                supplied[3]['artifacts'][0]['created_at']='2026-11-19T17:44:40Z' if copied else '2026-11-19T18:42:23Z'
                receipt=self.consume(root,supplied)
                self.assertEqual(receipt['intake_attempt'],1 if copied else 3)
                self.assertEqual(receipt['run_attempt'],job['run_attempt'])
                self.assertEqual(json.loads((root/'consumed/pytorch-input-receipt.json').read_bytes())['run_attempt'],
                                 receipt['intake_attempt'])

    def test_copied_intake_requires_exact_execution_window_and_unambiguous_current_authority(self):
        changes=[('job',{'created_at':'2026-11-19T17:43:34Z'}),('job',{'created_at':None}),
            ('job',{'completed_at':'invalid'}),('job',{'head_sha':'c'*40}),('job',{'run_id':123}),
            ('job',{'conclusion':'failure'}),('job',self.captured_job(copied=False)),
            ('artifact',{'created_at':'2026-11-19T18:19:00Z'}),('artifact',{'name':None}),
            ('artifact',{'created_at':None}),('artifact',{'name':'abstraction-pytorch-inputs-3'}),
            ('duplicate',{})]
        for target,change in changes:
            with self.subTest(target=target,change=change),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);job=self.captured_job(copied=True)
                supplied=self.fixture(root,candidate=job['head_sha'],run_id=job['run_id'],attempt=3)
                supplied[3]['jobs']=[job]
                artifact=supplied[3]['artifacts'][0];artifact['created_at']='2026-11-19T17:44:40Z'
                if target=='duplicate':supplied[3]['artifacts'].append(dict(artifact,id=457))
                else:(job if target=='job' else artifact).update(change)
                with self.assertRaises(ValueError):self.consume(root,supplied)
                self.assertEqual(supplied[3]['downloaded'],[])

    def test_source_archive_id_and_bytes_stay_bound_to_the_original_intake(self):
        for identity in (None,True,0,10,999):
            with self.subTest(identity=identity),tempfile.TemporaryDirectory() as temporary:
                root=Path(temporary);supplied=self.fixture(root)
                with self.assertRaises(ValueError):self.consume(root,supplied,source_id=identity)
                self.assertFalse((root/'consumed').exists())
                if identity!=999:self.assertEqual(supplied[3]['downloaded'],[])
        def changed(files):
            for i,(name,data) in enumerate(files):
                if name==engine.SOURCE_NAME:files[i]=(name,b'x'*len(data))
        with tempfile.TemporaryDirectory() as temporary:
            root=Path(temporary);supplied=self.fixture(root,changed)
            with self.assertRaisesRegex(ValueError,'source archive differs'):self.consume(root,supplied)
            self.assertFalse((root/'consumed').exists())

    def test_successful_previous_intake_attempt_is_bound_to_actual_artifact_and_consumer(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = self.fixture(root)
            receipt = self.consume(root, fixture)
            self.assertEqual((receipt["intake_attempt"], receipt["run_attempt"]), (1, 2))
            self.assertEqual(receipt["artifact"]["id"], 456)
            internal = json.loads((root / "consumed/pytorch-input-receipt.json").read_text())
            self.assertNotIn("artifact", internal)
            self.assertEqual(set(path.name for path in (root / "consumed").iterdir()),
                             {*fixture[1], "pytorch-input-receipt.json", "pytorch-consumer-receipt.json"})

    def test_newest_failure_or_skip_supersedes_old_success_before_download(self):
        for conclusion in ("failure", "skipped", "cancelled"):
            with self.subTest(conclusion=conclusion), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                fixture = self.fixture(root)
                fixture[3]["jobs"].append(dict(fixture[3]["jobs"][0], run_attempt=2, conclusion=conclusion))
                with self.assertRaisesRegex(ValueError, "newest PyTorch intake"):
                    self.consume(root, fixture)
                self.assertEqual(fixture[3]["downloaded"], [])

    def test_wrong_repository_source_event_or_workflow_is_refused_before_download(self):
        changes = [{"repository": {"full_name": "foreign/redist"}}, {"head_sha": "c" * 40},
                   {"event": "push"}, {"path": ".github/workflows/other.yml"}, {"run_attempt": 1}]
        for change in changes:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                fixture = self.fixture(root)
                fixture[3]["run"].update(change)
                with self.assertRaises(ValueError):
                    self.consume(root, fixture)
                self.assertEqual(fixture[3]["downloaded"], [])

    def test_ambiguous_expired_wrong_id_digest_or_run_artifacts_are_refused(self):
        changes = [{"expired": True}, {"id": 457}, {"digest": "absent"},
                   {"workflow_run": {"id": 124, "head_sha": "a" * 40}}, {"size_in_bytes": 2**32}]
        for change in changes:
            with self.subTest(change=change), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                fixture = self.fixture(root)
                fixture[3]["artifacts"][0].update(change)
                with self.assertRaises(ValueError):
                    self.consume(root, fixture)
                self.assertEqual(fixture[3]["downloaded"], [])
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = self.fixture(root)
            fixture[3]["artifacts"].append(dict(fixture[3]["artifacts"][0], id=457))
            with self.assertRaisesRegex(ValueError, "ambiguous"):
                self.consume(root, fixture)

    def test_changed_outer_digest_or_receipt_refuses_and_removes_only_owned_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = self.fixture(root)
            fixture[3]["artifacts"][0]["digest"] = "sha256:" + "0" * 64
            with self.assertRaisesRegex(ValueError, "bytes differ"):
                self.consume(root, fixture)
            self.assertFalse((root / "consumed").exists())
        def changed(files):
            receipt = json.loads(files[-1][1])
            receipt["run_attempt"] = 2
            files[-1] = (files[-1][0], json.dumps(receipt).encode())
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture = self.fixture(root, changed)
            with self.assertRaisesRegex(ValueError, "intake receipt differs"):
                self.consume(root, fixture)
            self.assertFalse((root / "consumed").exists())

    def test_outer_roster_nested_duplicate_wrong_size_or_link_members_fail_closed(self):
        def extra(files):
            files.append(("foreign.txt", b"foreign"))
        def nested(files):
            files[0] = ("nested/" + files[0][0], files[0][1])
        def duplicate(files):
            files[1] = files[0]
        def size(files):
            files[0] = (files[0][0], files[0][1][:-1])
        def oversized_receipt(files):
            files[-1] = (files[-1][0], b"x" * (1024 * 1024 + 1))
        def symlink(files):
            item = zipfile.ZipInfo(files[0][0])
            item.create_system = 3
            item.external_attr = 0o120777 << 16
            files[0] = (item, files[0][1])
        for change in (extra, nested, duplicate, size, oversized_receipt, symlink):
            with self.subTest(change=change.__name__), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                fixture = self.fixture(root, change)
                with self.assertRaises(ValueError):
                    self.consume(root, fixture)
                self.assertFalse((root / "consumed").exists())

class ReleaseInputs(unittest.TestCase):
    def test_final_urls_and_catalogue_keep_the_retained_input_identity(self):
        assets = engine.release_assets('v0.8.0')
        self.assertEqual(set(assets), {engine.BUNDLE_NAME, engine.MANIFEST_NAME, engine.SOURCE_NAME})
        for name, pin in assets.items():
            self.assertEqual(pin, dict(engine.INPUT_PINS[name],
                url='https://github.com/openabstractions/redist/releases/download/v0.8.0/' + name))
        row = engine.catalogue_row()
        self.assertEqual((row['binary_sha256'], row['binary_bytes']),
            (assets[engine.BUNDLE_NAME]['sha256'], assets[engine.BUNDLE_NAME]['size_bytes']))
        self.assertEqual((row['source_sha256'], row['source_bytes']),
            (assets[engine.SOURCE_NAME]['sha256'], assets[engine.SOURCE_NAME]['size_bytes']))
        self.assertEqual(row['source_commit'], '6ba0c4d0a388eb00020a87b4be9266bcada26eb9')
        later = engine.release_assets('v0.8.1')
        self.assertEqual({name: pin['url'] for name, pin in later.items()},
            {name: 'https://github.com/openabstractions/redist/releases/download/v0.8.1/' + name for name in assets})
        for version in ('v0.4.0', '0.8.1', 'v0.8.1-rc.1', 'v0.8'):
            with self.assertRaisesRegex(ValueError, 'v0.8.0 and later'): engine.release_assets(version)

    def test_a_release_carries_all_runtime_inputs_or_none(self):
        everything = [*engine.INPUT_PINS, 'abstraction-x64.msi']
        self.assertTrue(engine.ships_release_inputs(everything))
        self.assertFalse(engine.ships_release_inputs(['abstraction-x64.msi', 'SHA256SUMS']))
        with self.assertRaisesRegex(ValueError, 'partly present'):
            engine.ships_release_inputs([engine.BUNDLE_NAME, 'abstraction-x64.msi'])

    def test_cold_copy_requires_the_complete_exact_owner_verified_roster(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            supplied, _, pins, _, _ = InputIntake().fixture(root)
            destination = root / 'release'; destination.mkdir()
            with mock.patch.dict(engine.INPUT_PINS, pins, clear=True):
                self.assertEqual(engine.copy_release_inputs(supplied, destination), pins)
                self.assertEqual({path.name for path in destination.iterdir()}, set(pins))
                self.assertEqual(engine.verify_release_inputs(destination), pins)
                for name in pins:
                    original = (supplied / name).read_bytes()
                    (supplied / name).write_bytes(b'changed')
                    rejected = root / ('refused-' + str(len(name))); rejected.mkdir(exist_ok=True)
                    with self.subTest(name=name), self.assertRaisesRegex(ValueError, 'frozen size/hash'):
                        engine.copy_release_inputs(supplied, rejected)
                    self.assertEqual(list(rejected.iterdir()), [])
                    (supplied / name).write_bytes(original)


if __name__ == "__main__":
    unittest.main()
