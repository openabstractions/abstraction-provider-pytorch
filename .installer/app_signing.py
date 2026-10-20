#!/usr/bin/env python3
"""Sign an app or engine installer from its own repository in redist's signing environment.

Owner policy 2026-12-02: app installers are built unsigned in their own repositories and
signed here, after checks on the exact repository, workflow, commit and owner run. No
signing secret reaches an app repository. Each signing run needs the owner's yes.

  app_signing.py admit   --repository R --run N --artifact N --digest HEX --version X.Y.Z
                         --redist-sha SHA [--github-output FILE]
  app_signing.py receive --repository R --artifact N --digest HEX --out DIR
  app_signing.py seal    --admission FILE --unsigned DIR --signed DIR
  app_signing.py plan    --root DIR FILE...
  app_signing.py sign-files --admission FILE --unsigned DIR --signed DIR --signtool PATH
  app_signing.py accept  --run N --artifact N --digest HEX --version X.Y.Z --out DIR
                         [--linux-built DIR | --worker-built DIR]

admit reads app-signing.tsv and the producer run through `gh api`; it prints the admission
record. receive downloads the admitted artifact and refuses any other bytes. seal compares
the program redist rebuilt from the same commit with the repository's unsigned program,
and writes app-signing.json beside the signed release. An adopter's producer lists the
files it built unsigned in sign-plan.json (plan); sign-files signs exactly those bytes and
writes app-signing.json with the signature proofs. accept runs in the app repository's
release workflow: it admits only a successful owner run of redist's app-signing workflow
whose record names this repository and commit. With --linux-built it accepts a linux round only:
the helper, its two documents and their .p7s, each file equal to the one this run staged. With
--worker-built it accepts a worker round only: the programs this run built and planned again, signed,
which the producer then packs into its MSI.
"""
import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import sys
import zipfile

HERE = Path(__file__).resolve().parent
ROSTER = HERE / 'app-signing.tsv'
COLUMNS = ('repository', 'kind', 'workflow', 'engine', 'owner')
SIGNING_REPOSITORY = 'openabstractions/redist'
SIGNING_WORKFLOW = '.github/workflows/app-signing.yml'
SIGNING_OWNER = 'ReinisLusis'
RECORD = 'app-signing.json'
PLAN = 'sign-plan.json'
SIGNABLE = ('.exe', '.dll', '.msi', '.node')
# A Linux app package's helper and its two documents take detached signatures, <file>.p7s.
LINUX_DOCUMENTS = ('.OA_APPLICATION_MANIFEST.json', '.OA_PANEL_MANIFEST.json')
SHA = re.compile(r'[0-9a-f]{40}')
HEX = re.compile(r'[0-9a-f]{64}')
VERSION = re.compile(r'\d+\.\d+\.\d+')
MEMBER_LIMIT = 2 * 1024 ** 3


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def file_sha256(path):
    with open(path, 'rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def gh_api(endpoint, *, raw=False):
    out = subprocess.run(['gh', 'api', endpoint], check=True, stdout=subprocess.PIPE).stdout
    return out if raw else json.loads(out)


def roster(path=ROSTER):
    rows = [line.split('\t') for line in Path(path).read_text(encoding='utf-8').splitlines()
            if line.strip() and not line.startswith('>')]
    if not rows or tuple(rows[0]) != COLUMNS or any(len(row) != len(COLUMNS) for row in rows[1:]):
        raise ValueError('app-signing.tsv has an unexpected header or row width')
    return {(row[0], row[2]): dict(zip(COLUMNS, row)) for row in rows[1:]}


def producer_title(version, redist_sha):
    """The producer's run-name; it binds the redist tooling commit the unsigned build used."""
    return f'installer unsigned v{version} redist {redist_sha}'


# A producer may hand redist its files in rounds: an adopter's settings worker is
# signed first and packaged into the MSI the installer round then signs. The linux round signs a
# Linux app package's helper and documents, which the producer then packs into its tarball.
ROUNDS = {'installer': '', 'worker': 'worker-', 'linux': 'linux-'}


def artifact_name(kind, version, attempt, round='installer'):
    return f'{kind}-unsigned-{ROUNDS[round]}{version}-{attempt}'


def signed_name(repository, version, attempt, round='installer'):
    return f'app-signed-{repository.split("/")[1]}-{ROUNDS[round]}{version}-{attempt}'


def login(run, role):
    return (run.get(role) or {}).get('login')


def admit(repository, run_id, artifact_id, digest, version, redist_sha, *, api=gh_api, rows=None):
    rows = roster() if rows is None else rows
    if not any(key[0] == repository for key in rows):
        raise ValueError(f'{repository} is not in app-signing.tsv')
    if not (VERSION.fullmatch(version) and HEX.fullmatch(digest) and SHA.fullmatch(redist_sha)
            and run_id > 0 and artifact_id > 0):
        raise ValueError('admission needs an X.Y.Z version, a SHA-256 digest, the redist commit and run and artifact ids')
    run = api(f'repos/{repository}/actions/runs/{run_id}')
    row = rows.get((repository, run.get('path')))
    if row is None:
        raise ValueError('producer run comes from a workflow app-signing.tsv does not list')
    attempt = run.get('run_attempt')
    source = run.get('head_sha') or ''
    problems = [name for name, ok in (
        ('run id', run.get('id') == run_id),
        ('repository', (run.get('repository') or {}).get('full_name') == repository),
        ('workflow', run.get('path') == row['workflow']),
        ('event', run.get('event') == 'workflow_dispatch'),
        ('branch', run.get('head_branch') == 'main'),
        ('commit', bool(SHA.fullmatch(source))),
        ('result', (run.get('status'), run.get('conclusion')) == ('completed', 'success')),
        ('owner', login(run, 'actor') == row['owner'] and login(run, 'triggering_actor') == row['owner']),
        ('attempt', type(attempt) is int and attempt >= 1),
        # An engine is rebuilt here with redist's tooling; its producer must have used the same commit.
        ('redist tooling', row['kind'] != 'engine' or run.get('display_title') == producer_title(version, redist_sha)),
    ) if not ok]
    if problems:
        raise ValueError('producer run differs in: ' + ', '.join(problems))
    compared = api(f'repos/{repository}/compare/{source}...main')
    if compared.get('status') not in ('identical', 'ahead'):
        raise ValueError('producer commit is not on the repository main branch')
    artifact = api(f'repos/{repository}/actions/artifacts/{artifact_id}')
    rounds = [name for name in ROUNDS if (row['kind'] == 'adopter' or name == 'installer')
              and artifact.get('name') == artifact_name(row['kind'], version, attempt, name)]
    if (artifact.get('id') != artifact_id or artifact.get('expired') is not False
            or len(rounds) != 1
            or artifact.get('digest') != 'sha256:' + digest
            or (artifact.get('workflow_run') or {}).get('id') != run_id
            or (artifact.get('workflow_run') or {}).get('head_sha') != source):
        raise ValueError('unsigned artifact differs from the admitted producer run')
    return dict(schema=1, repository=repository, kind=row['kind'], engine=row['engine'], version=version,
                source=source, run=run_id, attempt=attempt, artifact=artifact_id, digest=digest,
                redist=redist_sha, round=rounds[0])


def extract(data, digest, out):
    """Unpack an artifact ZIP whose bytes match digest, refusing links, escapes and oversize members."""
    if sha256(data) != digest:
        raise ValueError('downloaded artifact differs from its admitted digest')
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    with zipfile.ZipFile(io.BytesIO(data)) as capsule:
        for entry in capsule.infolist():
            name = PurePosixPath(entry.filename)
            kind = (entry.external_attr >> 16) & 0o170000
            if entry.is_dir():
                continue
            if (name.is_absolute() or '..' in name.parts or '\\' in entry.filename or ':' in entry.filename
                    or kind not in (0, stat.S_IFREG) or not 0 <= entry.file_size < MEMBER_LIMIT):
                raise ValueError(f'artifact member {entry.filename} is not an ordinary bounded file')
            target = out.joinpath(*name.parts)
            target.parent.mkdir(parents=True, exist_ok=True)
            with capsule.open(entry) as member, target.open('xb') as stream:
                while chunk := member.read(1024 * 1024):
                    stream.write(chunk)
    return out


def release_record(folder):
    return json.loads((Path(folder) / 'release/engine-release.json').read_text(encoding='utf-8'))


def seal(admission, unsigned, signed):
    """Bind the signed release to the admitted unsigned build and write its signing record."""
    if admission['kind'] != 'engine':
        raise ValueError('only engine installers have a signing route; adopters follow')
    before, after = release_record(unsigned), release_record(signed)
    same = ('engine', 'title', 'version', 'min_core', 'download')
    if before.get('sign') != 'none' or after.get('sign') != 'certum':
        raise ValueError('the unsigned release must be unsigned and the signed release certum-signed')
    if any(before.get(key) != after.get(key) for key in same) or after['engine'] != admission['engine'] \
            or after['version'] != admission['version']:
        raise ValueError('the signed release names another engine, version, core or release page')
    program = after['files'][1]['name']
    built = [Path(unsigned) / 'program/payload/tools' / program, Path(signed) / 'program/payload/tools' / program]
    if not all(path.is_file() for path in built) or file_sha256(built[0]) != file_sha256(built[1]):
        raise ValueError('redist rebuilt a different program than the repository built from the same commit')
    record = dict(admission, unsigned_program=dict(name=program, sha256=file_sha256(built[0])),
                  signing=dict(repository=os.environ.get('GITHUB_REPOSITORY', SIGNING_REPOSITORY),
                               run=int(os.environ.get('GITHUB_RUN_ID', '0')),
                               attempt=int(os.environ.get('GITHUB_RUN_ATTEMPT', '0'))),
                  files=after['files'])
    target = Path(signed) / 'release' / RECORD
    target.write_text(json.dumps(record, indent=2, sort_keys=True) + '\n', encoding='utf-8', newline='\n')
    return record


def detached(path):
    """Whether path is a Linux helper or one of its documents, signed with a detached .p7s."""
    path = Path(path)
    if path.name.endswith(LINUX_DOCUMENTS):
        return True
    with open(path, 'rb') as stream:
        return path.suffix == '' and stream.read(4) == b'\x7fELF'


def plan(root, names, round='installer'):
    """List the unsigned files an adopter producer hands to redist, with their pins."""
    root = Path(root)
    files = []
    for name in names:
        path = root / name
        if (PurePosixPath(name).is_absolute() or '..' in PurePosixPath(name).parts or not path.is_file()
                or path.is_symlink() or (path.suffix.lower() not in SIGNABLE and not detached(path))):
            raise ValueError(f'{name} is not a signable file inside the plan root')
        item = dict(name=PurePosixPath(name).as_posix(), sha256=file_sha256(path), bytes=path.stat().st_size)
        if path.suffix.lower() not in SIGNABLE:
            item['detached'] = True
        files.append(item)
    if not files or len({item['name'] for item in files}) != len(files):
        raise ValueError('a sign plan lists one or more distinct files')
    document = dict(schema=1, files=files)
    if round != 'installer':
        document['round'] = dict(stage=round)
    (root / PLAN).write_text(json.dumps(document, indent=2) + '\n', encoding='utf-8', newline='\n')
    return files


def planned(unsigned):
    data = json.loads((Path(unsigned) / PLAN).read_text(encoding='utf-8'))
    if data.get('schema') != 1 or not data.get('files'):
        raise ValueError('sign plan is missing or empty')
    for item in data['files']:
        path = Path(unsigned) / item['name']
        kind_ok = path.is_file() and (detached(path) if item.get('detached') else Path(item['name']).suffix.lower() in SIGNABLE)
        if (not kind_ok
                or (file_sha256(path), path.stat().st_size) != (item['sha256'], item['bytes'])):
            raise ValueError(f'{item["name"]} differs from the sign plan')
    return data['files']


def sign_files(admission, unsigned, signed, signtool, *, relay=None, policy=None):
    """Sign exactly the planned unsigned files of an admitted adopter run."""
    if admission['kind'] != 'adopter':
        raise ValueError('sign-files signs adopter plans; engines are rebuilt and signed by release_engine.py')
    if relay is None:
        windows = Path.cwd() / 'windows'
        sys.path.insert(0, str(windows))
        import windows_signing as relay
        policy = json.loads((windows / 'certum_simplysign.json').read_text(encoding='utf-8'))
    plan_data = json.loads((Path(unsigned) / PLAN).read_text(encoding='utf-8'))
    stage = (plan_data.get('round') or {}).get('stage', 'installer')
    if stage != admission.get('round', 'installer'):
        raise ValueError(f'the sign plan is for the {stage} round; the producer handed in the {admission.get("round", "installer")} round')
    if stage != 'installer' and 'package' in plan_data:
        raise ValueError('only the installer round packages signed files')
    signed = Path(signed)
    files = []
    items = planned(unsigned)
    # Detached signatures are the linux round's, and the linux round signs nothing else.
    if wrong := [item['name'] for item in items if bool(item.get('detached')) != (stage == 'linux')]:
        raise ValueError('only the linux round signs Linux files, and it signs only them: ' + ', '.join(wrong))
    for item in items:
        target = signed / item['name']
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes((Path(unsigned) / item['name']).read_bytes())
        if item.get('detached'):
            proof = relay.sign_detached(target, policy, signtool)
            files.append(dict(name=item['name'], sha256=file_sha256(target), bytes=target.stat().st_size,
                              unsigned_sha256=item['sha256'], detached=True, signature_sha256=proof['signature_sha256']))
            continue
        relay.sign(target, policy, signtool)
        relay.verify(target, policy, signtool)
        files.append(dict(name=item['name'], sha256=file_sha256(target), bytes=target.stat().st_size,
                          unsigned_sha256=item['sha256']))
    record = dict(admission, files=files,
                  signing=dict(repository=os.environ.get('GITHUB_REPOSITORY', SIGNING_REPOSITORY),
                               run=int(os.environ.get('GITHUB_RUN_ID', '0')),
                               attempt=int(os.environ.get('GITHUB_RUN_ATTEMPT', '0'))))
    (signed / RECORD).write_text(json.dumps(record, indent=2, sort_keys=True) + '\n', encoding='utf-8', newline='\n')
    return record


def accept(run_id, artifact_id, digest, version, out, *, repository, source, round='installer', api=gh_api):
    """In the app repository: admit redist's signed release for this repository and commit."""
    if not (VERSION.fullmatch(version) and HEX.fullmatch(digest) and SHA.fullmatch(source)):
        raise ValueError('acceptance needs an X.Y.Z version, a SHA-256 digest and this commit')
    run = api(f'repos/{SIGNING_REPOSITORY}/actions/runs/{run_id}')
    attempt = run.get('run_attempt')
    if (run.get('id') != run_id or run.get('path') != SIGNING_WORKFLOW
            or (run.get('repository') or {}).get('full_name') != SIGNING_REPOSITORY
            or run.get('event') != 'workflow_dispatch' or run.get('head_branch') != 'main'
            or (run.get('status'), run.get('conclusion')) != ('completed', 'success')
            or login(run, 'actor') != SIGNING_OWNER or login(run, 'triggering_actor') != SIGNING_OWNER
            or type(attempt) is not int):
        raise ValueError('signing run is not a successful owner run of redist app-signing on main')
    artifact = api(f'repos/{SIGNING_REPOSITORY}/actions/artifacts/{artifact_id}')
    if (artifact.get('id') != artifact_id or artifact.get('expired') is not False
            or artifact.get('name') != signed_name(repository, version, attempt, round)
            or artifact.get('digest') != 'sha256:' + digest
            or (artifact.get('workflow_run') or {}).get('id') != run_id):
        raise ValueError('signed artifact differs from the signing run')
    data = api(f'repos/{SIGNING_REPOSITORY}/actions/artifacts/{artifact_id}/zip', raw=True)
    folder = extract(data, digest, out)
    record = json.loads((folder / RECORD).read_text(encoding='utf-8'))
    if (record.get('repository'), record.get('source'), record.get('version')) != (repository, source, version) \
            or (record.get('signing') or {}).get('run') != run_id:
        raise ValueError('signed release was made for another repository, commit, version or run')
    for item in [item for item in record['files'] if 'in' not in item]:
        path = folder / item['name']
        if not path.is_file() or (file_sha256(path), path.stat().st_size) != (item['sha256'], item['bytes']):
            raise ValueError(f'{item["name"]} differs from its signing record')
    return record


def linux_accepted(record, signed, built):
    """In the producer's finish step: the files of signed are exactly the helper, its two documents
    and their .p7s that the linux round signed, and the three files are the ones this run built
    under built/<helper>/. Returns the accepted names."""
    signed, built = Path(signed), Path(built)
    files = record.get('files') or []
    helpers = {PurePosixPath(item.get('name', '')).parts[0] for item in files if item.get('name')}
    helper = helpers.pop() if len(helpers) == 1 else ''
    expected = [f'{helper}/{helper}{suffix}' for suffix in ('',) + LINUX_DOCUMENTS]
    if record.get('round') != 'linux' or not helper or sorted(item['name'] for item in files) != sorted(expected):
        raise ValueError('the signing record is not a linux round of one helper and its two documents')
    names = sorted(name + suffix for name in expected for suffix in ('', '.p7s'))
    present = sorted(path.relative_to(signed).as_posix() for path in signed.rglob('*')
                     if path.is_file() and path.name != RECORD)
    if present != names or any(path.is_symlink() for path in signed.rglob('*')):
        raise ValueError('the signed folder holds other files than the helper, its documents and their signatures')
    for item in files:
        path, ours = signed / item['name'], built / item['name']
        signature = path.with_name(path.name + '.p7s')
        if (not item.get('detached') or not ours.is_file()
                or file_sha256(path) != item['sha256'] or item['sha256'] != item.get('unsigned_sha256')
                or file_sha256(ours) != item['sha256']
                or file_sha256(signature) != item.get('signature_sha256')):
            raise ValueError(f'{item["name"]} or its signature differs from the signing record or from this build')
    return names


def worker_accepted(record, signed, built):
    """In the producer's second run: the signed folder holds exactly the programs a worker round
    signed, and each signed one is the signature of the program this run built again and planned in
    built. Returns the accepted names."""
    signed, built = Path(signed), Path(built)
    files = record.get('files') or []
    names = sorted(item.get('name', '') for item in files)
    if record.get('round') != 'worker' or not files or any(item.get('detached') for item in files) \
            or len(set(names)) != len(names):
        raise ValueError('the signing record is not a worker round of signed programs')
    if names != sorted(item['name'] for item in planned(built)):
        raise ValueError('the worker round signed other programs than this run built and planned')
    present = sorted(path.relative_to(signed).as_posix() for path in signed.rglob('*')
                     if path.is_file() and path.name != RECORD)
    if present != names or any(path.is_symlink() for path in signed.rglob('*')):
        raise ValueError('the signed folder holds other files than the programs of the worker round')
    for item in files:
        path, ours = signed / item['name'], built / item['name']
        if (file_sha256(ours) != item.get('unsigned_sha256') or file_sha256(path) != item['sha256']
                or item['sha256'] == item['unsigned_sha256']):
            raise ValueError(f'{item["name"]} differs from the signing record or from this build')
    return names


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    commands = parser.add_subparsers(dest='command', required=True)
    a = commands.add_parser('admit')
    a.add_argument('--repository', required=True)
    a.add_argument('--run', type=int, required=True)
    a.add_argument('--artifact', type=int, required=True)
    a.add_argument('--digest', required=True)
    a.add_argument('--version', required=True)
    a.add_argument('--redist-sha', required=True)
    a.add_argument('--github-output', type=Path)
    r = commands.add_parser('receive')
    r.add_argument('--repository', required=True)
    r.add_argument('--artifact', type=int, required=True)
    r.add_argument('--digest', required=True)
    r.add_argument('--out', type=Path, required=True)
    s = commands.add_parser('seal')
    s.add_argument('--admission', type=Path, required=True)
    s.add_argument('--unsigned', type=Path, required=True)
    s.add_argument('--signed', type=Path, required=True)
    p = commands.add_parser('plan')
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--round', choices=sorted(ROUNDS), default='installer')
    p.add_argument('files', nargs='+')
    f = commands.add_parser('sign-files')
    f.add_argument('--admission', type=Path, required=True)
    f.add_argument('--unsigned', type=Path, required=True)
    f.add_argument('--signed', type=Path, required=True)
    f.add_argument('--signtool', required=True)
    c = commands.add_parser('accept')
    c.add_argument('--run', type=int, required=True)
    c.add_argument('--artifact', type=int, required=True)
    c.add_argument('--digest', required=True)
    c.add_argument('--version', required=True)
    c.add_argument('--out', type=Path, required=True)
    built = c.add_mutually_exclusive_group()
    built.add_argument('--linux-built', type=Path,
                       help='a linux round: the folder this run staged; accept only signatures of these files')
    built.add_argument('--worker-built', type=Path,
                       help='a worker round: the folder this run built and planned; accept only these programs, signed')
    args = parser.parse_args(argv)
    if args.command == 'admit':
        record = admit(args.repository, args.run, args.artifact, args.digest, args.version, args.redist_sha)
        text = json.dumps(record, sort_keys=True)
        print(text)
        if args.github_output:
            with args.github_output.open('a', encoding='utf-8') as stream:
                stream.write(f"admission={text}\nsource={record['source']}\nkind={record['kind']}\n"
                             f"engine={record['engine']}\nround={record['round']}\n")
    elif args.command == 'receive':
        if not any(key[0] == args.repository for key in roster()):
            raise ValueError(f'{args.repository} is not in app-signing.tsv')
        data = gh_api(f'repos/{args.repository}/actions/artifacts/{args.artifact}/zip', raw=True)
        extract(data, args.digest, args.out)
    elif args.command == 'seal':
        seal(json.loads(args.admission.read_text(encoding='utf-8')), args.unsigned, args.signed)
    elif args.command == 'plan':
        plan(args.root, args.files, args.round)
    elif args.command == 'sign-files':
        sign_files(json.loads(args.admission.read_text(encoding='utf-8')), args.unsigned, args.signed, args.signtool)
    else:
        round = 'linux' if args.linux_built else 'worker' if args.worker_built else 'installer'
        record = accept(args.run, args.artifact, args.digest, args.version, args.out,
                        repository=os.environ['GITHUB_REPOSITORY'], source=os.environ['GITHUB_SHA'], round=round)
        if args.linux_built:
            linux_accepted(record, args.out, args.linux_built)
        elif args.worker_built:
            worker_accepted(record, args.out, args.worker_built)
        elif record.get('round', 'installer') != 'installer':
            raise ValueError('a linux round is accepted with --linux-built and a worker round with --worker-built')
    return 0


if __name__ == '__main__':
    sys.exit(main())
