#!/usr/bin/env python3
"""Download 50 original electronic MTG-Jamendo tracks. Python 3.9+, stdlib only.

Windows PowerShell: py download_electronic_50.py
macOS/Linux:       python3 download_electronic_50.py

Outputs: mtg_jamendo_electronic_50/audio, selected_tracks.tsv, verification.json.
Uses exact genre---electronic metadata tags and verifies upstream SHA256 values.
Preserves original full-length raw_30s/audio MP3s; no transcoding or excerpting.
Stops at 50; rerun to resume. Default per-run audio transfer cap: 8 GB.
Streaming TAR archives saves storage, but skipped tracks still cross the network.
This is a convenience pilot sample, not a balanced experimental test set.

Validation status: syntax and local parsing/filter/budget checks passed. Actual
metadata/audio download was blocked by HTTP 403 in the preparation environment;
the default mirror URL and remote manifest format could not be tested live.
Official dataset: https://github.com/MTG/mtg-jamendo-dataset
If a mirror path changes, --archive-template accepts its current official pattern.
"""
import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import tarfile
import urllib.request
from pathlib import Path, PurePosixPath

RAW = 'https://raw.githubusercontent.com/MTG/mtg-jamendo-dataset/master/'
DEFAULT_ARCHIVE = 'https://cdn.freesound.org/mtg-jamendo/raw_30s/audio/raw_30s_audio-{shard:02d}.tar'


def fetch(url):
    return urllib.request.urlopen(urllib.request.Request(url, headers={'User-Agent':'ThirdDeck-research-subset/1.0'}), timeout=90)


def metadata_rows(text):
    rows = list(csv.reader(io.StringIO(text), delimiter='\t'))
    if not rows or rows[0][:5] != ['TRACK_ID','ARTIST_ID','ALBUM_ID','PATH','DURATION']:
        raise ValueError('Unexpected metadata format')
    result = {}
    for r in rows[1:]:
        if len(r) >= 6 and 'genre---electronic' in r[5:]:
            path = PurePosixPath(r[3])
            if path.is_absolute() or '..' in path.parts or len(path.parts) != 2:
                raise ValueError('Unexpected track path')
            result[str(path)] = r
    if len(result) < 50:
        raise ValueError('Fewer than 50 electronic tracks found')
    return rows[0], result


def checksums(text):
    result = {}
    for line in text.splitlines():
        match = re.match(r'^([0-9a-fA-F]{64})\s+\*?(\S+)\s*$',line)
        if match:
            path = '/'.join(PurePosixPath(match[2]).parts[-2:])
            result[path] = match[1].lower()
    if not result:
        raise ValueError('Unexpected upstream SHA256 manifest format')
    return result


class LimitedReader:
    def __init__(self, stream, budget):
        self.stream, self.budget, self.count = stream, budget, 0
    def read(self, n=-1):
        remaining = self.budget-self.count
        if remaining <= 0:
            raise RuntimeError('Transfer budget reached; rerun with larger --max-transfer-gb')
        chunk = self.stream.read(min(n if n>=0 else remaining, remaining))
        self.count += len(chunk)
        return chunk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path, default=Path('mtg_jamendo_electronic_50'))
    parser.add_argument('--archive-template', default=DEFAULT_ARCHIVE,
                        help='Official raw_30s/audio archive template, with {shard:02d}')
    parser.add_argument('--max-transfer-gb',type=float,default=8,
                        help='Audio transfer cap per run, default 8 decimal GB')
    args = parser.parse_args()
    if args.max_transfer_gb <= 0: raise ValueError('Budget must be positive')
    out = args.output
    out.mkdir(parents=True,exist_ok=True)
    # Retain the exact upstream metadata and checksums used for this subset.
    for name, relative in [('raw_30s.tsv','data/raw_30s.tsv'),
                           ('upstream_sha256.txt','data/download/raw_30s_audio_sha256_tracks.txt')]:
        path = out/name
        if not path.exists():
            print('Fetching',relative,flush=True)
            with fetch(RAW+relative) as src:
                payload=src.read()
            path.write_bytes(payload)
    header, electronic = metadata_rows((out/'raw_30s.tsv').read_text())
    expected = checksums((out/'upstream_sha256.txt').read_text())
    candidates = {p:r for p,r in electronic.items() if p in expected}
    if len(candidates)<50: raise RuntimeError('Insufficient checksum-covered tracks')
    print(f'{len(electronic)} metadata rows explicitly tagged genre---electronic.')
    print('Saving 50 full original MP3s; at 320 kbps, 50 four-minute tracks are about 480 MB.')
    print('Archive streaming may transfer several GB before finding 50 tracks; cap:',args.max_transfer_gb,'GB',flush=True)
    if shutil.disk_usage(out).free < 2_000_000_000:
        raise RuntimeError('Need at least 2 GB free before starting')
    records = []
    for p in sorted((out/'audio').glob('*/*.mp3')):
        rel='/'.join(p.parts[-2:])
        if rel in candidates and hashlib.sha256(p.read_bytes()).hexdigest()==expected[rel]:
            records.append(rel)
    if len(list((out/'audio').glob('*/*.mp3'))) != len(records):
        raise RuntimeError('Output contains unverified files; use a fresh output folder')
    if len(records)>50: raise RuntimeError('Output already contains more than 50 tracks')
    used = 0
    for shard in range(100):
        if len(records)==50: break
        prefix=f'{shard:02d}/'
        remaining={p for p in candidates if p.startswith(prefix)}-set(records)
        if not remaining: continue
        url=args.archive_template.format(shard=shard)
        print('Opening',url,flush=True)
        with fetch(url) as response:
            reader=LimitedReader(response,int(args.max_transfer_gb*1e9)-used)
            try:
                with tarfile.open(fileobj=reader,mode='r|') as archive:
                    for member in archive:
                        rel='/'.join(PurePosixPath(member.name).parts[-2:])
                        if not member.isfile() or rel not in remaining: continue
                        if shutil.disk_usage(out).free < member.size+500_000_000:
                            raise RuntimeError('Stopping with 500 MB disk reserve')
                        dest=out/'audio'/rel
                        dest.parent.mkdir(parents=True,exist_ok=True)
                        part=dest.with_suffix('.part')
                        digest=hashlib.sha256()
                        with archive.extractfile(member) as source, part.open('wb') as target:
                            while True:
                                chunk=source.read(1024*1024)
                                if not chunk: break
                                digest.update(chunk)
                                target.write(chunk)
                        if part.stat().st_size!=member.size or digest.hexdigest()!=expected[rel]:
                            part.unlink(missing_ok=True)
                            raise RuntimeError('Upstream checksum mismatch: '+rel)
                        part.replace(dest)
                        records.append(rel)
                        remaining.remove(rel)
                        print(f'{len(records)}/50: {rel}',flush=True)
                        # Keep useful partial progress if the network interrupts the run.
                        with (out/'selected_tracks.tsv').open('w',newline='') as f:
                            w=csv.writer(f,delimiter='\t')
                            w.writerow(header)
                            w.writerows(candidates[p] for p in records)
                        if len(records)==50: break
            finally:
                used += reader.count
    if len(records)!=50: raise RuntimeError(f'Only obtained {len(records)} verified tracks')
    report={'count':50,'filter':'genre---electronic','quality':'original raw_30s/audio MP3',
            'bytes_saved':sum((out/'audio'/p).stat().st_size for p in records),
            'audio_bytes_transferred_this_run':used,'selection':'first 50 checksum-verified matching archive entries',
            'sampling_note':'Convenience pilot subset, not balanced/randomized across artists, keys or tempos',
            'tracks':[{'path':p,'sha256':expected[p],'duration_s':float(candidates[p][4]),
                       'tags':candidates[p][5:]} for p in records]}
    (out/'verification.json').write_text(json.dumps(report,indent=2))
    print(f'DONE: 50 electronic tracks, {report["bytes_saved"]/1e6:.1f} MB saved in {out.resolve()}')

if __name__=='__main__':
    main()
