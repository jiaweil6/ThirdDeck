#!/usr/bin/env python3
"""Create up to five pairs per tempo/key category from ThirdDeck features.json.
Windows: py create_song_pairs.py features.json
Python 3.9+, standard library only. Output: song_pairs.csv and song_pairs.json.

Uses full-song features only. Tempo gap = 100*(max/min - 1): symmetric and
measured relative to the slower track; <=10% is near, >10% far. No half/double
BPM correction. Camelot distance is shortest path on two 12-node rings with
one-step edges between equal numbers A/B. Thus same key=0, neighboring number
with same letter=1, relative major/minor=1, diagonal change (8A -> 9B)=2.
Distances 0/1 are near, >=3 far; distance 2 is excluded.
Tracks may recur across pairs; self-pairs and reversed duplicate pairs cannot.
This selects a pilot subset; it does not establish balanced experimental splits.
"""
import argparse
import csv
import itertools
import json
import math
import random
from pathlib import Path

CATEGORIES = ('tempo_near_key_near', 'tempo_near_key_far',
              'tempo_far_key_near', 'tempo_far_key_far')
NATURAL = {'C':0,'D':2,'E':4,'F':5,'G':7,'A':9,'B':11}


def camelot(root, scale):
    root = root.strip().replace('\u266f','#').replace('\u266d','b')
    if not root or root[0].upper() not in NATURAL or any(c not in '#b' for c in root[1:]):
        raise ValueError('Invalid key root: '+repr(root))
    pitch = (NATURAL[root[0].upper()] + root[1:].count('#') - root[1:].count('b')) % 12
    scale = scale.strip().lower()
    if scale == 'major': return ((7*pitch+7)%12+1, 'B')
    if scale == 'minor': return ((7*pitch+4)%12+1, 'A')
    raise ValueError('Scale must be major or minor')


def key_distance(a, b):
    delta = abs(a[0]-b[0])
    return min(delta,12-delta) + int(a[1]!=b[1])


def classify(bpm_a, bpm_b, distance):
    gap = 100*(max(bpm_a,bpm_b)/min(bpm_a,bpm_b)-1)
    if distance == 2: return None, gap
    tempo = 'near' if gap <= 10 or math.isclose(gap,10,abs_tol=1e-10,rel_tol=0) else 'far'
    key = 'near' if distance <= 1 else 'far'
    return f'tempo_{tempo}_key_{key}', gap


def load_tracks(data):
    if not isinstance(data,list): raise ValueError('Expected a JSON list of track records')
    tracks, skipped, seen = [], [], set()
    for i,row in enumerate(data):
        try:
            if not isinstance(row,dict): raise ValueError('Track must be an object')
            tid = row.get('track_id')
            if not isinstance(tid,str) or not tid.strip(): raise ValueError('Missing track_id')
            if tid in seen: raise ValueError('Duplicate track_id')
            seen.add(tid)
            if row.get('status','ok')!='ok': raise ValueError('Analysis status is not ok')
            f=row['features']
            bpm=f['tempo_bpm']
            if isinstance(bpm,bool): raise ValueError('Invalid BPM')
            bpm=float(bpm)
            if not math.isfinite(bpm) or bpm<=0: raise ValueError('BPM must be finite and positive')
            k=f['key']
            code=camelot(k['key'],k['scale'])
            tracks.append({'track_id':tid,'audio_path':row.get('audio_path',''),
                           'tempo_bpm':bpm,'key':f"{k['key']} {k['scale']}",
                           'camelot':f'{code[0]}{code[1]}','code':code})
        except (ValueError,KeyError,TypeError,AttributeError) as e:
            skipped.append({'index':i,'track_id':row.get('track_id') if isinstance(row,dict) else None,
                            'reason':str(e)})
    return sorted(tracks,key=lambda t:t['track_id']), skipped


def make_pairs(tracks, limit=5, seed=42):
    pairs={c:[] for c in CATEGORIES}
    available={c:0 for c in CATEGORIES}
    candidates=[]
    for a,b in itertools.combinations(tracks,2):
        d=key_distance(a['code'],b['code'])
        category,gap=classify(a['tempo_bpm'],b['tempo_bpm'],d)
        if category is None: continue
        available[category]+=1
        candidates.append((category,a,b,d,gap))
    # A fixed seed avoids simply taking the first tracks in file order.
    random.Random(seed).shuffle(candidates)
    for category,a,b,d,gap in candidates:
        if len(pairs[category])>=limit: continue
        record={'pair_id':f'{category}_{len(pairs[category])+1:02d}', 'category':category,
                'camelot_distance':d,'tempo_gap_percent':gap}
        for label,t in [('a',a),('b',b)]:
            for field in ('track_id','audio_path','tempo_bpm','key','camelot'):
                record[f'{field}_{label}']=t[field]
        pairs[category].append(record)
        if all(len(v)==limit for v in pairs.values()): break
    return pairs,available


def main():
    p=argparse.ArgumentParser(description=__doc__,formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('features',nargs='?',type=Path,default=Path('features.json'))
    p.add_argument('--output-dir',type=Path,default=Path('.'))
    p.add_argument('--seed',type=int,default=42)
    p.add_argument('--pairs-per-group',type=int,default=5)
    a=p.parse_args()
    if a.pairs_per_group<=0: p.error('--pairs-per-group must be positive')
    tracks,skipped=load_tracks(json.loads(a.features.read_text(encoding='utf-8-sig')))
    pairs,available=make_pairs(tracks,a.pairs_per_group,a.seed)
    report={'source':str(a.features),'valid_tracks':len(tracks),'skipped_tracks':skipped,
            'settings':{'tempo_gap':'100*(max(BPM_A,BPM_B)/min(BPM_A,BPM_B)-1)',
                        'tempo_near_max_percent':10,'key_distance':'circular number distance + letter-change cost of 1',
                        'key_near_max_steps':1,'key_far_min_steps':3,'excluded_key_distance':2,
                        'features':'full-song only','track_reuse_allowed':True,
                        'seed':a.seed,'pairs_per_group':a.pairs_per_group},
            'available_counts':available,'selected_counts':{c:len(v) for c,v in pairs.items()},'pairs':pairs}
    a.output_dir.mkdir(parents=True,exist_ok=True)
    (a.output_dir/'song_pairs.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    rows=[r for category in CATEGORIES for r in pairs[category]]
    with (a.output_dir/'song_pairs.csv').open('w',newline='',encoding='utf-8-sig') as f:
        fields=list(rows[0]) if rows else ['pair_id','category']
        w=csv.DictWriter(f,fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    for c in CATEGORIES:
        print(f'{c}: {len(pairs[c])}/{a.pairs_per_group} selected ({available[c]} available)')
    print(f'{len(tracks)} valid tracks; {len(skipped)} skipped. Results: {a.output_dir.resolve()}')
    if any(len(v)<a.pairs_per_group for v in pairs.values()):
        print('WARNING: Not enough eligible pairs in one or more groups; rules were not relaxed.')

if __name__=='__main__': main()
