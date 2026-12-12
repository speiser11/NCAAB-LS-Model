"""
fetch_torvik.py
Fetches Bart Torvik's team ratings and pushes them to the ratings Gist as
torvik-ratings.json (+ a dated copy and torvik-meta.json), which index.html
and the NCAAB pick log read.

Sources: two plain data files Torvik publishes, no bot check, no browser
imitation (robots.txt allows both; it disallows /*.json, so the old
{YEAR}_team_results.json fallback is gone, and trank.php is no longer used:
its bot check started returning 403 on 2026-11-26).
  1. https://barttorvik.com/{YEAR}_team_results.csv
     Live current-season ratings, refreshed through the day (preseason ratings
     before the first games).
  2. https://barttorvik.com/timemachine/bundles/{YEAR}_team_results_daily.zip
     Torvik's nightly bulk archive of every day's ratings; the replacement it
     names for the retired daily time-machine files. Used as a cross-check and
     fallback: its latest day's rows.
The source with more games played wins. Requests are spaced CRAWL_DELAY apart
(robots.txt asks for 10 seconds).

In season (November through mid-April) the script FAILS (exit 1) rather than
publish ratings that are preseason or more than STALE_DAYS old, so a broken
source shows up as a failed run instead of a quiet "Fetched 365 teams".

Two ways to deliver the result:
  --out DIR   write torvik-ratings.json, torvik-meta.json and the dated copy
              into DIR. The daily Claude cloud session uses this and pushes
              DIR to the torvik-data branch, where publish-torvik.yml copies
              it to the Gist (cloud sessions can't write Gists themselves).
  (default)   PATCH the files straight to the Gist; needs GIST_TOKEN, a PAT
              with gist scope for the speiser11 ratings Gist.
"""

import argparse, csv, io, json, os, sys, time, urllib.error, urllib.request, zipfile
from datetime import date, datetime, timedelta, timezone

GIST_ID     = '44dd1f1464e3d7e2689b25ba758d4ea9'
USER_AGENT  = 'trueline-ratings/1.0 (+https://truelinels.net)'
CRAWL_DELAY = 10      # seconds between requests to barttorvik.com (robots.txt Crawl-Delay)
STALE_DAYS  = 3       # in season, refuse ratings whose newest games are older than this

ap = argparse.ArgumentParser()
ap.add_argument('--out', help='write the files into this directory instead of the Gist')
args = ap.parse_args()

# Season year: from October on, it's next spring's season (Nov 2026 → 2027).
today = date.today()
YEAR = today.year + 1 if today.month >= 10 else today.year
# In season: Nov 1 through Apr 15. Preseason ratings are only acceptable before that.
IN_SEASON = (today.month in (11, 12, 1, 2, 3)) or (today.month == 4 and today.day <= 15)

def get(url):
    """Body bytes, or raises with the HTTP status in the message."""
    req = urllib.request.Request(url, headers={'User-Agent': USER_AGENT})
    with urllib.request.urlopen(req, timeout=60) as r:
        return r.read()

def fail(msg):
    sys.exit(f'ERROR: {msg}')

def team_row(team, adjoe, adjde, barthag, record, adjt):
    """The trank row layout the site parses: [team, adjOE, adjDE, barthag, record,
    wins, games, …, adjT at index 15]."""
    try:
        w, l = (int(x) for x in record.split('-')[:2])
    except ValueError:
        w = l = 0
    return [team, float(adjoe), float(adjde), float(barthag), record, w, w + l] + [0] * 8 + [float(adjt)]

# 1. Live season CSV
live, live_err = None, None
try:
    rows = list(csv.DictReader(io.StringIO(get(f'https://barttorvik.com/{YEAR}_team_results.csv').decode('utf-8'))))
    live = [team_row(r['team'], r['adjoe'], r['adjde'], r['barthag'], r['record'], r['adjt']) for r in rows]
    print(f'{YEAR}_team_results.csv: {len(live)} teams, {sum(t[6] for t in live) // 2} games played')
except Exception as e:
    live_err = str(e)
    print(f'{YEAR}_team_results.csv: failed ({e})')

time.sleep(CRAWL_DELAY)

# 2. Nightly bundle: latest day in the archive
bundle, bundle_day, bundle_err = None, None, None
try:
    z = zipfile.ZipFile(io.BytesIO(get(f'https://barttorvik.com/timemachine/bundles/{YEAR}_team_results_daily.zip')))
    rows = list(csv.DictReader(io.StringIO(z.read(z.namelist()[0]).decode('utf-8'))))
    if rows:
        bundle_day = max(r['date'] for r in rows)
        bundle = [team_row(r['team'], r['adjoe'], r['adjde'], r['barthag'], r['record'], r['adjt'])
                  for r in rows if r['date'] == bundle_day]
        print(f'bundle: latest day {bundle_day}, {len(bundle)} teams, {sum(t[6] for t in bundle) // 2} games played')
    else:
        print('bundle: no rows yet (preseason)')
except Exception as e:
    bundle_err = str(e)
    print(f'bundle: failed ({e})')

# Pick the source with more games played (ties go to the live CSV).
games = lambda teams: sum(t[6] for t in teams) if teams else -1
candidates = [(games(live), 'csv', live), (games(bundle), f'bundle {bundle_day}', bundle)]
played, source, parsed = max(candidates, key=lambda c: c[0])
if not parsed or len(parsed) < 300:
    fail(f"no usable Torvik ratings (csv: {live_err or f'{len(live or [])} teams'}; bundle: {bundle_err or f'{len(bundle or [])} teams'})")

if IN_SEASON:
    if played == 0:
        fail('Torvik ratings show no games played, which would be preseason ratings in season; not publishing')
    # Freshness: the bundle's latest day says when Torvik last archived; the live CSV
    # must have at least that many games, else it is stale too.
    if bundle_day:
        age = (today - datetime.strptime(bundle_day, '%Y%m%d').date()).days
        if age > STALE_DAYS and source != 'csv':
            fail(f'newest Torvik ratings are from {bundle_day} ({age} days old) and the live CSV is unavailable; not publishing')
        if source == 'csv' and games(bundle) > played:
            fail('live CSV has fewer games than the archive (stale?); not publishing')
    elif source != 'csv':
        fail('no archive date to check freshness against; not publishing')

print(f'Using {source}: {len(parsed)} teams, {played // 2} games (season {YEAR})')

content = json.dumps(parsed)
meta = {
    'updated_at': datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ'),
    'season': YEAR,
    'team_count': len(parsed),
    'source': source,
    'games_played': played // 2,
    'archive_latest_day': bundle_day,
}
files = {
    'torvik-ratings.json':               {'content': content},
    f'torvik-{today.isoformat()}.json':  {'content': content},
    'torvik-meta.json':                  {'content': json.dumps(meta)},
}

if args.out:
    os.makedirs(args.out, exist_ok=True)
    for name, f in files.items():
        with open(os.path.join(args.out, name), 'w', encoding='utf-8') as fh:
            fh.write(f['content'])
    print(f'Wrote {len(files)} files to {args.out}')
    sys.exit(0)

token = os.environ.get('GIST_TOKEN')
if not token:
    fail('GIST_TOKEN is not set')
req = urllib.request.Request(
    f'https://api.github.com/gists/{GIST_ID}',
    data=json.dumps({'files': files}).encode('utf-8'),
    method='PATCH',
    headers={
        'Authorization': f'token {token}',
        'Accept': 'application/vnd.github+json',
        'Content-Type': 'application/json',
        'User-Agent': 'fetch-torvik',
    },
)
with urllib.request.urlopen(req, timeout=30) as r:
    print(f'Gist updated: HTTP {r.status} — season {YEAR}, {source}')
