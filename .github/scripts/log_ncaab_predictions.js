/*
log_ncaab_predictions.js
Records the NCAAB model's pick for each game BEFORE tip-off, into
ncaab-log-YYYY-MM-DD.json on the odds Gist (date = US Eastern game date),
mirroring mlb-log-*.json. Results are filled in afterwards by
fill_ncaab_results.py.

Every run re-computes games that haven't tipped yet, so the stored pick is the
last one before tip-off (runs are 30 min apart). Once a game has started its
entry is never touched again — that frozen entry is what the record grades.

The prediction comes from index.html itself (see ncaab_site_model.js), so it
includes everything the site applies: Torvik ratings, home court, B2B, travel
and injuries. Lean/take tiers use the spread/total thresholds in
data/model-config.json — the same ones the site's game cards use.

Env: GIST_ID, GIST_PAT, DATE (optional YYYY-MM-DD; defaults to today, Eastern).
Run with TZ=America/New_York so the site code's local dates are Eastern.
*/

const path = require('path');
const site = require('./ncaab_site_model');

const GIST_USER = 'loganthein';
const gistId  = process.env.GIST_ID;
const gistPat = process.env.GIST_PAT;

function easternToday() {
  const d = new Date();
  return `${d.getFullYear()}-${String(d.getMonth() + 1).padStart(2, '0')}-${String(d.getDate()).padStart(2, '0')}`;
}

async function gistFetch(filename) {
  const url = `https://gist.githubusercontent.com/${GIST_USER}/${gistId}/raw/${filename}`;
  const r = await fetch(url, { headers: { 'Cache-Control': 'no-cache' }, signal: AbortSignal.timeout(10000) });
  if (r.status === 404) return null;
  if (!r.ok) throw new Error(`Gist read ${filename}: HTTP ${r.status}`);
  return r.json();
}

// Mirrors gist_api.py: retry the transient 409/5xx a concurrent write can cause.
async function gistPatch(filename, data) {
  const body = JSON.stringify({ files: { [filename]: { content: JSON.stringify(data, null, 2) } } });
  for (const wait of [0, 2, 4, 8]) {
    if (wait) await new Promise(res => setTimeout(res, wait * 1000));
    const r = await fetch(`https://api.github.com/gists/${gistId}`, {
      method: 'PATCH', body,
      headers: { Authorization: `token ${gistPat}`, Accept: 'application/vnd.github+json',
                 'Content-Type': 'application/json', 'User-Agent': 'log-ncaab-predictions' },
    });
    if (r.ok) return r.status;
    if (![409, 500, 502, 503, 504].includes(r.status)) throw new Error(`Gist PATCH: HTTP ${r.status}`);
    console.log(`Gist PATCH ${r.status}, retrying…`);
  }
  throw new Error('Gist PATCH: retries exhausted');
}

function tier(absEdge, lean, take) {
  return absEdge >= take ? 'take' : absEdge >= lean ? 'lean' : null;
}

// The site's game-card advice, as data: spread edge = model margin vs the
// home line; total edge = model total vs the posted total.
function picksFor(g, cfg) {
  const picks = [];
  if (g.vegasSpread) {
    const edge = g.pred.margin + g.vegasSpread.point;
    // No spread pick on blowout lines (cfg.maxPickLine, e.g. 15+): untested there.
    // ...nor above cfg.spreadMaxEdge (backtest: past ~7 pts the gap is ratings noise).
    const t = Math.abs(g.vegasSpread.point) >= cfg.maxPickLine || Math.abs(edge) > cfg.spreadMaxEdge ? null
            : tier(Math.abs(edge), cfg.spreadLean, cfg.spreadTake);
    if (t) {
      const home = edge > 0;
      picks.push({
        market: 'spread', tier: t,
        side: home ? g.home : g.away, sideIsHome: home,
        line: home ? g.vegasSpread.point : -g.vegasSpread.point,
        price: (home ? g.vegasSpread.homePrice : g.vegasSpread.awayPrice) ?? null,   // American odds when posted
        edge: Math.round(Math.abs(edge) * 10) / 10,
      });
    }
  }
  if (g.vegasTotal) {
    const edge = g.pred.total - g.vegasTotal.point;
    const t = tier(Math.abs(edge), cfg.totalLean, cfg.totalTake);
    if (t) {
      picks.push({
        market: 'total', tier: t,
        side: edge > 0 ? 'over' : 'under',
        line: g.vegasTotal.point,
        price: (edge > 0 ? g.vegasTotal.overPrice : g.vegasTotal.underPrice) ?? null,
        edge: Math.round(Math.abs(edge) * 10) / 10,
      });
    }
  }
  return picks;
}

// Picks are posted, not recalculated. From POST_HOUR (US Eastern) on, the first
// time a game crosses the lean/take line its pick is posted with that line and
// time, and it stays even if the line moves — the line you could have bet is the
// one graded (fill_ncaab_results.py adds closing-line value). A lean whose edge
// grows into take range on the same side is upgraded at the new line; the
// original is kept in `was`. Returns the game's picks and what changed.
const POST_HOUR = 9;
function postPicks(prev, current, nowIso, open) {
  // Picks saved before posting existed (no posted_at) are re-derived, not kept.
  const picks = (prev || []).filter(p => p.posted_at);
  const changes = [];
  for (const c of current) {
    const i = picks.findIndex(p => p.market === c.market);
    if (i < 0) {
      if (!open) continue;
      picks.push({ ...c, posted_at: nowIso });
      changes.push({ kind: 'new', pick: picks[picks.length - 1] });
    } else if (open && picks[i].tier === 'lean' && c.tier === 'take' && picks[i].side === c.side) {
      const { tier, line, edge, posted_at } = picks[i];
      picks[i] = { ...c, posted_at: nowIso, was: { tier, line, edge, posted_at } };
      changes.push({ kind: 'upgrade', pick: picks[i] });
    }
  }
  return { picks, changes };
}

const pickLabel = p => p.market === 'spread'
  ? `${p.side} ${p.line > 0 ? '+' : ''}${p.line}`
  : `${p.side === 'over' ? 'Over' : 'Under'} ${p.line}`;
const etTime = iso => new Date(iso).toLocaleTimeString('en-US', { timeZone: 'America/New_York', hour: 'numeric', minute: '2-digit' });

const fmtPrice = n => n == null ? '' : ` (${n > 0 ? '+' : ''}${n})`;

// One push per run listing new takes and leans upgraded to takes (ntfy.sh topic in
// NTFY_TOPIC). New leans don't alert; they're on the site.
async function notify(changes) {
  const topic = process.env.NTFY_TOPIC;
  const takes = changes.filter(c => c.pick.tier === 'take');
  if (!topic || !takes.length) return;
  const body = takes.map(({ kind, pick, game, commence, range }) =>
    `${kind === 'upgrade' ? 'UPGRADED TO TAKE' : 'TAKE'}: ${pickLabel(pick)}${fmtPrice(pick.price)} | ${game}, ${etTime(commence)} ET (edge ${pick.edge})` +
    (range ? `\n   Still a bet at: ${range}` : '')).join('\n');
  try {
    const r = await fetch(`https://ntfy.sh/${encodeURIComponent(topic)}`, {
      method: 'POST', body,
      headers: { Title: `TrueLine: ${takes.length} new take${takes.length > 1 ? 's' : ''}`,
                 Tags: 'basketball', Priority: 'high', Click: 'https://truelinels.net' },
    });
    console.log(`Notification: HTTP ${r.status}`);
  } catch (e) {
    console.log(`Notification failed (picks are saved regardless): ${e.message}`);
  }
}

// ── Parlay of the day ─────────────────────────────────────────
// Built once, from POSTED picks on games that haven't tipped, the first run (from
// POST_HOUR) with at least PARLAY_MIN eligible legs; then locked like the picks and
// saved to ncaab-parlay-YYYY-MM-DD.json. One leg per game, ordered by where the
// model has had its edge: spread takes, then spread leans (both ~57% after the first
// month in the 2025-26 backtest), and total takes (~50%) only to reach PARLAY_MIN.
// fill_ncaab_results.py grades it once every leg is final.
const PARLAY_MIN = 4, PARLAY_MAX = 6;
const toDecimal = odds => (odds ?? -110) < 0 ? 1 + 100 / Math.abs(odds ?? -110) : 1 + odds / 100;
const toAmerican = dec => dec >= 2 ? Math.round((dec - 1) * 100) : Math.round(-100 / (dec - 1));
function buildParlay(entries, nowMs) {
  const cands = [];
  for (const e of entries) {
    if (!e.commence || new Date(e.commence).getTime() <= nowMs) continue;
    const ps = (e.picks || []).filter(p => p.posted_at);
    const pick = ps.find(p => p.market === 'spread' && p.tier === 'take') || ps.find(p => p.market === 'spread')
              || ps.find(p => p.market === 'total' && p.tier === 'take');
    if (!pick) continue;
    cands.push({ rank: pick.market === 'spread' ? (pick.tier === 'take' ? 0 : 1) : 2, e, p: pick });
  }
  cands.sort((a, b) => a.rank - b.rank || b.p.edge - a.p.edge);
  const spreads = cands.filter(c => c.rank < 2).slice(0, PARLAY_MAX);
  const chosen = spreads.length >= PARLAY_MIN ? spreads
               : [...spreads, ...cands.filter(c => c.rank === 2)].slice(0, PARLAY_MIN);
  if (chosen.length < PARLAY_MIN) return null;
  const legs = chosen.map(({ e, p }) => ({
    game_id: e.game_id, game: e.game, commence: e.commence,
    market: p.market, tier: p.tier, side: p.side, sideIsHome: p.sideIsHome ?? null,
    line: p.line, price: p.price ?? -110, edge: p.edge, label: pickLabel(p),
  }));
  const decimal = legs.reduce((d, l) => d * toDecimal(l.price), 1);
  return { built_at: new Date(nowMs).toISOString(), legs,
           decimal: Math.round(decimal * 1000) / 1000, odds: toAmerican(decimal), result: null };
}

// ── Lotto parlay ───────────────────────────────────────────────
// A long shot built beside the regular parlay, saved to ncaab-lotto-YYYY-MM-DD.json
// and graded/recorded separately. Same eligibility (posted picks, games not yet
// tipped, one leg per game), wider pool: spread takes, spread leans, total takes,
// total leans, biggest gap first. Legs are added until the price reaches
// LOTTO_TARGET (decimal 101 = +10000) with at least LOTTO_MIN legs, up to LOTTO_MAX.
const LOTTO_MIN = 6, LOTTO_MAX = 10, LOTTO_TARGET = 101;
function buildLotto(entries, nowMs) {
  const rankOf = p => ({ 'spread:take': 0, 'spread:lean': 1, 'total:take': 2, 'total:lean': 3 })[`${p.market}:${p.tier}`];
  const cands = [];
  for (const e of entries) {
    if (!e.commence || new Date(e.commence).getTime() <= nowMs) continue;
    const ps = (e.picks || []).filter(p => p.posted_at && rankOf(p) != null).sort((a, b) => rankOf(a) - rankOf(b));
    if (ps.length) cands.push({ rank: rankOf(ps[0]), e, p: ps[0] });
  }
  cands.sort((a, b) => a.rank - b.rank || b.p.edge - a.p.edge);
  const chosen = [];
  let dec = 1;
  for (const c of cands) {
    if (chosen.length >= LOTTO_MAX || (chosen.length >= LOTTO_MIN && dec >= LOTTO_TARGET)) break;
    chosen.push(c); dec *= toDecimal(c.p.price ?? -110);
  }
  if (chosen.length < LOTTO_MIN) return null;
  const legs = chosen.map(({ e, p }) => ({
    game_id: e.game_id, game: e.game, commence: e.commence,
    market: p.market, tier: p.tier, side: p.side, sideIsHome: p.sideIsHome ?? null,
    line: p.line, price: p.price ?? -110, edge: p.edge, label: pickLabel(p),
  }));
  return { kind: 'lotto', built_at: new Date(nowMs).toISOString(), legs,
           decimal: Math.round(dec * 1000) / 1000, odds: toAmerican(dec), result: null };
}

// ── Ludicrous parlay ───────────────────────────────────────────
// Every posted take on a game not yet tipped, one leg per game (the spread take
// if a game has both; books won't parlay two bets from one game), at least
// LUDICROUS_MIN, at most LUDICROUS_MAX (a common sportsbook leg limit).
// ncaab-ludicrous-YYYY-MM-DD.json; graded and recorded on its own.
const LUDICROUS_MIN = 3, LUDICROUS_MAX = 25;
function buildLudicrous(entries, nowMs) {
  const chosen = [];
  for (const e of entries) {
    if (!e.commence || new Date(e.commence).getTime() <= nowMs) continue;
    const takes = (e.picks || []).filter(p => p.posted_at && p.tier === 'take');
    const p = takes.find(x => x.market === 'spread') || takes[0];
    if (p) chosen.push({ e, p });
  }
  chosen.sort((a, b) => b.p.edge - a.p.edge);
  if (chosen.length < LUDICROUS_MIN) return null;
  const legs = chosen.slice(0, LUDICROUS_MAX).map(({ e, p }) => ({
    game_id: e.game_id, game: e.game, commence: e.commence,
    market: p.market, tier: p.tier, side: p.side, sideIsHome: p.sideIsHome ?? null,
    line: p.line, price: p.price ?? -110, edge: p.edge, label: pickLabel(p),
  }));
  const dec = legs.reduce((d, l) => d * toDecimal(l.price), 1);
  return { kind: 'ludicrous', built_at: new Date(nowMs).toISOString(), legs,
           decimal: Math.round(dec * 1000) / 1000, odds: toAmerican(dec), result: null };
}

async function notifyParlay(parlay) {
  const topic = process.env.NTFY_TOPIC;
  if (!topic) return;
  const fmt = n => (n > 0 ? '+' : '') + n;
  const body = parlay.legs.map(l => `${l.label} (${fmt(l.price)}) | ${l.game}, ${etTime(l.commence)} ET`).join('\n') +
    `\n$10 pays $${(10 * parlay.decimal).toFixed(2)}`;
  try {
    const r = await fetch(`https://ntfy.sh/${encodeURIComponent(topic)}`, {
      method: 'POST', body,
      headers: { Title: `TrueLine: ${{ lotto: 'Lotto parlay', ludicrous: 'LUDICROUS parlay' }[parlay.kind] || 'Parlay of the day'} (${parlay.legs.length} legs, ${fmt(parlay.odds)})`,
                 Tags: { lotto: 'tickets', ludicrous: 'rocket' }[parlay.kind] || 'slot_machine', Priority: 'default',
                 Click: `https://truelinels.net/#${parlay.kind || 'parlay'}` },
    });
    console.log(`Parlay notification: HTTP ${r.status}`);
  } catch (e) {
    console.log(`Parlay notification failed: ${e.message}`);
  }
}

async function main() {
  const isoDate = process.env.DATE || easternToday();
  const espnDate = isoDate.replace(/-/g, '');
  const filename = `ncaab-log-${isoDate}.json`;

  const model = await site.load({ root: path.join(__dirname, '..', '..') });
  const { games, cfg, ratingsCount } = await model.run(espnDate);
  console.log(`${isoDate}: ${games.length} games on ESPN, ${ratingsCount} rated teams.`);
  if (!games.length) { console.log('No games — nothing to log.'); return; }

  const log = (await gistFetch(filename)) || [];
  const byId = new Map(log.map(e => [e.game_id, e]));
  const now = Date.now();
  const nowIso = new Date(now).toISOString();
  const open = new Date(now).getHours() >= POST_HOUR;   // TZ=America/New_York in the workflow
  const changes = [];
  let written = 0, frozen = 0, unrated = 0;

  for (const g of games) {
    if (!g.time || now >= new Date(g.time).getTime() || g.statusName !== 'STATUS_SCHEDULED') {
      frozen++;
      continue;  // tipped (or postponed/cancelled): keep whatever was logged before
    }
    if (!g.pred) { unrated++; continue; }

    const prev = byId.get(g.id);
    const posted = postPicks(prev?.picks, picksFor(g, cfg), nowIso, open);
    const entry = {
      game_id:   g.id,
      game:      `${g.away} @ ${g.home}`,
      home:      g.home,
      away:      g.away,
      hKey:      g.hKey,
      aKey:      g.aKey,
      neutral:   g.neutral,
      commence:  g.time,
      first_logged: prev?.first_logged || new Date(now).toISOString(),
      logged_at: new Date(now).toISOString(),
      model: {
        margin: g.pred.margin,      // + = home by this much
        total:  g.pred.total,
        homeWinProb: g.pred.homeWinProb,
        hB2B: g.hB2B, aB2B: g.aB2B, awayTravel: g.awayTravel,
        hInjuries: g.hInjuries.length, aInjuries: g.aInjuries.length,
        // Torvik games played (0 = preseason projection) — lets the record
        // separate early-season picks, when ratings are mostly priors.
        hGames: g.pred.hRating.games ?? null, aGames: g.pred.aRating.games ?? null,
      },
      vegas: {
        spread: g.vegasSpread?.point ?? null,  // home line (− = home favored)
        total:  g.vegasTotal?.point ?? null,
      },
      picks: posted.picks,
      result: null,
    };
    for (const c of posted.changes) {
      const p = c.pick;
      const range = model.betRange(g, { market: p.market, home: p.sideIsHome, over: p.side === 'over' });
      changes.push({ ...c, game: entry.game, commence: entry.commence, range });
    }
    if (prev && JSON.stringify({ ...prev, logged_at: 0 }) === JSON.stringify({ ...entry, logged_at: 0 })) continue;
    byId.set(g.id, entry);
    written++;
  }

  console.log(`Updated ${written}, already tipped ${frozen}, unrated (non-D1 opponent) ${unrated}.`);
  if (!written) {
    await parlayStep(isoDate, [...byId.values()], now, open);
    return;
  }

  const out = [...byId.values()].sort((a, b) => a.commence.localeCompare(b.commence));
  const nPicks = out.reduce((s, e) => s + e.picks.length, 0);
  console.log(`Writing ${filename}: ${out.length} games, ${nPicks} leans/takes.`);
  console.log(`Gist PATCH status: ${await gistPatch(filename, out)}`);
  if (!open) console.log(`Before ${POST_HOUR}am ET: games updated, no picks posted.`);
  console.log(`New/upgraded picks this run: ${changes.length} (${changes.filter(c => c.pick.tier === 'take').length} takes alerted)`);
  await notify(changes);
  await parlayStep(isoDate, out, now, open);
}

// Builds and saves the day's parlay if it doesn't exist yet. Its own try/catch:
// a parlay problem must never fail the pick log.
async function parlayStep(isoDate, entries, now, open) {
  if (!open) return;
  for (const [file, build, min] of [[`ncaab-parlay-${isoDate}.json`, buildParlay, PARLAY_MIN],
                                     [`ncaab-lotto-${isoDate}.json`, buildLotto, LOTTO_MIN],
                                     [`ncaab-ludicrous-${isoDate}.json`, buildLudicrous, LUDICROUS_MIN]]) {
    try {
      if (await gistFetch(file)) continue;                     // already built: locked
      const parlay = build(entries, now);
      if (!parlay) { console.log(`${file}: fewer than ${min} eligible picks so far.`); continue; }
      console.log(`${file}: ${parlay.legs.length} legs, ${parlay.odds > 0 ? '+' : ''}${parlay.odds} — ` +
                  parlay.legs.map(l => l.label).join(' / '));
      console.log(`Gist PATCH ${file}: ${await gistPatch(file, parlay)}`);
      await notifyParlay(parlay);
    } catch (e) {
      console.log(`${file} step failed (picks are saved regardless): ${e.message}`);
    }
  }
}

module.exports = { picksFor, postPicks, buildParlay, buildLotto, buildLudicrous };

if (require.main === module) {
  main().catch(e => { console.error(`ERROR: ${e.message}`); process.exit(1); });
}
