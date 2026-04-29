/**
 * NBA Win Probability Dashboard — Client-side application
 */

// ============================================================
// State
// ============================================================
let currentModel = 'xgboost';
let activeGameCard = null;

// ============================================================
// Init
// ============================================================
document.addEventListener('DOMContentLoaded', () => {
  initDate();
  initModelToggle();
  initTeamSelects();
  initBuilderForm();
  initQuickPicks();
  loadTodaysGames();
});

function initDate() {
  const el = document.getElementById('scoreboardDate');
  if (el) {
    const now = new Date();
    el.textContent = now.toLocaleDateString('en-US', {
      weekday: 'long', month: 'long', day: 'numeric', year: 'numeric'
    });
  }
}

// ============================================================
// Model Toggle
// ============================================================
function initModelToggle() {
  const btns = document.querySelectorAll('.model-btn');
  btns.forEach(btn => {
    btn.addEventListener('click', () => {
      btns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      currentModel = btn.dataset.model;
      // Refresh today's games with new model
      loadTodaysGames();
    });
  });
}

// ============================================================
// Team Selects
// ============================================================
function initTeamSelects() {
  const homeSelect = document.getElementById('homeSelect');
  const awaySelect = document.getElementById('awaySelect');
  const teams = getAllTeamAbbrs();

  teams.forEach((abbr, i) => {
    const team = getTeam(abbr);
    const optH = new Option(`${abbr} — ${team.name}`, abbr);
    const optA = new Option(`${abbr} — ${team.name}`, abbr);
    homeSelect.add(optH);
    awaySelect.add(optA);
  });

  // Defaults
  homeSelect.value = 'BOS';
  awaySelect.value = 'LAL';
}

// ============================================================
// Builder Form
// ============================================================
function initBuilderForm() {
  const form = document.getElementById('builderForm');
  form.addEventListener('submit', async (e) => {
    e.preventDefault();
    const home = document.getElementById('homeSelect').value;
    const away = document.getElementById('awaySelect').value;
    if (home === away) { alert('Pick two different teams!'); return; }

    await predictMatchup(home, away);
  });
}

// ============================================================
// Quick Picks
// ============================================================
function initQuickPicks() {
  document.querySelectorAll('.quick-pick').forEach(btn => {
    btn.addEventListener('click', async () => {
      const home = btn.dataset.home;
      const away = btn.dataset.away;
      document.getElementById('homeSelect').value = home;
      document.getElementById('awaySelect').value = away;
      await predictMatchup(home, away);
    });
  });
}

// ============================================================
// Today's Games
// ============================================================
async function loadTodaysGames() {
  const strip = document.getElementById('scoreboardStrip');
  const loading = document.getElementById('scoreboardLoading');
  if (loading) loading.style.display = 'flex';

  try {
    const resp = await fetch(`/api/today?model=${currentModel}`);
    const data = await resp.json();
    if (loading) loading.style.display = 'none';

    if (!data.games || data.games.length === 0) {
      strip.innerHTML = '<div class="game-card__no-games">No games scheduled today — try a custom matchup below!</div>';
      return;
    }

    strip.innerHTML = '';
    data.games.forEach((game, i) => {
      const card = createGameCard(game, i);
      strip.appendChild(card);
    });

    // Auto-select first game
    const firstCard = strip.querySelector('.game-card');
    if (firstCard) firstCard.click();
  } catch (err) {
    console.error('Failed to load today\'s games:', err);
    if (loading) loading.style.display = 'none';
    strip.innerHTML = '<div class="game-card__no-games">Could not load today\'s games — try a custom matchup!</div>';
  }
}

// ============================================================
// Game Card
// ============================================================
function createGameCard(game, index) {
  const homeTeam = getTeam(game.home_abbr);
  const awayTeam = getTeam(game.away_abbr);
  const homeIsWinner = game.home_win_prob > game.away_win_prob;

  const card = document.createElement('div');
  card.className = 'game-card animate-in';
  card.style.animationDelay = `${index * 0.08}s`;
  card.style.setProperty('--card-home-color', homeTeam.primary);
  card.style.setProperty('--card-away-color', awayTeam.primary);

  card.innerHTML = `
    <div class="game-card__teams">
      <div class="game-card__team">
        <div class="game-card__team-info">
          <span class="game-card__abbr" style="color:${homeTeam.primary}">${game.home_abbr}</span>
          <span class="game-card__home-tag">HOME</span>
        </div>
        <span class="game-card__pct ${homeIsWinner ? 'game-card__pct--winner' : ''}">${(game.home_win_prob * 100).toFixed(1)}%</span>
      </div>
      <div class="game-card__team">
        <div class="game-card__team-info">
          <span class="game-card__abbr" style="color:${awayTeam.primary}">${game.away_abbr}</span>
        </div>
        <span class="game-card__pct ${!homeIsWinner ? 'game-card__pct--winner' : ''}">${(game.away_win_prob * 100).toFixed(1)}%</span>
      </div>
    </div>
    <div class="game-card__bar">
      <div class="game-card__bar-fill" style="width:${(game.home_win_prob * 100).toFixed(1)}%; background: linear-gradient(90deg, ${homeTeam.primary}, ${homeTeam.primary}88);"></div>
    </div>
  `;

  card.addEventListener('click', () => {
    document.querySelectorAll('.game-card').forEach(c => c.classList.remove('active'));
    card.classList.add('active');
    showGameDetail(game);
  });

  // Animate bar after card appears
  requestAnimationFrame(() => {
    const bar = card.querySelector('.game-card__bar-fill');
    if (bar) bar.style.width = `${(game.home_win_prob * 100).toFixed(1)}%`;
  });

  return card;
}

// ============================================================
// Predict Custom Matchup
// ============================================================
async function predictMatchup(home, away) {
  const btn = document.getElementById('predictBtn');
  const btnText = btn.querySelector('.builder__btn-text');
  const btnLoading = btn.querySelector('.builder__btn-loading');
  btn.disabled = true;
  btnText.style.display = 'none';
  btnLoading.style.display = 'flex';

  setStatus('Predicting...');

  try {
    const resp = await fetch(`/api/predict?home=${home}&away=${away}&model=${currentModel}`);
    const data = await resp.json();
    if (data.error) throw new Error(data.error);

    // Deselect any scoreboard card
    document.querySelectorAll('.game-card').forEach(c => c.classList.remove('active'));
    showGameDetail(data);
    setStatus('Ready');
  } catch (err) {
    console.error('Prediction failed:', err);
    setStatus('Error', true);
    alert('Prediction failed: ' + err.message);
  } finally {
    btn.disabled = false;
    btnText.style.display = '';
    btnLoading.style.display = 'none';
  }
}

// ============================================================
// Show Game Detail
// ============================================================
async function showGameDetail(game) {
  const empty = document.getElementById('detailEmpty');
  const content = document.getElementById('detailContent');
  empty.style.display = 'none';
  content.style.display = 'block';

  const homeTeam = getTeam(game.home_abbr);
  const awayTeam = getTeam(game.away_abbr);
  const homeIsWinner = game.home_win_prob > game.away_win_prob;

  // Matchup header
  document.getElementById('homeAbbr').textContent = game.home_abbr;
  document.getElementById('homeAbbr').style.color = homeTeam.primary;
  document.getElementById('homeName').textContent = homeTeam.name;
  document.getElementById('awayAbbr').textContent = game.away_abbr;
  document.getElementById('awayAbbr').style.color = awayTeam.primary;
  document.getElementById('awayName').textContent = awayTeam.name;

  // Win probability bar
  const homePct = (game.home_win_prob * 100).toFixed(1);
  const awayPct = (game.away_win_prob * 100).toFixed(1);
  document.getElementById('homePct').textContent = `${homePct}%`;
  document.getElementById('awayPct').textContent = `${awayPct}%`;
  document.getElementById('homePctAbbr').textContent = game.home_abbr;
  document.getElementById('awayPctAbbr').textContent = game.away_abbr;

  const fillHome = document.getElementById('winProbFillHome');
  const fillAway = document.getElementById('winProbFillAway');
  fillHome.style.background = homeTeam.primary;
  fillAway.style.background = awayTeam.primary;

  // Animate width
  requestAnimationFrame(() => {
    fillHome.style.width = `${homePct}%`;
    fillAway.style.width = `${awayPct}%`;
  });

  // Winner
  const winnerText = document.getElementById('winnerText');
  const winner = homeIsWinner ? game.home_abbr : game.away_abbr;
  const winnerPct = homeIsWinner ? homePct : awayPct;
  winnerText.textContent = `Predicted Winner: ${winner} (${winnerPct}%)`;

  // Model badge
  document.getElementById('winProbModel').textContent = game.model === 'logistic_regression' ? 'Logistic Regression' : 'XGBoost';

  // Factor breakdown
  renderFactors(game.factors || {});

  // Load team details
  loadTeamRoster(game.home_abbr, 'home');
  loadTeamRoster(game.away_abbr, 'away');

  // Scroll detail into view on mobile
  if (window.innerWidth < 900) {
    document.getElementById('detailPanel').scrollIntoView({ behavior: 'smooth' });
  }
}

// ============================================================
// Factor Breakdown
// ============================================================
const FACTOR_COLORS = {
  'Team Record': '#3498db',
  'Injury Impact': '#e74c3c',
  'Season Target': '#9b59b6',
  'Offense/Defense': '#2ecc71',
  'Home Court': '#e67e22',
  'Playstyle': '#1abc9c',
  'Player Stats': '#f39c12',
  'Defensive Matchups': '#e74c3c',
  'Other': '#636e72',
};

const FACTOR_ORDER = [
  'Player Stats', 'Team Record', 'Offense/Defense',
  'Playstyle', 'Home Court', 'Injury Impact',
  'Season Target', 'Defensive Matchups', 'Other'
];

function renderFactors(factors) {
  const container = document.getElementById('factorsChart');
  container.innerHTML = '';

  // Sort by our preferred order, filter zero values last
  const sorted = FACTOR_ORDER
    .filter(f => factors[f] !== undefined)
    .map(f => ({ name: f, value: factors[f] || 0 }));

  // Add any unlisted factors
  Object.keys(factors).forEach(f => {
    if (!FACTOR_ORDER.includes(f)) {
      sorted.push({ name: f, value: factors[f] || 0 });
    }
  });

  // Sort by value descending
  sorted.sort((a, b) => b.value - a.value);

  sorted.forEach((f, i) => {
    const row = document.createElement('div');
    row.className = 'factor-row animate-in';
    row.style.animationDelay = `${i * 0.05 + 0.2}s`;
    row.style.opacity = '0';

    const pct = (f.value * 100).toFixed(1);
    const color = FACTOR_COLORS[f.name] || '#636e72';

    row.innerHTML = `
      <span class="factor-name">${f.name}</span>
      <div class="factor-bar-bg">
        <div class="factor-bar-fill" style="width:0%; background:${color};"></div>
      </div>
      <span class="factor-pct">${pct}%</span>
    `;

    container.appendChild(row);

    // Animate bar fill
    setTimeout(() => {
      const bar = row.querySelector('.factor-bar-fill');
      bar.style.width = `${Math.min(f.value * 100 / 0.5 * 100, 100)}%`;
    }, i * 50 + 300);
  });
}

// ============================================================
// Team Roster
// ============================================================
async function loadTeamRoster(abbr, side) {
  const titleEl = document.getElementById(`${side}RosterTitle`);
  const listEl = document.getElementById(`${side}RosterList`);
  titleEl.textContent = `${abbr} Rotation`;
  listEl.innerHTML = '<div class="roster-loading"><div class="spinner spinner--sm"></div></div>';

  try {
    const resp = await fetch(`/api/team/${abbr}`);
    const data = await resp.json();

    const team = getTeam(abbr);

    // Update record in matchup header
    if (data.record) {
      const recordEl = document.getElementById(`${side}Record`);
      if (recordEl) recordEl.textContent = `${data.record.wins}-${data.record.losses}`;
    }

    let html = '';

    // Header row
    html += `<div class="roster-player">
      <span class="roster-player__name" style="font-size:0.65rem;color:var(--text-muted);">PLAYER</span>
      <div class="roster-player__stats">
        <span class="roster-player__stat roster-player__stat--header">MIN</span>
        <span class="roster-player__stat roster-player__stat--header">PTS</span>
        <span class="roster-player__stat roster-player__stat--header">REB</span>
        <span class="roster-player__stat roster-player__stat--header">AST</span>
      </div>
    </div>`;

    // Players
    if (data.roster && data.roster.length > 0) {
      data.roster.slice(0, 8).forEach(p => {
        html += `<div class="roster-player">
          <span class="roster-player__name">${p.name}</span>
          <div class="roster-player__stats">
            <span class="roster-player__stat">${p.minutes}</span>
            <span class="roster-player__stat">${p.points}</span>
            <span class="roster-player__stat">${p.rebounds}</span>
            <span class="roster-player__stat">${p.assists}</span>
          </div>
        </div>`;
      });
    }

    // Injuries
    if (data.injuries && data.injuries.length > 0) {
      html += `<div style="margin-top:0.75rem; padding-top:0.5rem; border-top:1px solid var(--border);">
        <div style="font-size:0.65rem; font-weight:600; color:var(--text-muted); text-transform:uppercase; letter-spacing:0.08em; margin-bottom:0.4rem;">Injuries</div>`;
      data.injuries.forEach(inj => {
        const statusClass = inj.status.replace(/\s/g, '');
        html += `<div class="roster-player">
          <span class="roster-player__name">${inj.player}</span>
          <span class="injury-badge injury-badge--${statusClass}">${inj.status}</span>
        </div>`;
      });
      html += '</div>';
    }

    listEl.innerHTML = html;
  } catch (err) {
    console.error(`Failed to load roster for ${abbr}:`, err);
    listEl.innerHTML = '<div style="color:var(--text-muted);font-size:0.8rem;padding:0.5rem;">Could not load roster</div>';
  }
}

// ============================================================
// Status
// ============================================================
function setStatus(text, isError = false) {
  const dot = document.querySelector('.status-dot');
  const txt = document.querySelector('.status-text');
  txt.textContent = text;
  dot.style.background = isError ? 'var(--red)' : 'var(--green)';
  dot.style.boxShadow = isError ? '0 0 6px var(--red)' : '0 0 6px var(--green)';
}
