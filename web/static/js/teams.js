/**
 * NBA Team metadata — colors, names, conferences.
 * Used for dynamic theming and display throughout the dashboard.
 */
const NBA_TEAMS = {
  ATL: { name: "Atlanta Hawks",          city: "Atlanta",       abbr: "ATL", conference: "East", primary: "#E03A3E", secondary: "#C1D32F", tertiary: "#26282A" },
  BOS: { name: "Boston Celtics",         city: "Boston",        abbr: "BOS", conference: "East", primary: "#007A33", secondary: "#BA9653", tertiary: "#000000" },
  BKN: { name: "Brooklyn Nets",          city: "Brooklyn",      abbr: "BKN", conference: "East", primary: "#000000", secondary: "#FFFFFF", tertiary: "#777D84" },
  CHA: { name: "Charlotte Hornets",      city: "Charlotte",     abbr: "CHA", conference: "East", primary: "#1D1160", secondary: "#00788C", tertiary: "#A1A1A4" },
  CHI: { name: "Chicago Bulls",          city: "Chicago",       abbr: "CHI", conference: "East", primary: "#CE1141", secondary: "#000000", tertiary: "#FFFFFF" },
  CLE: { name: "Cleveland Cavaliers",    city: "Cleveland",     abbr: "CLE", conference: "East", primary: "#860038", secondary: "#FDBB30", tertiary: "#041E42" },
  DAL: { name: "Dallas Mavericks",       city: "Dallas",        abbr: "DAL", conference: "West", primary: "#00538C", secondary: "#002B5E", tertiary: "#B8C4CA" },
  DEN: { name: "Denver Nuggets",         city: "Denver",        abbr: "DEN", conference: "West", primary: "#0E2240", secondary: "#FEC524", tertiary: "#8B2131" },
  DET: { name: "Detroit Pistons",        city: "Detroit",       abbr: "DET", conference: "East", primary: "#C8102E", secondary: "#1D42BA", tertiary: "#BEC0C2" },
  GSW: { name: "Golden State Warriors",  city: "Golden State",  abbr: "GSW", conference: "West", primary: "#1D428A", secondary: "#FFC72C", tertiary: "#006BB6" },
  HOU: { name: "Houston Rockets",        city: "Houston",       abbr: "HOU", conference: "West", primary: "#CE1141", secondary: "#000000", tertiary: "#C4CED4" },
  IND: { name: "Indiana Pacers",         city: "Indiana",       abbr: "IND", conference: "East", primary: "#002D62", secondary: "#FDBB30", tertiary: "#BEC0C2" },
  LAC: { name: "LA Clippers",            city: "Los Angeles",   abbr: "LAC", conference: "West", primary: "#C8102E", secondary: "#1D428A", tertiary: "#BEC0C2" },
  LAL: { name: "Los Angeles Lakers",     city: "Los Angeles",   abbr: "LAL", conference: "West", primary: "#552583", secondary: "#FDB927", tertiary: "#000000" },
  MEM: { name: "Memphis Grizzlies",      city: "Memphis",       abbr: "MEM", conference: "West", primary: "#5D76A9", secondary: "#12173F", tertiary: "#F5B112" },
  MIA: { name: "Miami Heat",             city: "Miami",         abbr: "MIA", conference: "East", primary: "#98002E", secondary: "#F9A01B", tertiary: "#000000" },
  MIL: { name: "Milwaukee Bucks",        city: "Milwaukee",     abbr: "MIL", conference: "East", primary: "#00471B", secondary: "#EEE1C6", tertiary: "#0077C0" },
  MIN: { name: "Minnesota Timberwolves", city: "Minnesota",     abbr: "MIN", conference: "West", primary: "#0C2340", secondary: "#236192", tertiary: "#78BE20" },
  NOP: { name: "New Orleans Pelicans",   city: "New Orleans",   abbr: "NOP", conference: "West", primary: "#0C2340", secondary: "#C8102E", tertiary: "#85714D" },
  NYK: { name: "New York Knicks",        city: "New York",      abbr: "NYK", conference: "East", primary: "#006BB6", secondary: "#F58426", tertiary: "#BEC0C2" },
  OKC: { name: "Oklahoma City Thunder",  city: "Oklahoma City", abbr: "OKC", conference: "West", primary: "#007AC1", secondary: "#EF6C00", tertiary: "#002D62" },
  ORL: { name: "Orlando Magic",          city: "Orlando",       abbr: "ORL", conference: "East", primary: "#0077C0", secondary: "#C4CED4", tertiary: "#000000" },
  PHI: { name: "Philadelphia 76ers",     city: "Philadelphia",  abbr: "PHI", conference: "East", primary: "#006BB6", secondary: "#ED174C", tertiary: "#002B5C" },
  PHX: { name: "Phoenix Suns",           city: "Phoenix",       abbr: "PHX", conference: "West", primary: "#1D1160", secondary: "#E56020", tertiary: "#000000" },
  POR: { name: "Portland Trail Blazers", city: "Portland",      abbr: "POR", conference: "West", primary: "#E03A3E", secondary: "#000000", tertiary: "#FFFFFF" },
  SAC: { name: "Sacramento Kings",       city: "Sacramento",    abbr: "SAC", conference: "West", primary: "#5A2D81", secondary: "#63727A", tertiary: "#000000" },
  SAS: { name: "San Antonio Spurs",      city: "San Antonio",   abbr: "SAS", conference: "West", primary: "#C4CED4", secondary: "#000000", tertiary: "#BAC3C9" },
  TOR: { name: "Toronto Raptors",        city: "Toronto",       abbr: "TOR", conference: "East", primary: "#CE1141", secondary: "#000000", tertiary: "#A1A1A4" },
  UTA: { name: "Utah Jazz",              city: "Utah",          abbr: "UTA", conference: "West", primary: "#002B5C", secondary: "#00471B", tertiary: "#F9A01B" },
  WAS: { name: "Washington Wizards",     city: "Washington",    abbr: "WAS", conference: "East", primary: "#002B5C", secondary: "#E31837", tertiary: "#C4CED4" },
};

/** Get a sorted array of all team abbreviations */
function getAllTeamAbbrs() {
  return Object.keys(NBA_TEAMS).sort();
}

/** Get team display info with fallback */
function getTeam(abbr) {
  return NBA_TEAMS[abbr] || { name: abbr, city: "", abbr: abbr, conference: "", primary: "#666", secondary: "#999", tertiary: "#333" };
}
