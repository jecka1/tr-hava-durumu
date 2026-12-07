/* Türkiye Hassas Hava Durumu — Sade PWA İstemcisi */
(function () {
  "use strict";

  const STORAGE_LAST_ID = "tr_hava_last_id";
  const STORAGE_RECENTS = "tr_hava_recents_v1";

  const DEFAULT_CHIPS = [
    { id: "il-34", label: "İstanbul" },
    { id: "il-06", label: "Ankara" },
    { id: "il-35", label: "İzmir" },
    { id: "il-07", label: "Antalya" },
    { id: "il-16", label: "Bursa" },
  ];

  const MONTHS_TR = ["Oca", "Şub", "Mar", "Nis", "May", "Haz", "Tem", "Ağu", "Eyl", "Eki", "Kas", "Ara"];
  const PRECIP_CONDITIONS = new Set([
    "drizzle",
    "rain",
    "heavy_rain",
    "sleet",
    "snow",
    "heavy_snow",
    "thunderstorm",
  ]);

  // Clean Vector Weather Icons (Day & Night aware)
  function getWeatherSvg(cond, isDay = true) {
    const sun = `<circle cx="32" cy="32" r="13" fill="#FBBF24"/><g stroke="#FBBF24" stroke-width="3.5" stroke-linecap="round"><line x1="32" y1="8" x2="32" y2="13"/><line x1="32" y1="51" x2="32" y2="56"/><line x1="8" y1="32" x2="13" y2="32"/><line x1="51" y1="32" x2="56" y2="32"/><line x1="15" y1="15" x2="18.6" y2="18.6"/><line x1="45.4" y1="45.4" x2="49" y2="49"/><line x1="49" y1="15" x2="45.4" y2="18.6"/><line x1="18.6" y1="45.4" x2="15" y2="49"/></g>`;
    const moon = `<path d="M41 37.5A14.5 14.5 0 0 1 25.5 22c0-3.3 1.1-6.3 3-8.7A15.5 15.5 0 1 0 47.7 35c-2 .9-4.3 2.5-6.7 2.5z" fill="#FDE68A"/>`;
    const cloudMain = `<path d="M20 46h25a10 10 0 0 0 1.2-19.9A14 14 0 0 0 19.3 22 11.5 11.5 0 0 0 20 46z" fill="#E2E8F0"/>`;
    const cloudDark = `<path d="M20 44h25a10 10 0 0 0 1.2-19.9A14 14 0 0 0 19.3 20 11.5 11.5 0 0 0 20 44z" fill="#CBD5E1"/>`;

    switch (cond) {
      case "clear":
        return `<svg viewBox="0 0 64 64" fill="none">${isDay ? sun : moon}</svg>`;
      case "partly_cloudy":
        return `<svg viewBox="0 0 64 64" fill="none">${
          isDay
            ? `<circle cx="24" cy="24" r="10" fill="#FBBF24"/><g stroke="#FBBF24" stroke-width="3" stroke-linecap="round"><line x1="24" y1="7" x2="24" y2="10"/><line x1="7" y1="24" x2="10" y2="24"/><line x1="12" y1="12" x2="14.5" y2="14.5"/><line x1="36" y1="12" x2="33.5" y2="14.5"/></g>`
            : `<path d="M29 26A10 10 0 0 1 19 16c0-2.1.7-4 1.9-5.6a10.8 10.8 0 1 0 12.6 14.2c-1.4.6-2.9 1.4-4.5 1.4z" fill="#FDE68A"/>`
        }${cloudMain}</svg>`;
      case "cloudy":
        return `<svg viewBox="0 0 64 64" fill="none"><path d="M26 38h21a8 8 0 0 0 .8-16A11 11 0 0 0 26.5 19a9 9 0 0 0-.5 19z" fill="#94A3B8"/>${cloudMain}</svg>`;
      case "fog":
        return `<svg viewBox="0 0 64 64" fill="none">${cloudDark}<g stroke="#BAE6FD" stroke-width="3.2" stroke-linecap="round"><line x1="16" y1="50" x2="48" y2="50"/><line x1="20" y1="56" x2="44" y2="56"/></g></svg>`;
      case "drizzle":
        return `<svg viewBox="0 0 64 64" fill="none">${cloudDark}<g stroke="#7DD3FC" stroke-width="3" stroke-linecap="round"><line x1="25" y1="49" x2="23" y2="55"/><line x1="37" y1="49" x2="35" y2="55"/></g></svg>`;
      case "rain":
        return `<svg viewBox="0 0 64 64" fill="none">${cloudDark}<g stroke="#38BDF8" stroke-width="3.2" stroke-linecap="round"><line x1="22" y1="48" x2="19" y2="57"/><line x1="32" y1="48" x2="29" y2="57"/><line x1="42" y1="48" x2="39" y2="57"/></g></svg>`;
      case "heavy_rain":
        return `<svg viewBox="0 0 64 64" fill="none">${cloudDark}<g stroke="#0EA5E9" stroke-width="3.5" stroke-linecap="round"><line x1="20" y1="47" x2="16" y2="58"/><line x1="29" y1="47" x2="25" y2="58"/><line x1="38" y1="47" x2="34" y2="58"/><line x1="47" y1="47" x2="43" y2="58"/></g></svg>`;
      case "sleet":
        return `<svg viewBox="0 0 64 64" fill="none">${cloudDark}<line x1="23" y1="48" x2="20" y2="57" stroke="#38BDF8" stroke-width="3.2" stroke-linecap="round"/><circle cx="33" cy="53" r="3" fill="#E0F2FE"/><line x1="43" y1="48" x2="40" y2="57" stroke="#38BDF8" stroke-width="3.2" stroke-linecap="round"/></svg>`;
      case "snow":
        return `<svg viewBox="0 0 64 64" fill="none">${cloudDark}<g fill="#F8FAFC"><circle cx="22" cy="52" r="3"/><circle cx="32" cy="56" r="3"/><circle cx="42" cy="52" r="3"/></g></svg>`;
      case "heavy_snow":
        return `<svg viewBox="0 0 64 64" fill="none">${cloudDark}<g fill="#FFFFFF"><circle cx="19" cy="50" r="3.2"/><circle cx="28" cy="56" r="3.2"/><circle cx="37" cy="50" r="3.2"/><circle cx="45" cy="56" r="3.2"/></g></svg>`;
      case "thunderstorm":
        return `<svg viewBox="0 0 64 64" fill="none">${cloudDark}<polygon points="33,44 24,54 31,54 28,62 41,50 34,50" fill="#FACC15"/><line x1="20" y1="48" x2="17" y2="56" stroke="#38BDF8" stroke-width="3" stroke-linecap="round"/></svg>`;
      default:
        return `<svg viewBox="0 0 64 64" fill="none">${cloudMain}</svg>`;
    }
  }

  function applySkyTheme(cond, isDay) {
    const wetSet = new Set(["drizzle", "rain", "heavy_rain", "sleet", "snow", "heavy_snow", "thunderstorm"]);
    let sky = "day-clear";
    let themeHex = "#164e87";
    if (!isDay) {
      sky = wetSet.has(cond) ? "night-wet" : "night-clear";
      themeHex = wetSet.has(cond) ? "#0c1421" : "#0b1326";
    } else if (wetSet.has(cond)) {
      sky = "day-wet";
      themeHex = "#1f2d3d";
    } else if (cond === "cloudy" || cond === "fog") {
      sky = "day-cloudy";
      themeHex = "#2c3e55";
    }
    document.body.setAttribute("data-sky", sky);
    const metaTheme = document.getElementById("meta-theme-color");
    if (metaTheme) metaTheme.setAttribute("content", themeHex);
  }

  // DOM Elements
  const searchInput = document.getElementById("search-input");
  const searchClear = document.getElementById("search-clear");
  const searchDropdown = document.getElementById("search-dropdown");
  const quickChipsEl = document.getElementById("quick-chips");
  const syncBanner = document.getElementById("sync-banner");
  const syncMessage = document.getElementById("sync-message");
  const weatherMain = document.getElementById("weather-main");

  const btnBrowse = document.getElementById("btn-browse");
  const btnGps = document.getElementById("btn-gps");
  const pickerModal = document.getElementById("picker-modal");
  const pickerTitle = document.getElementById("picker-title");
  const pickerBack = document.getElementById("picker-back");
  const pickerClose = document.getElementById("picker-close");
  const pickerFilter = document.getElementById("picker-filter");
  const pickerList = document.getElementById("picker-list");

  let isStaticMode = document.documentElement.getAttribute("data-mode") === "static";
  let staticAllLocations = null;
  let staticSearchableLocations = null;
  let staticLocationsPromise = null;
  let lastFetchEpochMs = 0;

  let currentLocId = localStorage.getItem(STORAGE_LAST_ID) || "il-34";
  let currentForecastData = null;
  let provincesTree = null;
  let activeProvinceInPicker = null;
  let searchDebounce = null;
  let syncPollTimer = null;

  const DEFAULT_SEARCH_IDS = [
    "il-34", "il-06", "il-35", "il-07", "il-16", "il-01",
    "il-61", "il-25", "il-42", "il-21", "il-55", "il-27",
  ];

  function normalizeTrQuery(q) {
    const map = {
      "İ": "i", "I": "i", "ı": "i",
      "Ş": "s", "ş": "s",
      "Ğ": "g", "ğ": "g",
      "Ü": "u", "ü": "u",
      "Ö": "o", "ö": "o",
      "Ç": "c", "ç": "c",
      "â": "a", "Â": "a", "î": "i", "Î": "i", "û": "u", "Û": "u",
    };
    let s = (q || "").replace(/[İIıŞşĞğÜüÖöÇçâÂîÎûÛ]/g, (ch) => map[ch] || ch).toLowerCase();
    s = s.replace(/[^a-z0-9\s]/g, " ").replace(/\s+/g, " ").trim();
    return s;
  }

  async function ensureStaticLocationsLoaded() {
    if (staticAllLocations) return;
    if (!staticLocationsPromise) {
      staticLocationsPromise = fetch("./data/locations_index.json", { cache: "no-cache" })
        .then((r) => {
          if (!r.ok) throw new Error("Konum indeksi yüklenemedi");
          return r.json();
        })
        .then((locs) => {
          staticAllLocations = locs;
          const redundantMerkez = new Set();
          const byPlate = new Map();

          locs.forEach((loc) => {
            if (loc.kind === "il" && loc.merkez_district_id) {
              redundantMerkez.add(loc.merkez_district_id);
            }
            if (loc.kind === "il") {
              byPlate.set(loc.plate, {
                id: loc.id,
                plate: loc.plate,
                name: loc.province,
                elevation_m: loc.elevation_m,
                districts: [],
              });
            }
          });

          const searchable = [];
          locs.forEach((loc) => {
            if (loc.kind === "ilce" && byPlate.has(loc.plate)) {
              byPlate.get(loc.plate).districts.push({
                id: loc.id,
                name: loc.district,
                display_name: loc.display_name,
                elevation_m: loc.elevation_m,
              });
            }
            if (!redundantMerkez.has(loc.id)) {
              searchable.push({
                ...loc,
                _norm_name: normalizeTrQuery(loc.display_name),
                _norm_dist: normalizeTrQuery(loc.district),
                _norm_prov: normalizeTrQuery(loc.province),
                _search: loc.search_text || normalizeTrQuery(`${loc.district} ${loc.province}`),
              });
            }
          });

          staticSearchableLocations = searchable;
          if (!provincesTree) {
            provincesTree = Array.from(byPlate.keys())
              .sort((a, b) => a - b)
              .map((k) => byPlate.get(k));
          }
        })
        .catch((err) => {
          staticLocationsPromise = null;
          throw err;
        });
    }
    return staticLocationsPromise;
  }

  function searchLocationsClient(q, limit = 15) {
    if (!staticSearchableLocations) return [];
    const nq = normalizeTrQuery(q);
    if (!nq) {
      const lookup = new Map(staticSearchableLocations.map((it) => [it.id, it]));
      return DEFAULT_SEARCH_IDS.filter((id) => lookup.has(id)).map((id) => lookup.get(id)).slice(0, limit);
    }
    const tokens = nq.split(" ");
    const scored = [];
    for (let i = 0; i < staticSearchableLocations.length; i++) {
      const it = staticSearchableLocations[i];
      let allMatch = true;
      for (let t = 0; t < tokens.length; t++) {
        if (!it._search.includes(tokens[t])) {
          allMatch = false;
          break;
        }
      }
      if (!allMatch) continue;

      let score = 250.0;
      if (it._norm_prov === nq && it.kind === "il") score = 1000.0;
      else if (it._norm_dist === nq) score = 900.0;
      else if (it._norm_name === nq) score = 880.0;
      else if (it._norm_prov.startsWith(nq) && it.kind === "il") score = 750.0;
      else if (it._norm_dist.startsWith(nq)) score = 700.0;
      else if (it._norm_prov.startsWith(nq)) score = 500.0;

      score += Math.min(80.0, Math.log10(Math.max(it.population || 100, 100)) * 10.0);
      scored.push({ score, it });
    }
    scored.sort((a, b) => b.score - a.score);
    return scored.slice(0, limit).map((x) => x.it);
  }

  function findNearestLocationClient(lat, lon) {
    if (!staticAllLocations) return null;
    if (lat < 34.0 || lat > 43.5 || lon < 24.5 || lon > 46.0) return null;
    const toRad = Math.PI / 180.0;
    const p1 = lat * toRad;
    let bestLoc = null;
    let bestD = 1e9;
    for (let i = 0; i < staticAllLocations.length; i++) {
      const loc = staticAllLocations[i];
      const p2 = loc.lat * toRad;
      const dp = (loc.lat - lat) * toRad;
      const dl = (loc.lon - lon) * toRad;
      const a = Math.sin(dp / 2) ** 2 + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) ** 2;
      let dKm = 2.0 * 6371.0 * Math.asin(Math.sqrt(a));
      if (loc.kind === "il" && loc.is_metropolitan) dKm += 2.5;
      if (dKm < bestD) {
        bestD = dKm;
        bestLoc = loc;
      }
    }
    return bestLoc ? { id: bestLoc.id, display_name: bestLoc.display_name, distance_km: Math.round(bestD * 10) / 10 } : null;
  }

  function alignForecastToViewerClock(data) {
    if (!data || !Array.isArray(data.hourly) || data.hourly.length === 0) return data;
    const nowFloorMs = Math.floor(Date.now() / 3600000) * 3600000;

    let hStart = 0;
    while (
      hStart + 1 < data.hourly.length &&
      data.hourly.length - hStart > 14 &&
      data.hourly[hStart].time &&
      Date.parse(data.hourly[hStart].time) < nowFloorMs
    ) {
      hStart++;
    }

    if (hStart === 0) return data;

    const alignedHourly = data.hourly.slice(hStart).map((h, idx) =>
      idx === 0 ? { ...h, time_label: "Şimdi" } : h
    );
    const activeHour = alignedHourly[0];
    const alignedCurrent = {
      ...data.current,
      temp: activeHour.temp,
      feels_like: activeHour.feels_like !== undefined ? activeHour.feels_like : data.current.feels_like,
      condition: activeHour.condition,
      condition_tr: activeHour.condition_tr,
      is_day: activeHour.is_day,
      precip_prob: activeHour.precip_prob,
      wind_kmh: activeHour.wind_kmh,
      wind_dir: activeHour.wind_dir || data.current.wind_dir,
    };

    let alignedDaily = data.daily;
    if (Array.isArray(data.daily) && data.daily.length > 0) {
      const today = data.daily[0];
      if (Array.isArray(today.slots) && today.slots.length > 0 && today.slots[0].time) {
        let sStart = 0;
        while (
          sStart + 1 < today.slots.length &&
          today.slots[sStart].time &&
          Date.parse(today.slots[sStart].time) < nowFloorMs
        ) {
          sStart++;
        }
        const newSlots = today.slots.slice(sStart).map((s, idx) => ({
          ...s,
          is_now: idx === 0,
          time_label: idx === 0 ? "Şimdi" : s.time_label,
        }));
        if (newSlots[0] && newSlots[0].humidity !== undefined) {
          alignedCurrent.humidity = newSlots[0].humidity;
        }
        alignedDaily = [{ ...today, slots: newSlots }, ...data.daily.slice(1)];
      }
    }

    return {
      ...data,
      current: alignedCurrent,
      hourly: alignedHourly,
      daily: alignedDaily,
    };
  }

  function getRecents() {
    try {
      const raw = JSON.parse(localStorage.getItem(STORAGE_RECENTS) || "[]");
      if (Array.isArray(raw) && raw.length > 0) return raw;
    } catch (_) {}
    return DEFAULT_CHIPS.slice();
  }

  function saveRecent(id, label) {
    const list = getRecents().filter((x) => x.id !== id);
    list.unshift({ id, label });
    const trimmed = list.slice(0, 6);
    localStorage.setItem(STORAGE_RECENTS, JSON.stringify(trimmed));
    localStorage.setItem(STORAGE_LAST_ID, id);
    renderChips();
  }

  function renderChips() {
    const chips = getRecents();
    quickChipsEl.innerHTML = "";
    chips.forEach((c) => {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "chip" + (c.id === currentLocId ? " active" : "");
      btn.textContent = c.label;
      btn.addEventListener("click", () => loadForecast(c.id));
      quickChipsEl.appendChild(btn);
    });
  }

  function formatShortDate(isoDate) {
    const parts = isoDate.split("-");
    if (parts.length !== 3) return "";
    const m = parseInt(parts[1], 10) - 1;
    const d = parseInt(parts[2], 10);
    return `${d} ${MONTHS_TR[m] || ""}`;
  }

  function openDayDetailModal(dayIndex) {
    if (!currentForecastData || !currentForecastData.daily) return;
    const days = currentForecastData.daily;
    const d = days[dayIndex];
    if (!d) return;

    const modal = document.getElementById("day-modal");
    const loc = currentForecastData.location;
    document.getElementById("day-modal-loc").textContent = `${loc.display_name} • Rakım ${loc.elevation_m} m`;
    document.getElementById("day-modal-title").textContent = d.full_date_tr || `${d.day_label} (${formatShortDate(d.date)})`;

    // 10-Day Switcher Tabs
    const tabsEl = document.getElementById("day-tabs");
    tabsEl.innerHTML = "";
    days.forEach((dayItem, idx) => {
      const tbtn = document.createElement("button");
      tbtn.type = "button";
      tbtn.className = "day-tab" + (idx === dayIndex ? " active" : "");
      const shortDay = idx === 0 ? "Bugün" : idx === 1 ? "Yarın" : dayItem.day_label.slice(0, 3);
      tbtn.textContent = `${shortDay} • ${formatShortDate(dayItem.date)}`;
      tbtn.addEventListener("click", () => openDayDetailModal(idx));
      tabsEl.appendChild(tbtn);
    });

    // Day Hero Summary
    document.getElementById("dm-icon").innerHTML = getWeatherSvg(d.condition, true);
    document.getElementById("dm-max").textContent = `${d.temp_max}°`;
    document.getElementById("dm-min").textContent = `${d.temp_min}°`;
    document.getElementById("dm-cond").textContent = d.condition_tr;
    const fMax = d.feels_max !== undefined ? d.feels_max : d.temp_max;
    const fMin = d.feels_min !== undefined ? d.feels_min : d.temp_min;
    document.getElementById("dm-feels").textContent = `Hissedilen en yüksek ${fMax}° • en düşük ${fMin}°`;
    document.getElementById("dm-summary").textContent =
      d.summary || `Gün boyunca ${d.condition_tr.toLowerCase()}, sıcaklık ${d.temp_min}° ile ${d.temp_max}° arasında.`;

    // Day Hourly / 3-Hourly Slots (on Today, start directly from 'Şimdi' with no past hours)
    const rawSlots = d.slots || [];
    const nowIdx = dayIndex === 0 ? rawSlots.findIndex((s) => s.is_now || s.time_label === "Şimdi") : -1;
    const slots = dayIndex === 0 && nowIdx > 0 ? rawSlots.slice(nowIdx) : rawSlots;
    const slotsSection = document.getElementById("dm-slots").parentElement;
    const slotsStrip = document.getElementById("dm-slots");
    const stepNote = dayIndex === 0 || slots.length > 8 ? "Saatlik Akış" : "3 Saatlik Akış";
    document.getElementById("dm-slots-title").textContent = `Gün İçi ${stepNote}`;
    slotsStrip.innerHTML = "";
    if (slots.length === 0) {
      slotsSection.classList.add("hidden");
    } else {
      slotsSection.classList.remove("hidden");
      slots.forEach((s) => {
        const el = document.createElement("div");
        el.className = "hour-item" + (s.is_now ? " now" : "");
        const probTxt = PRECIP_CONDITIONS.has(s.condition) && s.precip_prob > 0 ? `%${s.precip_prob}` : "";
        el.innerHTML = `
          <span class="hour-time">${s.time_label}</span>
          <div class="hour-icon">${getWeatherSvg(s.condition, s.is_day)}</div>
          <span class="hour-prob">${probTxt}</span>
          <span class="hour-temp">${s.temp}°</span>
          <span class="hour-wind">${s.wind_kmh} km/s</span>
        `;
        slotsStrip.appendChild(el);
      });
    }

    // 4 Daily Metrics
    const isWetIcon = PRECIP_CONDITIONS.has(d.condition);
    document.getElementById("dm-precip").textContent =
      isWetIcon || d.precip_mm >= 0.2 ? `%${d.precip_prob} ihtimal` : "Yağış beklenmiyor";
    document.getElementById("dm-precip-sub").textContent =
      d.precip_mm >= 0.1 ? `Toplam beklenen ~${d.precip_mm} mm` : "Önemli bir yağış birikimi yok";

    document.getElementById("dm-wind").textContent = `${d.wind_kmh} km/sa ${d.wind_dir || ""}`.trim();
    document.getElementById("dm-wind-sub").textContent =
      d.wind_gust_kmh && d.wind_gust_kmh > d.wind_kmh + 5
        ? `Rüzgar hamlesi en çok ${d.wind_gust_kmh} km/sa`
        : "Günün en yüksek rüzgar hızı";

    document.getElementById("dm-hum").textContent = `%${d.humidity}`;
    document.getElementById("dm-hum-sub").textContent = d.pressure_hpa
      ? `Ortalama basınç ${d.pressure_hpa} hPa`
      : "Günlük ortalama bağıl nem";

    document.getElementById("dm-sun").textContent = d.sunrise || currentForecastData.current.sunrise;
    document.getElementById("dm-sun-sub").textContent = `Gün batımı ${d.sunset || currentForecastData.current.sunset}`;

    modal.classList.remove("hidden");
    const activeTab = tabsEl.querySelector(".day-tab.active");
    if (activeTab) activeTab.scrollIntoView({ behavior: "smooth", inline: "center", block: "nearest" });
    slotsStrip.scrollLeft = 0;
  }

  function renderForecast(data) {
    currentForecastData = data;
    syncBanner.classList.add("hidden");
    weatherMain.classList.remove("hidden");

    const loc = data.location;
    const cur = data.current;
    currentLocId = loc.id;
    saveRecent(loc.id, loc.display_name);

    applySkyTheme(cur.condition, cur.is_day);

    document.getElementById("loc-meta").textContent = `${loc.subtitle} • Rakım ${loc.elevation_m} m`;
    document.getElementById("loc-title").textContent = loc.display_name;
    document.getElementById("hero-icon").innerHTML = getWeatherSvg(cur.condition, cur.is_day);
    document.getElementById("hero-temp").textContent = `${cur.temp}°`;
    document.getElementById("hero-condition").textContent = cur.condition_tr;
    document.getElementById("hero-hl").innerHTML =
      `Hissedilen ${cur.feels_like}° &nbsp;•&nbsp; Y: ${cur.temp_max}° &nbsp; D: ${cur.temp_min}°`;
    document.getElementById("hero-summary").textContent = cur.summary;

    // Hourly Strip (first 26 slots)
    const hourlyStrip = document.getElementById("hourly-strip");
    hourlyStrip.innerHTML = "";
    (data.hourly || []).slice(0, 26).forEach((h, idx) => {
      const el = document.createElement("div");
      el.className = "hour-item" + (idx === 0 ? " now" : "");
      const probTxt = PRECIP_CONDITIONS.has(h.condition) && h.precip_prob > 0 ? `%${h.precip_prob}` : "";
      el.innerHTML = `
        <span class="hour-time">${h.time_label}</span>
        <div class="hour-icon">${getWeatherSvg(h.condition, h.is_day)}</div>
        <span class="hour-prob">${probTxt}</span>
        <span class="hour-temp">${h.temp}°</span>
      `;
      hourlyStrip.appendChild(el);
    });

    // 10-Day Forecast List
    const dailyList = document.getElementById("daily-list");
    dailyList.innerHTML = "";
    const days = data.daily || [];
    const globalMin = Math.min(...days.map((d) => d.temp_min));
    const globalMax = Math.max(...days.map((d) => d.temp_max));
    const span = Math.max(globalMax - globalMin, 1);

    days.forEach((d, dIdx) => {
      const leftPct = Math.max(0, Math.min(92, ((d.temp_min - globalMin) / span) * 100));
      const widthPct = Math.max(8, Math.min(100 - leftPct, ((d.temp_max - d.temp_min) / span) * 100));
      const probTxt = PRECIP_CONDITIONS.has(d.condition) && d.precip_prob > 0 ? `%${d.precip_prob}` : "";

      const row = document.createElement("div");
      row.className = "day-row";
      row.setAttribute("role", "button");
      row.setAttribute("tabindex", "0");
      row.setAttribute("aria-label", `${d.day_label} detaylarını gör`);
      row.innerHTML = `
        <div class="day-name">
          ${d.day_label}
          <span class="day-date">${formatShortDate(d.date)}</span>
        </div>
        <div class="day-icon-wrap">
          <div class="day-icon">${getWeatherSvg(d.condition, true)}</div>
          <span class="day-prob">${probTxt}</span>
        </div>
        <div class="day-min">${d.temp_min}°</div>
        <div class="temp-bar-track">
          <div class="temp-bar-fill" style="left:${leftPct.toFixed(1)}%;width:${widthPct.toFixed(1)}%"></div>
        </div>
        <div class="day-max">${d.temp_max}°</div>
        <svg class="day-chevron" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" aria-hidden="true">
          <polyline points="9 18 15 12 9 6"></polyline>
        </svg>
      `;
      row.addEventListener("click", () => openDayDetailModal(dIdx));
      row.addEventListener("keydown", (ev) => {
        if (ev.key === "Enter" || ev.key === " ") {
          ev.preventDefault();
          openDayDetailModal(dIdx);
        }
      });
      dailyList.appendChild(row);
    });

    // 4 Essential Metrics
    document.getElementById("m-precip").textContent = `%${cur.precip_prob}`;
    const todayTotalMm = days[0] ? days[0].precip_mm : 0;
    document.getElementById("m-precip-sub").textContent =
      todayTotalMm >= 0.2 ? `Bugün toplam ~${todayTotalMm} mm` : "Bugün önemli yağış yok";

    document.getElementById("m-wind").textContent = `${cur.wind_kmh} km/sa`;
    document.getElementById("m-wind-sub").textContent =
      cur.wind_gust_kmh > cur.wind_kmh + 6
        ? `Yön: ${cur.wind_dir} • Hamle ${cur.wind_gust_kmh} km/sa`
        : `Yön: ${cur.wind_dir}`;

    document.getElementById("m-humidity").textContent = `%${cur.humidity}`;
    document.getElementById("m-humidity-sub").textContent = `Basınç ${cur.pressure_hpa} hPa`;

    document.getElementById("m-sun").textContent = cur.sunrise;
    document.getElementById("m-sun-sub").textContent = `Gün batımı ${cur.sunset}`;

    // Footer update info
    const updDt = new Date(data.updated_at);
    const hhmm = !isNaN(updDt)
      ? updDt.toLocaleTimeString("tr-TR", { hour: "2-digit", minute: "2-digit" })
      : "";
    const MODEL_NICE = { ICONEU: "ICON-EU", ECMWF: "ECMWF IFS", AIFS: "ECMWF AIFS", GFS: "GFS" };
    const modelsLabel = (data.models || []).map((m) => MODEL_NICE[m] || m).join(", ");
    document.getElementById("footer-info").textContent =
      `${modelsLabel} modelleri ve canlı yer istasyonları ile harmanlandı${hhmm ? " • Son güncelleme " + hhmm : ""}`;
  }

  async function pollUntilReady() {
    if (isStaticMode) return;
    if (syncPollTimer) clearTimeout(syncPollTimer);
    try {
      const r = await fetch("./api/health");
      const h = await r.json();
      if (h.status_message) {
        syncMessage.textContent = h.status_message;
      }
      if (h.ready) {
        loadForecast(currentLocId);
        return;
      }
    } catch (_) {}
    syncPollTimer = setTimeout(pollUntilReady, 2500);
  }

  async function loadForecast(locId, opts = {}) {
    const safeId = encodeURIComponent(locId);
    try {
      let r;
      if (isStaticMode) {
        r = await fetch(`./data/forecasts/${safeId}.json`, { cache: "no-cache" });
      } else {
        r = await fetch(`./api/forecast/${safeId}`, { cache: "no-store" });
        if (r.status === 404) {
          // Automatic fallback if hosted on a static server without data-mode="static"
          const staticRes = await fetch(`./data/forecasts/${safeId}.json`, { cache: "no-cache" });
          if (staticRes.ok) {
            isStaticMode = true;
            r = staticRes;
          }
        }
      }

      if (!isStaticMode && r.status === 503) {
        const err = await r.json();
        weatherMain.classList.add("hidden");
        syncBanner.classList.remove("hidden");
        if (err.detail && err.detail.status) {
          syncMessage.textContent = err.detail.status;
        }
        pollUntilReady();
        return;
      }
      if (!r.ok) throw new Error("Veri alınamadı");
      const rawData = await r.json();
      lastFetchEpochMs = Date.now();
      const aligned = alignForecastToViewerClock(rawData);
      renderForecast(aligned);

      if (isStaticMode && !staticAllLocations) {
        ensureStaticLocationsLoaded().catch(() => {});
      }
    } catch (e) {
      if (!opts.silent) console.error(e);
    }
  }

  // Live Search Autocomplete
  async function performSearch(q) {
    try {
      let items;
      if (isStaticMode) {
        await ensureStaticLocationsLoaded();
        items = searchLocationsClient(q, 15);
      } else {
        const r = await fetch(`./api/locations?q=${encodeURIComponent(q)}&limit=15`);
        items = await r.json();
      }
      searchDropdown.innerHTML = "";
      if (!items.length) {
        searchDropdown.innerHTML = `<div class="search-empty">Sonuç bulunamadı</div>`;
      } else {
        items.forEach((it) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "search-item";
          btn.innerHTML = `
            <div>
              <div class="search-item-main">${it.display_name}</div>
              <div class="search-item-sub">${it.subtitle}</div>
            </div>
            <span class="search-item-elev">${it.elevation_m} m</span>
          `;
          btn.addEventListener("click", () => {
            searchDropdown.classList.add("hidden");
            searchInput.value = "";
            searchClear.classList.add("hidden");
            loadForecast(it.id);
          });
          searchDropdown.appendChild(btn);
        });
      }
      searchDropdown.classList.remove("hidden");
    } catch (e) {
      console.error(e);
    }
  }

  searchInput.addEventListener("focus", () => {
    performSearch(searchInput.value.trim());
  });

  searchInput.addEventListener("input", () => {
    const val = searchInput.value.trim();
    searchClear.classList.toggle("hidden", val.length === 0);
    clearTimeout(searchDebounce);
    searchDebounce = setTimeout(() => performSearch(val), 120);
  });

  searchClear.addEventListener("click", () => {
    searchInput.value = "";
    searchClear.classList.add("hidden");
    searchInput.focus();
    performSearch("");
  });

  document.addEventListener("click", (ev) => {
    if (!document.getElementById("search-wrap").contains(ev.target)) {
      searchDropdown.classList.add("hidden");
    }
  });

  // GPS Nearest District
  btnGps.addEventListener("click", () => {
    if (!navigator.geolocation) {
      alert("Tarayıcınız konum özelliğini desteklemiyor.");
      return;
    }
    btnGps.disabled = true;
    navigator.geolocation.getCurrentPosition(
      async (pos) => {
        btnGps.disabled = false;
        try {
          const { latitude, longitude } = pos.coords;
          let nearest = null;
          if (isStaticMode) {
            await ensureStaticLocationsLoaded();
            nearest = findNearestLocationClient(latitude, longitude);
          } else {
            const r = await fetch(`./api/nearest?lat=${latitude}&lon=${longitude}`);
            if (r.ok) nearest = await r.json();
          }
          if (!nearest) {
            alert("Türkiye sınırları içinde eşleşen bir konum bulunamadı.");
            return;
          }
          loadForecast(nearest.id);
        } catch (_) {
          alert("Konum bilgisi çözümlenemedi.");
        }
      },
      () => {
        btnGps.disabled = false;
        alert("Konum izni verilmedi veya konum alınamadı.");
      },
      { enableHighAccuracy: false, timeout: 10000 }
    );
  });

  // 81 Provinces & 973 Districts Modal Picker
  function normTr(s) {
    return (s || "")
      .replace(/İ/g, "i")
      .replace(/I/g, "i")
      .replace(/ı/g, "i")
      .toLowerCase()
      .normalize("NFKD")
      .replace(/[\u0300-\u036f]/g, "");
  }

  function renderPickerList() {
    if (!provincesTree) return;
    const q = normTr(pickerFilter.value.trim());
    pickerList.innerHTML = "";

    if (!activeProvinceInPicker) {
      pickerTitle.textContent = "İl Seçin (81 İl)";
      pickerBack.classList.add("hidden");
      provincesTree
        .filter((p) => !q || normTr(p.name).includes(q) || String(p.plate).padStart(2, "0").includes(q))
        .forEach((p) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "picker-btn";
          btn.innerHTML = `
            <span><strong>${String(p.plate).padStart(2, "0")}</strong> &nbsp;${p.name}</span>
            <span class="picker-badge">${p.districts.length} ilçe</span>
          `;
          btn.addEventListener("click", () => {
            activeProvinceInPicker = p;
            pickerFilter.value = "";
            renderPickerList();
          });
          pickerList.appendChild(btn);
        });
    } else {
      const p = activeProvinceInPicker;
      pickerTitle.textContent = `${p.name} İlçeleri`;
      pickerBack.classList.remove("hidden");

      // Province Center option at top
      if (!q || normTr("il merkezi").includes(q) || normTr(p.name).includes(q)) {
        const centerBtn = document.createElement("button");
        centerBtn.type = "button";
        centerBtn.className = "picker-btn";
        centerBtn.innerHTML = `
          <span><strong>${p.name} (İl Merkezi)</strong></span>
          <span class="picker-badge">${p.elevation_m} m</span>
        `;
        centerBtn.addEventListener("click", () => {
          pickerModal.classList.add("hidden");
          loadForecast(p.id);
        });
        pickerList.appendChild(centerBtn);
      }

      p.districts
        .filter((d) => !q || normTr(d.name).includes(q))
        .forEach((d) => {
          const btn = document.createElement("button");
          btn.type = "button";
          btn.className = "picker-btn";
          btn.innerHTML = `
            <span>${d.name}</span>
            <span class="picker-badge">${d.elevation_m} m</span>
          `;
          btn.addEventListener("click", () => {
            pickerModal.classList.add("hidden");
            loadForecast(d.id);
          });
          pickerList.appendChild(btn);
        });
    }
  }

  btnBrowse.addEventListener("click", async () => {
    activeProvinceInPicker = null;
    pickerFilter.value = "";
    pickerModal.classList.remove("hidden");
    if (!provincesTree) {
      pickerList.innerHTML = `<div class="search-empty">Yükleniyor...</div>`;
      if (isStaticMode) {
        await ensureStaticLocationsLoaded();
      } else {
        const r = await fetch("./api/provinces");
        provincesTree = await r.json();
      }
    }
    renderPickerList();
    pickerFilter.focus();
  });

  pickerBack.addEventListener("click", () => {
    activeProvinceInPicker = null;
    pickerFilter.value = "";
    renderPickerList();
  });

  pickerClose.addEventListener("click", () => {
    pickerModal.classList.add("hidden");
  });

  pickerModal.addEventListener("click", (ev) => {
    if (ev.target === pickerModal) pickerModal.classList.add("hidden");
  });

  pickerFilter.addEventListener("input", renderPickerList);

  // Day Detail Modal Events
  const dayModal = document.getElementById("day-modal");
  const dayModalClose = document.getElementById("day-modal-close");
  if (dayModalClose) {
    dayModalClose.addEventListener("click", () => dayModal.classList.add("hidden"));
  }
  if (dayModal) {
    dayModal.addEventListener("click", (ev) => {
      if (ev.target === dayModal) dayModal.classList.add("hidden");
    });
  }
  document.addEventListener("keydown", (ev) => {
    if (ev.key === "Escape") {
      if (dayModal && !dayModal.classList.contains("hidden")) dayModal.classList.add("hidden");
      if (!pickerModal.classList.contains("hidden")) pickerModal.classList.add("hidden");
    }
  });

  // Register Service Worker for PWA installability
  if ("serviceWorker" in navigator) {
    window.addEventListener("load", () => {
      navigator.serviceWorker.register("./sw.js").catch(() => {});
    });
  }

  // Keep open tabs & installed PWAs fresh automatically
  function maybeAutoRefresh() {
    if (document.hidden) return;
    if (dayModal && !dayModal.classList.contains("hidden")) return;
    if (Date.now() - lastFetchEpochMs >= 12 * 60 * 1000) {
      loadForecast(currentLocId, { silent: true });
    }
  }
  document.addEventListener("visibilitychange", maybeAutoRefresh);
  setInterval(maybeAutoRefresh, 5 * 60 * 1000);

  // Boot
  renderChips();
  loadForecast(currentLocId);
})();
