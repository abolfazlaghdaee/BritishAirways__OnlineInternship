// The dashboard server: the same surface as the original FastAPI app, reading
// its port and configuration from the service declaration.

import { createServer } from "node:http";
import { readFileSync, statSync, existsSync } from "node:fs";
import path from "node:path";
import service from "./service.mjs";
import { STATIC_DIR, getReviews, getBookings } from "./data.mjs";
import { featureVector, predictPositiveProbability, FEATURES } from "./model.mjs";

const WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];

/** Python's round(): half to even. */
function round(value, digits = 0) {
  const factor = 10 ** digits;
  const scaled = value * factor;
  const floor = Math.floor(scaled);
  const diff = scaled - floor;
  let rounded;
  if (Math.abs(diff - 0.5) < Number.EPSILON * Math.max(1, Math.abs(scaled))) {
    rounded = floor % 2 === 0 ? floor : floor + 1;
  } else {
    rounded = Math.round(scaled);
  }
  return rounded / factor;
}

/** @type {ReturnType<typeof getReviews> | null} */
let reviewsCache = null;
function reviews() {
  if (reviewsCache === null) reviewsCache = getReviews();
  return reviewsCache;
}

/** @type {ReturnType<typeof getBookings> | null} */
let bookingsCache = null;
function bookings() {
  if (bookingsCache === null) bookingsCache = getBookings();
  return bookingsCache;
}

function groupedConversion(rows, column, limit = 12) {
  const groups = new Map();
  for (const row of rows) {
    const label = String(row[column]);
    const group = groups.get(label);
    if (group === undefined) {
      groups.set(label, { size: 1, sum: row.booking_complete });
    } else {
      group.size += 1;
      group.sum += row.booking_complete;
    }
  }
  return [...groups.entries()]
    .sort((a, b) => b[1].size - a[1].size)
    .slice(0, limit)
    .map(([label, group]) => ({
      label,
      count: group.size,
      rate: round((group.sum / group.size) * 100, 1),
    }));
}

/** @type {ReturnType<typeof buildOverview> | null} */
let overviewCache = null;
function buildOverview() {
  const reviewRows = reviews();
  const bookingRows = bookings();
  const sentimentCounts = { Positive: 0, Neutral: 0, Negative: 0 };
  for (const row of reviewRows) {
    if (row.sentiment in sentimentCounts) sentimentCounts[row.sentiment] += 1;
  }
  const totalReviews = reviewRows.length;
  const byScoreDesc = reviewRows
    .map((row, index) => ({ row, index }))
    .sort((a, b) => b.row.sentiment_score - a.row.sentiment_score || a.index - b.index);
  const overallRate = (bookingRows.reduce((sum, row) => sum + row.booking_complete, 0) / bookingRows.length) * 100;

  const durations = bookingRows.map((row) => row.flight_duration).sort((a, b) => a - b);
  const mid = durations.length / 2;
  const medianDuration = durations.length % 2 === 0 ? (durations[mid - 1] + durations[mid]) / 2 : durations[Math.floor(mid)];

  const featureRates = {};
  for (const feature of ["wants_extra_baggage", "wants_preferred_seat", "wants_in_flight_meals"]) {
    const groups = new Map();
    for (const row of bookingRows) {
      const value = row[feature];
      const group = groups.get(value);
      if (group === undefined) {
        groups.set(value, { size: 1, sum: row.booking_complete });
      } else {
        group.size += 1;
        group.sum += row.booking_complete;
      }
    }
    featureRates[feature] = [...groups.keys()]
      .sort((a, b) => a - b)
      .map((value) => ({
        label: Math.trunc(value) ? "Yes" : "No",
        rate: round((groups.get(value).sum / groups.get(value).size) * 100, 1),
      }));
  }

  const origins = new Set(bookingRows.map((row) => row.booking_origin));

  return {
    reviews: {
      total: totalReviews,
      sentiment: sentimentCounts,
      sentiment_percent: Object.fromEntries(
        Object.entries(sentimentCounts).map(([label, count]) => [
          label,
          totalReviews ? round((count / totalReviews) * 100, 1) : 0,
        ]),
      ),
      featured: byScoreDesc.slice(0, 3).map(({ row }) => row.reviews),
      critical: byScoreDesc.slice(-3).reverse().map(({ row }) => row.reviews),
    },
    bookings: {
      total: bookingRows.length,
      completed: bookingRows.reduce((sum, row) => sum + row.booking_complete, 0),
      conversion_rate: round(overallRate, 1),
      non_conversion_rate: round(100 - overallRate, 1),
      channel: groupedConversion(bookingRows, "sales_channel", 5),
      flight_day: groupedConversion(bookingRows, "flight_day", 7),
      origin: groupedConversion(bookingRows, "booking_origin", 8),
      feature_rates: featureRates,
    },
    options: {
      routes: groupedConversion(bookingRows, "route", 30).map((entry) => entry.label),
      origins: [...origins].filter((origin) => origin !== undefined).sort().map(String),
      flight_days: WEEKDAYS,
      flight_duration: round(medianDuration, 1),
    },
  };
}

function overview() {
  if (overviewCache === null) overviewCache = buildOverview();
  return overviewCache;
}

function queryReviews(url) {
  const params = url.searchParams;
  const search = params.get("search") ?? "";
  if (search.length > 200) return { error: "search must be at most 200 characters" };
  const sentiment = params.get("sentiment") ?? "All";
  if (!["All", "Positive", "Neutral", "Negative"].includes(sentiment)) {
    return { error: "sentiment must be All, Positive, Neutral or Negative" };
  }
  const page = params.get("page") === null ? 1 : Number(params.get("page"));
  if (!Number.isInteger(page) || page < 1) return { error: "page must be a whole number of 1 or more" };
  const pageSize = params.get("page_size") === null ? 8 : Number(params.get("page_size"));
  if (!Number.isInteger(pageSize) || pageSize < 1 || pageSize > 24) {
    return { error: "page_size must be a whole number between 1 and 24" };
  }

  let frame = reviews();
  if (sentiment !== "All") frame = frame.filter((row) => row.sentiment === sentiment);
  const needle = search.trim().toLowerCase();
  if (needle) frame = frame.filter((row) => row.reviews.toLowerCase().includes(needle));

  const start = (page - 1) * pageSize;
  const records = frame.slice(start, start + pageSize);
  return {
    body: {
      total: frame.length,
      page,
      page_size: pageSize,
      items: records.map((row) => ({
        text: row.reviews,
        sentiment: row.sentiment,
        score: round(row.sentiment_score, 3),
      })),
    },
  };
}

const INT_FIELDS = /** @type {const} */ ([
  ["num_passengers", 1, 9],
  ["purchase_lead", 0, 1000],
  ["length_of_stay", 0, 800],
  ["flight_hour", 0, 23],
  ["wants_extra_baggage", 0, 1],
  ["wants_preferred_seat", 0, 1],
  ["wants_in_flight_meals", 0, 1],
]);
const ENUM_FIELDS = /** @type {const} */ ([
  ["sales_channel", ["Internet", "Mobile"]],
  ["trip_type", ["RoundTrip", "OneWay", "CircleTrip"]],
  ["flight_day", WEEKDAYS],
]);

/**
 * Validates a prediction request the way the original pydantic model did.
 * @param {unknown} body
 * @returns {{ error: string } | { booking: Record<string, number|string> }}
 */
function parseBooking(body) {
  if (typeof body !== "object" || body === null || Array.isArray(body)) {
    return { error: "body must be a JSON object" };
  }
  const raw = /** @type {{ [key: string]: unknown }} */ (body);
  /** @type {Record<string, number|string>} */
  const booking = {};
  for (const [field, low, high] of INT_FIELDS) {
    const value = raw[field];
    if (typeof value !== "number" || !Number.isInteger(value) || value < low || value > high) {
      return { error: `${field} must be a whole number between ${low} and ${high}` };
    }
    booking[field] = value;
  }
  for (const [field, allowed] of ENUM_FIELDS) {
    const value = raw[field];
    if (typeof value !== "string" || !allowed.includes(value)) {
      return { error: `${field} must be one of ${allowed.join(", ")}` };
    }
    booking[field] = value;
  }
  for (const [field, low, high] of /** @type {const} */ ([
    ["route", 2, 12],
    ["booking_origin", 2, 80],
  ])) {
    const value = raw[field];
    if (typeof value !== "string" || value.length < low || value.length > high) {
      return { error: `${field} must be a string of ${low} to ${high} characters` };
    }
    booking[field] = value;
  }
  const duration = raw.flight_duration;
  if (typeof duration !== "number" || !Number.isFinite(duration) || duration < 0 || duration > 24) {
    return { error: "flight_duration must be a number between 0 and 24" };
  }
  booking.flight_duration = duration;
  for (const feature of FEATURES) {
    if (!(feature in booking)) return { error: `${feature} is required` };
  }
  return { booking };
}

function predict(body) {
  const parsed = parseBooking(body);
  if ("error" in parsed) return { status: 422, body: { detail: [{ msg: parsed.error }] } };
  const probability = predictPositiveProbability(featureVector(parsed.booking));
  return {
    status: 200,
    body: {
      probability: round(probability * 100, 1),
      model: "Random Forest",
      training_rows: bookings().length,
      interpretation:
        probability >= 0.5
          ? "Higher likelihood in this sample"
          : "Lower likelihood in this sample",
    },
  };
}

const CONTENT_TYPES = {
  ".html": "text/html; charset=utf-8",
  ".css": "text/css; charset=utf-8",
  ".js": "text/javascript; charset=utf-8",
  ".mjs": "text/javascript; charset=utf-8",
  ".json": "application/json; charset=utf-8",
  ".svg": "image/svg+xml",
  ".png": "image/png",
  ".jpg": "image/jpeg",
  ".ico": "image/x-icon",
  ".txt": "text/plain; charset=utf-8",
  ".woff2": "font/woff2",
};

function sendJson(res, status, body) {
  const payload = JSON.stringify(body);
  res.writeHead(status, {
    "content-type": "application/json",
    "content-length": Buffer.byteLength(payload),
  });
  res.end(payload);
}

function notFound(res) {
  sendJson(res, 404, { detail: "Not Found" });
}

function sendFile(res, file) {
  const type = CONTENT_TYPES[path.extname(file).toLowerCase()] ?? "application/octet-stream";
  const payload = readFileSync(file);
  res.writeHead(200, { "content-type": type, "content-length": payload.length });
  res.end(payload);
}

/** @param {string} file */
function staticFile(file) {
  const resolved = path.join(STATIC_DIR, file);
  if (!resolved.startsWith(STATIC_DIR + path.sep) || !existsSync(resolved)) return null;
  try {
    if (!statSync(resolved).isFile()) return null;
  } catch {
    return null;
  }
  return resolved;
}

async function readJsonBody(req) {
  const chunks = [];
  for await (const chunk of req) chunks.push(/** @type {Buffer} */ (chunk));
  if (chunks.length === 0) return undefined;
  return JSON.parse(Buffer.concat(chunks).toString("utf8"));
}

const server = createServer(async (req, res) => {
  try {
    const url = new URL(/** @type {string} */ (req.url), "http://localhost");
    const route = `${req.method} ${url.pathname}`;
    if (req.method === "GET" && url.pathname === "/") {
      return sendFile(res, path.join(STATIC_DIR, "index.html"));
    }
    if (req.method === "GET" && url.pathname.startsWith("/static/")) {
      const file = staticFile(url.pathname.slice("/static/".length));
      if (file === null) return notFound(res);
      return sendFile(res, file);
    }
    if (route === "GET /api/health") return sendJson(res, 200, { status: "ok" });
    if (route === "GET /api/overview") return sendJson(res, 200, overview());
    if (route === "GET /api/reviews") {
      const result = queryReviews(url);
      if ("error" in result) return sendJson(res, 422, { detail: [{ msg: result.error }] });
      return sendJson(res, 200, result.body);
    }
    if (route === "POST /api/predict") {
      const body = await readJsonBody(req);
      const result = predict(body);
      return sendJson(res, result.status, result.body);
    }
    return notFound(res);
  } catch (error) {
    return sendJson(res, 500, { detail: `Internal Server Error: ${/** @type {Error} */ (error).message}` });
  }
});

const port = service.port();
server.listen(port, "0.0.0.0", () => {
  console.log(`dashboard listening on port ${port}`);
});
