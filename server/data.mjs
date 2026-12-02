// Loads the two project datasets at run time, with the same per-request
// results the Python dashboard computed from them: VADER-scored reviews and
// the booking aggregates behind /api/overview.

import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { parseCsv } from "./csv.mjs";

const HERE = path.dirname(fileURLToPath(import.meta.url));
const DATA_DIR = path.join(HERE, "data");
const STATIC_DIR = path.join(HERE, "static");

/** @returns {{ reviews: string, sentiment_score: number, sentiment: string }[]} */
export function getReviews() {
  const { header, rows } = parseCsv(readFileSync(path.join(DATA_DIR, "reviews-scored.csv"), "utf8"));
  const column = (name) => header.indexOf(name);
  const text = column("reviews");
  const score = column("sentiment_score");
  const label = column("sentiment");
  return rows.map((row) => ({
    reviews: row[text] ?? "",
    sentiment_score: Number(row[score]),
    sentiment: row[label],
  }));
}

/**
 * @typedef {Object} Booking
 * @property {number} num_passengers
 * @property {string} sales_channel
 * @property {string} trip_type
 * @property {number} purchase_lead
 * @property {number} length_of_stay
 * @property {number} flight_hour
 * @property {string} flight_day
 * @property {string} route
 * @property {string} booking_origin
 * @property {number} wants_extra_baggage
 * @property {number} wants_preferred_seat
 * @property {number} wants_in_flight_meals
 * @property {number} flight_duration
 * @property {number} booking_complete
 */

/** @returns {Booking[]} */
export function getBookings() {
  const text = readFileSync(path.join(DATA_DIR, "customer_booking.csv"), "latin1");
  const { header, rows } = parseCsv(text);
  const column = new Map(header.map((name, index) => [name, index]));
  const numeric = new Set([
    "num_passengers",
    "purchase_lead",
    "length_of_stay",
    "flight_hour",
    "wants_extra_baggage",
    "wants_preferred_seat",
    "wants_in_flight_meals",
    "flight_duration",
    "booking_complete",
  ]);
  return rows.map((row) => {
    /** @type {Record<string, string|number>} */
    const record = {};
    for (const [name, index] of column) {
      record[name] = numeric.has(name) ? Number(row[index]) : row[index];
    }
    return /** @type {Booking} */ (/** @type {unknown} */ (record));
  });
}

export { STATIC_DIR };
