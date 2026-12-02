// Booking-likelihood scoring from the model artifacts exported by
// scripts/precompute.py: the OneHotEncoder categories of the fitted pipeline
// and every tree of the fitted Random Forest.

import { readFileSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const HERE = path.dirname(fileURLToPath(import.meta.url));

export const CATEGORICAL_FEATURES = [
  "sales_channel",
  "trip_type",
  "flight_day",
  "route",
  "booking_origin",
];
export const NUMERIC_FEATURES = [
  "num_passengers",
  "purchase_lead",
  "length_of_stay",
  "flight_hour",
  "wants_extra_baggage",
  "wants_preferred_seat",
  "wants_in_flight_meals",
  "flight_duration",
];
export const FEATURES = [...CATEGORICAL_FEATURES, ...NUMERIC_FEATURES];

/** @type {{ categories: string[][][], trees: { feature: number[], threshold: number[], left: number[], right: number[], positive: number[] }[] }} */
// @ts-ignore
const model = JSON.parse(readFileSync(path.join(HERE, "data", "booking-model.json"), "utf8"));

const categoryIndexes = model.categories.map((categories) => {
  const index = new Map();
  categories.forEach((value, position) => index.set(value, position));
  return index;
});

/**
 * Builds the feature vector the pipeline used: one one-hot block per
 * categorical feature (unknown values leave the block all zero, matching the
 * fitted encoder's handle_unknown="ignore"), then the numeric features.
 * @param {Record<string, number|string>} booking
 * @returns {number[]}
 */
export function featureVector(booking) {
  /** @type {number[]} */
  const vector = [];
  for (let c = 0; c < CATEGORICAL_FEATURES.length; c += 1) {
    const block = new Array(model.categories[c].length).fill(0);
    const position = categoryIndexes[c].get(booking[CATEGORICAL_FEATURES[c]]);
    if (position !== undefined) block[position] = 1;
    vector.push(...block);
  }
  for (const feature of NUMERIC_FEATURES) vector.push(Number(booking[feature]));
  return vector;
}

/**
 * Mean positive-class probability across the forest, exactly what
 * RandomForestClassifier.predict_proba reports for one row.
 * @param {number[]} vector
 * @returns {number}
 */
export function predictPositiveProbability(vector) {
  let sum = 0;
  for (const tree of model.trees) {
    let node = 0;
    while (tree.left[node] !== -1) {
      node = vector[tree.feature[node]] <= tree.threshold[node] ? tree.left[node] : tree.right[node];
    }
    sum += tree.positive[node];
  }
  return sum / model.trees.length;
}
