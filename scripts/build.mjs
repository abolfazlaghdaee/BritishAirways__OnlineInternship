// Builds the deployment output: the dashboard's JavaScript, the service
// declaration it imports, and every file the dashboard reads at run time.

import { cpSync, mkdirSync, rmSync, readdirSync, statSync } from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.dirname(path.dirname(fileURLToPath(import.meta.url)));
const DIST = path.join(ROOT, "dist");

rmSync(DIST, { recursive: true, force: true });
mkdirSync(path.join(DIST, "data"), { recursive: true });
mkdirSync(path.join(DIST, "static"), { recursive: true });

// The dashboard's code, including the service declaration it imports.
for (const name of readdirSync(path.join(ROOT, "server"))) {
  if (name.endsWith(".mjs")) {
    cpSync(path.join(ROOT, "server", name), path.join(DIST, name));
  }
}

// Files the dashboard reads while serving.
cpSync(path.join(ROOT, "server", "data"), path.join(DIST, "data"), { recursive: true });
cpSync(path.join(ROOT, "Task2", "data", "customer_booking.csv"), path.join(DIST, "data", "customer_booking.csv"));
const staticDir = path.join(ROOT, "app", "static");
for (const name of readdirSync(staticDir)) {
  if (statSync(path.join(staticDir, name)).isFile()) {
    cpSync(path.join(staticDir, name), path.join(DIST, "static", name));
  }
}

console.log("built dist/");
