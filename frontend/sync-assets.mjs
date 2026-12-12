// Copy the team's docs and Part C's figures into public/ so the built site can serve them.
// Run from frontend/: node sync-assets.mjs
//
// Part C writes one folder per analysis rather than a single flat folder. Only the
// full-dataset and final runs are published; the synthetic and dev folders are left
// out of the build. A folder that is not present is skipped, so the site still builds
// on a branch where Part C's work has not been merged in.
import { cp, mkdir } from "node:fs/promises";
import { existsSync } from "node:fs";
import { join } from "node:path";

const repo = join(import.meta.dirname, "..");
const publicDir = join(import.meta.dirname, "public");

const RESULT_DIRS = [
  "model_comparison/full",
  "training/full",
  "statistical_tests/full",
  "archetypes/full",
  "user_segments/full",
  "beyond_accuracy/full",
  "clustering/full",
  "dimensionality_reduction/full",
  "failure_cases/full_cross_model",
  "experimental/final",
  "tensorboard/screenshots",
];

const jobs = [
  { from: join(repo, "docs"), to: join(publicDir, "docs") },
  ...RESULT_DIRS.map((rel) => {
    const parts = rel.split("/");
    return {
      from: join(repo, "results", ...parts),
      to: join(publicDir, "results", ...parts),
    };
  }),
];

let copied = 0;
const missing = [];

for (const { from, to } of jobs) {
  if (!existsSync(from)) {
    missing.push(from.replace(repo + "/", "").replace(repo + "\\", ""));
    continue;
  }
  await mkdir(to, { recursive: true });
  await cp(from, to, { recursive: true });
  console.log(`copied  ${from.replace(repo + "/", "").replace(repo + "\\", "")}`);
  copied += 1;
}

console.log(`\n${copied} folder(s) copied, ${missing.length} not present.`);
if (missing.length > 0) {
  console.log("Not present (Part C's branch is probably not merged in yet):");
  for (const m of missing) console.log(`  ${m}`);
  console.log("The Metrics page hides figures it cannot load, so the build is still valid.");
}
