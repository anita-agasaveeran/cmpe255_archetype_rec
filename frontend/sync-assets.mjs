// Copy the team's docs and Part C's figures into public/ so the built site can serve them.
// Run from frontend/: node sync-assets.mjs
import { cp, mkdir, readdir } from "node:fs/promises";
import { existsSync } from "node:fs";
import { join } from "node:path";

const repo = join(import.meta.dirname, "..");
const jobs = [
  { from: join(repo, "docs"), to: join(import.meta.dirname, "public", "docs") },
  { from: join(repo, "results", "part_c"), to: join(import.meta.dirname, "public", "results") },
];

for (const { from, to } of jobs) {
  if (!existsSync(from)) {
    console.log(`skip  ${from} (not present yet)`);
    continue;
  }
  await mkdir(to, { recursive: true });
  await cp(from, to, { recursive: true });
  console.log(`copied ${from} -> ${to} (${(await readdir(to)).length} entries)`);
}
