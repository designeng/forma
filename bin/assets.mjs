/**
 * Preload local files referenced by a Forma-Pipe script into a WASM session (which has no
 * filesystem access): meshes from `load("...")`, material maps from `mat(tex=/normal_tex=/rough_tex=)`,
 * and HDRI paths from `env(hdri=/path=)`. Missing files are skipped so Forma reports them itself.
 */

import { readFile } from "node:fs/promises";

const PATTERNS = [
  /\b(?:load|import)\s*\(\s*(?:(?:path|file)\s*=\s*)?["']([^"']+)["']/g,
  /\b(?:tex|normal_tex|rough_tex|hdri)\s*=\s*["']([^"']+)["']/g,
  /\benv\s*\([^)]*\bpath\s*=\s*["']([^"']+)["']/g,
];

export async function preloadLocalAssets(session, code) {
  const seen = new Set();
  for (const re of PATTERNS) {
    for (const m of code.matchAll(re)) {
      const key = m[1].trim();
      if (!key || seen.has(key)) continue;
      seen.add(key);
      try {
        const bytes = await readFile(key);
        session.insertAsset(key, bytes);
      } catch {
        // Let Forma's own load()/mat()/env() report missing or invalid files cleanly.
      }
    }
  }
}
