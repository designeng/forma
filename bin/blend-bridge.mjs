/**
 * Node.js Blender CLI bridge: `.blend` export and Cycles photo renders from glTF 2.0 (`.glb`) bytes.
 * Used only by CLI/MCP entrypoints in `bin/`; never imported by edge/browser bundles in `lib/`.
 */

import { execFile } from "node:child_process";
import { mkdir, unlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { promisify } from "node:util";

const execFileAsync = promisify(execFile);
let seq = 0;

/** Convert `.glb` bytes into a `.blend` file using a local Blender executable. */
export async function writeBlendFromGlbBytes(glbBytes, outPath) {
  const absOut = resolve(outPath);
  await mkdir(dirname(absOut), { recursive: true });

  const tmpGlb = join(tmpdir(), `forma_blend_bridge_${process.pid}_${++seq}.glb`);
  await writeFile(tmpGlb, glbBytes);

  const py =
    `import bpy; bpy.ops.wm.read_factory_settings(use_empty=True); ` +
    `bpy.ops.import_scene.gltf(filepath=${JSON.stringify(tmpGlb)}); ` +
    `bpy.ops.wm.save_as_mainfile(filepath=${JSON.stringify(absOut)})`;

  const envBin = process.env.BLENDER_BIN?.trim();
  const candidates = envBin
    ? [envBin]
    : process.platform === "darwin"
      ? ["blender", "/Applications/Blender.app/Contents/MacOS/Blender"]
      : ["blender"];

  const timeoutMs = Math.min(
    600_000,
    Math.max(5_000, Number(process.env.BLENDER_TIMEOUT_SECS || 60) * 1000 || 60_000)
  );
  try {
    let lastErr = null;
    for (const bin of candidates) {
      try {
        await execFileAsync(bin, ["--background", "--factory-startup", "--python-expr", py], {
          timeout: timeoutMs,
        });
        return;
      } catch (err) {
        if (err && err.code === "ENOENT") {
          lastErr = err;
          continue;
        }
        if (err && err.killed) {
          throw new Error(`Blender .blend export timed out after ${Math.round(timeoutMs / 1000)}s (${bin})`);
        }
        const detail = (err?.stderr || err?.stdout || err?.message || String(err)).trim();
        throw new Error(`Blender .blend export failed (${bin}): ${detail}`);
      }
    }
    throw new Error(
      `Blender executable not found for .blend export (tried: ${candidates.join(", ")}; ` +
        `install Blender or set BLENDER_BIN=/path/to/blender)`
    );
  } finally {
    await unlink(tmpGlb).catch(() => {});
  }
}

/**
 * Path-trace a photoreal still of a staged scene `.glb` (cameras/lights/world in
 * `extras.forma_staging`) with headless Blender Cycles/EEVEE via `blender/forma_photo.py`.
 * Resolves to Blender's one-line `FORMA_OK` summary.
 */
export async function renderPhotoFromGlbBytes(glbBytes, outPath) {
  const absOut = resolve(outPath);
  const ext = absOut.toLowerCase().split(".").pop();
  if (!["png", "jpg", "jpeg", "exr"].includes(ext)) {
    throw new Error(`photo render supports .png, .jpg, .jpeg, .exr (got '${outPath}')`);
  }
  await mkdir(dirname(absOut), { recursive: true });
  const script = fileURLToPath(new URL("../blender/forma_photo.py", import.meta.url));
  const tmpGlb = join(tmpdir(), `forma_photo_${process.pid}_${++seq}.glb`);
  await writeFile(tmpGlb, glbBytes);

  const envBin = process.env.BLENDER_BIN?.trim();
  const candidates = envBin
    ? [envBin]
    : process.platform === "darwin"
      ? ["blender", "/Applications/Blender.app/Contents/MacOS/Blender"]
      : ["blender"];
  const timeoutMs = Math.min(
    7_200_000,
    Math.max(5_000, Number(process.env.FORMA_RENDER_TIMEOUT_SECS || 900) * 1000 || 900_000)
  );
  const pick = (text, tag) =>
    String(text || "")
      .split("\n")
      .find((l) => l.startsWith(tag))
      ?.slice(tag.length)
      .trim();
  try {
    for (const bin of candidates) {
      try {
        const { stdout, stderr } = await execFileAsync(
          bin,
          ["--background", "--factory-startup", "--python", script, "--", tmpGlb, absOut],
          { timeout: timeoutMs, maxBuffer: 256 * 1024 * 1024 }
        );
        const err = pick(stdout, "FORMA_ERR:") ?? pick(stderr, "FORMA_ERR:");
        if (err) throw new Error(`Blender photo render failed (${bin}): ${err}`);
        return pick(stdout, "FORMA_OK:") ?? "";
      } catch (err) {
        if (err && err.code === "ENOENT") continue;
        if (err && err.killed) {
          throw new Error(`Blender photo render timed out after ${Math.round(timeoutMs / 1000)}s (${bin})`);
        }
        if (err instanceof Error && err.message.startsWith("Blender photo render")) throw err;
        const formaErr = pick(err?.stdout, "FORMA_ERR:") ?? pick(err?.stderr, "FORMA_ERR:");
        const detail = formaErr || (err?.stderr || err?.stdout || err?.message || String(err)).trim().split("\n").slice(-12).join("\n");
        throw new Error(`Blender photo render failed (${bin}): ${detail}`);
      }
    }
    throw new Error(
      `Blender executable not found for photo render (tried: ${candidates.join(", ")}; ` +
        `install Blender or set BLENDER_BIN=/path/to/blender)`
    );
  } finally {
    await unlink(tmpGlb).catch(() => {});
  }
}
