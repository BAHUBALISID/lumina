import { readdirSync, readFileSync, statSync } from 'node:fs';
import { dirname, join, relative } from 'node:path';
import { fileURLToPath } from 'node:url';
import { gzipSync } from 'node:zlib';

const ROOT_DIR = dirname(dirname(fileURLToPath(import.meta.url)));
const DIST_DIR = join(ROOT_DIR, 'dist');
const MAX_GZIP_BYTES = 25 * 1024; // 25 KB total budget across all 9 ESM runtime subpath bundles
const MAX_SUBPATH_GZIP_BYTES = 5 * 1024; // 5 KB per-subpath gzip ceiling

function walkFiles(dir) {
  const out = [];
  for (const entry of readdirSync(dir)) {
    const full = join(dir, entry);
    if (statSync(full).isDirectory()) {
      out.push(...walkFiles(full));
    } else {
      out.push(full);
    }
  }
  return out;
}

const files = walkFiles(DIST_DIR).filter((f) => f.endsWith('.js'));
let totalRaw = 0;
let totalGzip = 0;
let oversizedSubpath = '';

for (const file of files) {
  const buf = readFileSync(file);
  const gz = gzipSync(buf, { level: 9 }).byteLength;
  const rel = relative(DIST_DIR, file);
  totalRaw += buf.byteLength;
  totalGzip += gz;
  if (gz > MAX_SUBPATH_GZIP_BYTES) oversizedSubpath = `${rel} (${gz} B > ${MAX_SUBPATH_GZIP_BYTES} B)`;
  console.log(
    `  ${rel.padEnd(28)} raw=${String(buf.byteLength).padStart(6)} B   gzip=${String(gz).padStart(5)} B`,
  );
}

console.log(
  `\nTotal ESM bundle: raw=${totalRaw} B (${(totalRaw / 1024).toFixed(2)} KB), gzip=${totalGzip} B (${(totalGzip / 1024).toFixed(2)} KB) / budget ${(MAX_GZIP_BYTES / 1024).toFixed(2)} KB (per-subpath <= ${(MAX_SUBPATH_GZIP_BYTES / 1024).toFixed(2)} KB)`,
);

if (oversizedSubpath) {
  console.error(`FAIL: subpath ${oversizedSubpath} exceeds per-subpath gzip budget`);
  process.exit(1);
}
if (totalGzip > MAX_GZIP_BYTES) {
  console.error(`FAIL: gzipped size ${totalGzip} B exceeds ${MAX_GZIP_BYTES} B budget`);
  process.exit(1);
}
