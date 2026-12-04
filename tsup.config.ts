import { existsSync } from 'node:fs';
import { defineConfig } from 'tsup';

const entries: Record<string, string> = {
  index: 'src/index.ts',
  'math/index': 'src/math/index.ts',
};

const optionalModules = ['lighting', 'pose', 'planes', 'pnp', 'occlusion'] as const;
for (const mod of optionalModules) {
  const entry = `src/${mod}/index.ts`;
  if (existsSync(entry)) {
    entries[`${mod}/index`] = entry;
  }
}

export default defineConfig({
  entry: entries,
  format: ['esm', 'cjs'],
  dts: true,
  clean: true,
  sourcemap: false,
  minify: true,
  treeshake: true,
  splitting: true,
  target: 'es2022',
  outDir: 'dist',
  outExtension({ format }) {
    return {
      js: format === 'cjs' ? '.cjs' : '.js',
    };
  },
});
