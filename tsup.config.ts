import { existsSync } from 'node:fs';
import { defineConfig, type Options } from 'tsup';

const entries: Record<string, string> = {
  index: 'src/index.ts',
  'math/index': 'src/math/index.ts',
};

const optionalModules = ['lighting', 'pose', 'planes', 'pnp', 'occlusion', 'camera', 'anchors'] as const;
for (const mod of optionalModules) {
  const entry = `src/${mod}/index.ts`;
  if (existsSync(entry)) {
    entries[`${mod}/index`] = entry;
  }
}

type EsbuildPlugin = NonNullable<Options['esbuildPlugins']>[number];

const crossEntryExternalPlugin: EsbuildPlugin = {
  name: 'lumina-cross-entry-external',
  setup(build) {
    const ext = build.initialOptions.format === 'cjs' ? '.cjs' : '.js';
    build.onResolve({ filter: /\/index(\.js)?$/ }, (args) => {
      const importer = args.importer.replace(/\\/g, '/');
      if (importer.endsWith('/src/index.ts') && args.path.startsWith('./')) {
        return { path: args.path.replace(/\.js$/, ext), external: true };
      }
      if (args.path.startsWith('../') && importer.includes('/src/')) {
        return { path: args.path.replace(/\.js$/, ext), external: true };
      }
      return undefined;
    });
  },
};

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
  esbuildPlugins: [crossEntryExternalPlugin],
  outExtension({ format }) {
    return {
      js: format === 'cjs' ? '.cjs' : '.js',
    };
  },
});
