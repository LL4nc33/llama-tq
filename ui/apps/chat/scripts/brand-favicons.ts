import { FAVICON_PATHS } from '../src/lib/constants/pwa.constants';
import { chmodSync, copyFileSync, mkdirSync } from 'node:fs';
import { dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

const HERE = dirname(fileURLToPath(import.meta.url));
const DEFAULT_OUT_DIR = resolve(HERE, '..', 'static');

/** The llama-tq pixel face, the favicon in light and dark mode alike: it brings its own colours. */
const PIXEL_FACE = resolve(HERE, '..', 'src', 'lib', 'assets', 'brand', 'pixel-face.svg');

/** The web favicons of the UI, keyed by the file they become. */
export const BRAND_FAVICONS = {
	[FAVICON_PATHS.SVG_DARK]: PIXEL_FACE,
	[FAVICON_PATHS.SVG_LIGHT]: PIXEL_FACE
} as const;

/**
 * Copy the light and dark favicons into the static directory, where
 * they are served as they are and feed the PWA asset generator.
 */
export function writeBrandFavicons(outDir: string = DEFAULT_OUT_DIR): void {
	mkdirSync(outDir, { recursive: true });

	for (const [fileName, source] of Object.entries(BRAND_FAVICONS)) {
		copyFileSync(source, resolve(outDir, fileName));
		chmodSync(resolve(outDir, fileName), 0o644);
	}
}
