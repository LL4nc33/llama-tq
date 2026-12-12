import { BRAND_FAVICONS, writeBrandFavicons } from '../../scripts/brand-favicons';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { afterEach, beforeEach, describe, expect, it } from 'vitest';

describe('writeBrandFavicons', () => {
	let tmpDir: string;

	beforeEach(() => {
		tmpDir = mkdtempSync(join(tmpdir(), 'favicon-'));
	});

	afterEach(() => {
		rmSync(tmpDir, { force: true, recursive: true });
	});

	it('writes the light and dark favicons unchanged', () => {
		writeBrandFavicons(tmpDir);

		for (const [fileName, source] of Object.entries(BRAND_FAVICONS)) {
			expect(readFileSync(join(tmpDir, fileName), 'utf-8')).toBe(readFileSync(source, 'utf-8'));
		}
	});

	it('draws the pixel face, green cap included, in both modes', () => {
		writeBrandFavicons(tmpDir);

		for (const fileName of ['favicon.svg', 'favicon-dark.svg']) {
			expect(readFileSync(join(tmpDir, fileName), 'utf-8')).toContain('fill="#2e521d"');
		}
	});
});
