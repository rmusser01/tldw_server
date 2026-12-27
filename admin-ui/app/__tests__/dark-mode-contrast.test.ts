import { describe, expect, it } from 'vitest';
import { readFileSync } from 'node:fs';
import path from 'node:path';

type HslTuple = [number, number, number];

const parseThemeTokens = (selector: ':root' | '.dark'): Record<string, HslTuple> => {
  const css = readFileSync(path.join(process.cwd(), 'app/globals.css'), 'utf-8');
  const escaped = selector.replace('.', '\\.');
  const blockMatch = css.match(new RegExp(`${escaped}\\s*\\{([\\s\\S]*?)\\}`));
  if (!blockMatch) {
    throw new Error(`Unable to find ${selector} block in app/globals.css`);
  }

  const tokens: Record<string, HslTuple> = {};
  const tokenPattern = /--([a-z0-9-]+):\s*([^;]+);/gi;
  let match = tokenPattern.exec(blockMatch[1]);
  while (match) {
    const value = match[2].trim();
    const hslMatch = value.match(/^([+-]?(?:\d+\.?\d*|\.\d+))\s+([+-]?(?:\d+\.?\d*|\.\d+))%\s+([+-]?(?:\d+\.?\d*|\.\d+))%$/);
    if (hslMatch) {
      tokens[match[1]] = [
        Number.parseFloat(hslMatch[1]),
        Number.parseFloat(hslMatch[2]),
        Number.parseFloat(hslMatch[3]),
      ];
    }
    match = tokenPattern.exec(blockMatch[1]);
  }
  return tokens;
};

const parseDarkThemeTokens = (): Record<string, HslTuple> => parseThemeTokens('.dark');
const parseLightThemeTokens = (): Record<string, HslTuple> => parseThemeTokens(':root');

const hslToRgb = ([h, s, l]: HslTuple): [number, number, number] => {
  const hue = ((h % 360) + 360) % 360;
  const sat = s / 100;
  const light = l / 100;
  const chroma = (1 - Math.abs((2 * light) - 1)) * sat;
  const x = chroma * (1 - Math.abs(((hue / 60) % 2) - 1));
  const m = light - (chroma / 2);

  let rPrime = 0;
  let gPrime = 0;
  let bPrime = 0;

  if (hue < 60) {
    rPrime = chroma;
    gPrime = x;
  } else if (hue < 120) {
    rPrime = x;
    gPrime = chroma;
  } else if (hue < 180) {
    gPrime = chroma;
    bPrime = x;
  } else if (hue < 240) {
    gPrime = x;
    bPrime = chroma;
  } else if (hue < 300) {
    rPrime = x;
    bPrime = chroma;
  } else {
    rPrime = chroma;
    bPrime = x;
  }

  return [rPrime + m, gPrime + m, bPrime + m];
};

const linearize = (channel: number): number => (
  channel <= 0.03928
    ? channel / 12.92
    : ((channel + 0.055) / 1.055) ** 2.4
);

const luminance = (rgb: [number, number, number]): number => (
  (0.2126 * linearize(rgb[0])) +
  (0.7152 * linearize(rgb[1])) +
  (0.0722 * linearize(rgb[2]))
);

const contrastRatio = (foreground: HslTuple, background: HslTuple): number => {
  const fg = luminance(hslToRgb(foreground));
  const bg = luminance(hslToRgb(background));
  const lighter = Math.max(fg, bg);
  const darker = Math.min(fg, bg);
  return (lighter + 0.05) / (darker + 0.05);
};

describe('dark mode contrast tokens', () => {
  it('meets WCAG AA thresholds for core text and UI pairs', () => {
    const tokens = parseDarkThemeTokens();
    const checks: Array<{ fg: string; bg: string; minRatio: number }> = [
      { fg: 'foreground', bg: 'background', minRatio: 4.5 },
      { fg: 'card-foreground', bg: 'card', minRatio: 4.5 },
      { fg: 'secondary-foreground', bg: 'secondary', minRatio: 4.5 },
      { fg: 'muted-foreground', bg: 'muted', minRatio: 4.5 },
      { fg: 'primary-foreground', bg: 'primary', minRatio: 4.5 },
      { fg: 'destructive-foreground', bg: 'destructive', minRatio: 4.5 },
      { fg: 'border', bg: 'background', minRatio: 3 },
      { fg: 'chart-1', bg: 'background', minRatio: 3 },
      { fg: 'chart-2', bg: 'background', minRatio: 3 },
      { fg: 'chart-3', bg: 'card', minRatio: 3 },
      { fg: 'chart-4', bg: 'card', minRatio: 3 },
      { fg: 'chart-5', bg: 'card', minRatio: 3 },
      { fg: 'chart-6', bg: 'card', minRatio: 6 },
      { fg: 'success-foreground', bg: 'success', minRatio: 4.5 },
      { fg: 'success', bg: 'success-surface', minRatio: 4.5 },
      { fg: 'success', bg: 'card', minRatio: 4.5 },
      { fg: 'success-border', bg: 'card', minRatio: 3 },
      { fg: 'warning-foreground', bg: 'warning', minRatio: 4.5 },
      { fg: 'warning', bg: 'warning-surface', minRatio: 4.5 },
      { fg: 'warning', bg: 'card', minRatio: 4.5 },
      { fg: 'warning-border', bg: 'card', minRatio: 3 },
      { fg: 'uncertain-foreground', bg: 'uncertain', minRatio: 4.5 },
      { fg: 'uncertain', bg: 'uncertain-surface', minRatio: 4.5 },
      { fg: 'uncertain', bg: 'card', minRatio: 4.5 },
      { fg: 'uncertain-border', bg: 'card', minRatio: 3 },
    ];

    checks.forEach(({ fg, bg, minRatio }) => {
      expect(tokens[fg], `Missing dark token --${fg}`).toBeDefined();
      expect(tokens[bg], `Missing dark token --${bg}`).toBeDefined();
      const ratio = contrastRatio(tokens[fg], tokens[bg]);
      expect(
        ratio,
        `Expected --${fg} on --${bg} to meet ${minRatio}:1 but got ${ratio.toFixed(2)}:1`
      ).toBeGreaterThanOrEqual(minRatio);
    });
  });

  it('meets WCAG AA thresholds for light-mode semantic status and chart tokens', () => {
    const tokens = parseLightThemeTokens();
    const checks: Array<{ fg: string; bg: string; minRatio: number }> = [
      { fg: 'chart-3', bg: 'card', minRatio: 3 },
      { fg: 'chart-4', bg: 'card', minRatio: 3 },
      { fg: 'chart-5', bg: 'card', minRatio: 3 },
      { fg: 'chart-6', bg: 'card', minRatio: 4.5 },
      { fg: 'success-foreground', bg: 'success', minRatio: 4.5 },
      { fg: 'success', bg: 'success-surface', minRatio: 4.5 },
      { fg: 'success', bg: 'card', minRatio: 4.5 },
      { fg: 'success-border', bg: 'card', minRatio: 3 },
      { fg: 'warning-foreground', bg: 'warning', minRatio: 4.5 },
      { fg: 'warning', bg: 'warning-surface', minRatio: 4.5 },
      { fg: 'warning', bg: 'card', minRatio: 4.5 },
      { fg: 'warning-border', bg: 'card', minRatio: 3 },
      { fg: 'uncertain-foreground', bg: 'uncertain', minRatio: 4.5 },
      { fg: 'uncertain', bg: 'uncertain-surface', minRatio: 4.5 },
      { fg: 'uncertain', bg: 'card', minRatio: 4.5 },
      { fg: 'uncertain-border', bg: 'card', minRatio: 3 },
    ];

    checks.forEach(({ fg, bg, minRatio }) => {
      expect(tokens[fg], `Missing light token --${fg}`).toBeDefined();
      expect(tokens[bg], `Missing light token --${bg}`).toBeDefined();
      const ratio = contrastRatio(tokens[fg], tokens[bg]);
      expect(
        ratio,
        `Expected light --${fg} on --${bg} to meet ${minRatio}:1 but got ${ratio.toFixed(2)}:1`
      ).toBeGreaterThanOrEqual(minRatio);
    });
  });

  it('keeps dark mode token values stable', () => {
    const tokens = parseDarkThemeTokens();
    expect(tokens).toMatchSnapshot();
  });

  it('binds Tailwind v4 dark variant to .dark class and exposes semantic theme tokens', () => {
    const css = readFileSync(path.join(process.cwd(), 'app/globals.css'), 'utf-8');
    expect(css).toMatch(/@custom-variant\s+dark\s+\(&:where\(\.dark,\s*\.dark\s*\*\)\);/);
    expect(css).toContain('@theme inline');
    for (const token of [
      '--color-background',
      '--color-foreground',
      '--color-card',
      '--color-card-foreground',
      '--color-popover',
      '--color-popover-foreground',
      '--color-primary',
      '--color-primary-foreground',
      '--color-secondary',
      '--color-secondary-foreground',
      '--color-muted',
      '--color-muted-foreground',
      '--color-accent',
      '--color-accent-foreground',
      '--color-destructive',
      '--color-destructive-foreground',
      '--color-border',
      '--color-input',
      '--color-ring',
      '--color-success',
      '--color-success-foreground',
      '--color-success-surface',
      '--color-success-border',
      '--color-warning',
      '--color-warning-foreground',
      '--color-warning-surface',
      '--color-warning-border',
      '--color-uncertain',
      '--color-uncertain-foreground',
      '--color-uncertain-surface',
      '--color-uncertain-border',
    ]) {
      expect(css, `Missing Tailwind v4 theme mapping ${token}`).toContain(`${token}:`);
    }
  });
});
