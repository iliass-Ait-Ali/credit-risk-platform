// Money arrives from the API as exact integer centimes; it is only ever divided
// for display. Nothing in the browser does arithmetic on money.

const wholeFormat = new Intl.NumberFormat("en-US", { maximumFractionDigits: 0 });
const centsFormat = new Intl.NumberFormat("en-US", {
  minimumFractionDigits: 2,
  maximumFractionDigits: 2,
});

/** 20_000_000 -> "200,000 MAD" (whole dirhams) */
export function mad(cents: number): string {
  return `${wholeFormat.format(Math.round(cents / 100))} MAD`;
}

/** 429_878 -> "4,298.78 MAD" (exact, for instalments and statements) */
export function madExact(cents: number): string {
  return `${centsFormat.format(cents / 100)} MAD`;
}

/** Whole dirhams as typed or sliderised: 200000 -> "200,000" */
export function grouped(value: number): string {
  return wholeFormat.format(value);
}

/** Parse "200,000", "200 000", "200000 MAD" -> 200000 (NaN if there are no digits). */
export function parseWhole(text: string): number {
  const digits = text.replace(/[^\d]/g, "");
  return digits === "" ? Number.NaN : Number.parseInt(digits, 10);
}

/** 1050 basis points -> "10.5 %" */
export function rate(bp: number): string {
  return `${(bp / 100).toFixed(bp % 10 === 0 ? 1 : 2)} %`;
}

/** "2026-10-07" -> "2026-10-07" unchanged; kept as the single place dates are formatted. */
export function isoDate(value: string): string {
  return value.slice(0, 10);
}

export function longDate(value: string): string {
  const date = new Date(value.length === 10 ? `${value}T00:00:00` : value);
  return date.toLocaleDateString("en-GB", { day: "numeric", month: "long", year: "numeric" });
}

export function firstName(fullName: string): string {
  return fullName.trim().split(/\s+/)[0] ?? fullName;
}

export function initials(fullName: string): string {
  const parts = fullName.trim().split(/\s+/);
  return ((parts[0]?.[0] ?? "") + (parts.length > 1 ? (parts.at(-1)?.[0] ?? "") : "")).toUpperCase();
}
