// Client-side checks that mirror the server's rules, so people are told what is
// wrong next to the field. The server re-validates everything: this is courtesy,
// not security.

export interface PersonalDraft {
  fullName: string;
  birthDate: string; // yyyy-mm-dd
  cin: string;
  countryCode: string; // "+212"
  phone: string; // national digits, spaces allowed while typing
  email: string;
}

export interface FinancialDraft {
  employmentStatus: string;
  jobTitle: string;
  monthlyIncome: string;
  additionalIncome: string;
  employerName: string;
  employmentYears: string; // numeric string, e.g. "4" or "0.25"
  maritalStatus: string;
  dependents: string;
}

export interface LoanDraft {
  purpose: string;
  amount: number;
  termMonths: number;
}

export type Errors = Record<string, string>;

const EMAIL = /^[^@\s]{1,64}@[^@\s]+\.[^@\s]{2,}$/;
const CIN = /^[A-Za-z]{1,2}\d{5,6}$/;

export function ageOn(birthDate: string, today: Date): number | null {
  const match = /^(\d{4})-(\d{2})-(\d{2})$/.exec(birthDate);
  if (!match) return null;
  const [year, month, day] = [Number(match[1]), Number(match[2]), Number(match[3])];
  const born = new Date(year, month - 1, day);
  if (born.getFullYear() !== year || born.getMonth() !== month - 1 || born.getDate() !== day) {
    return null; // e.g. 2026-02-31
  }
  let age = today.getFullYear() - year;
  if (today.getMonth() < month - 1 || (today.getMonth() === month - 1 && today.getDate() < day)) {
    age -= 1;
  }
  return age;
}

export function digitsOnly(value: string): string {
  return value.replace(/\D/g, "");
}

/** "+212" + "6 12 34 56 78" -> "+212612345678" (a leading 0 is dropped) */
export function toE164(countryCode: string, phone: string): string {
  return `${countryCode}${digitsOnly(phone).replace(/^0/, "")}`;
}

export function validatePersonal(draft: PersonalDraft, today = new Date()): Errors {
  const errors: Errors = {};
  const name = draft.fullName.trim().replace(/\s+/g, " ");
  if (name.length < 3 || !/\p{L}/u.test(name)) errors.fullName = "Enter your full name.";
  const age = ageOn(draft.birthDate, today);
  if (age === null) errors.birthDate = "Enter your date of birth.";
  else if (age < 18) errors.birthDate = "You must be at least 18 to apply.";
  else if (age > 100) errors.birthDate = "Check your date of birth.";
  if (!CIN.test(draft.cin.replace(/\s/g, ""))) errors.cin = "A national ID looks like AB123456.";
  const national = digitsOnly(draft.phone).replace(/^0/, "");
  if (draft.countryCode === "+212") {
    if (!/^[567]\d{8}$/.test(national)) {
      errors.phone = "A Moroccan mobile number has 9 digits and starts with 5, 6 or 7.";
    }
  } else if (national.length < 7 || national.length > 12) {
    errors.phone = "Enter a valid phone number.";
  }
  if (!EMAIL.test(draft.email.trim())) errors.email = "Enter a valid email address.";
  return errors;
}

function wholeNumber(text: string): number {
  return /^\d+$/.test(text.replace(/[\s,]/g, "")) ? Number(text.replace(/[\s,]/g, "")) : Number.NaN;
}

export function validateFinancial(draft: FinancialDraft): Errors {
  const errors: Errors = {};
  if (!draft.employmentStatus) errors.employmentStatus = "Select your employment status.";
  if (draft.jobTitle.trim().length < 2) errors.jobTitle = "Enter your job title.";
  if (draft.employerName.trim().length < 2) errors.employerName = "Enter your employer's name.";
  const income = wholeNumber(draft.monthlyIncome);
  if (Number.isNaN(income) || income < 1) errors.monthlyIncome = "Enter your monthly net income.";
  else if (income > 1_000_000) errors.monthlyIncome = "That amount looks too high.";
  if (draft.additionalIncome.trim() !== "") {
    const extra = wholeNumber(draft.additionalIncome);
    if (Number.isNaN(extra) || extra < 0 || extra > 1_000_000) {
      errors.additionalIncome = "Enter a valid amount, or leave it at 0.";
    }
  }
  if (draft.employmentYears === "") errors.employmentYears = "Select your length of employment.";
  if (!draft.maritalStatus) errors.maritalStatus = "Select your marital status.";
  if (draft.dependents === "") errors.dependents = "Select the number of dependents.";
  return errors;
}

export function validateLoan(
  draft: LoanDraft,
  limits: { min: number; max: number; terms: number[] },
): Errors {
  const errors: Errors = {};
  if (!draft.purpose) errors.purpose = "Select a loan purpose.";
  if (!Number.isFinite(draft.amount) || draft.amount < limits.min || draft.amount > limits.max) {
    errors.amount = `Choose an amount between ${limits.min.toLocaleString("en-US")} and ${limits.max.toLocaleString("en-US")} MAD.`;
  }
  if (!limits.terms.includes(draft.termMonths)) errors.termMonths = "Select a loan term.";
  return errors;
}

export const isEmpty = (errors: Errors): boolean => Object.keys(errors).length === 0;
